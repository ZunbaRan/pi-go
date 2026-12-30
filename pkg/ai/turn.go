package ai

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"
)

// Turn assembles one assistant message while a driver decodes its stream, emitting the matching
// events. Block methods take the content index returned by the method that opened the block.
type Turn struct {
	Message Message

	model   Model
	stream  *EventStream
	rawArgs map[int]*strings.Builder
}

// NewTurn starts an empty assistant message from model.
func NewTurn(model Model) *Turn {
	return &Turn{
		Message: Message{
			Role:            RoleAssistant,
			Content:         []ContentBlock{},
			ContentIsBlocks: true,
			API:             model.API,
			Provider:        model.Provider,
			Model:           model.ID,
			Usage:           &Usage{},
			StopReason:      StopPending,
			Timestamp:       NowMillis(),
		},
		model:   model,
		stream:  NewEventStream(256),
		rawArgs: make(map[int]*strings.Builder),
	}
}

// Stream returns the event stream the turn writes to.
func (t *Turn) Stream() *EventStream { return t.stream }

func (t *Turn) push(ev AssistantMessageEvent) {
	snap := t.Message.Clone()
	ev.Partial = &snap
	t.stream.Push(ev)
}

func (t *Turn) open(b ContentBlock, typ AssistantEventType) int {
	t.Message.Content = append(t.Message.Content, b)
	i := len(t.Message.Content) - 1
	t.push(AssistantMessageEvent{Type: typ, ContentIndex: i})
	return i
}

// OpenText starts a text block.
func (t *Turn) OpenText() int { return t.open(TextBlock(""), AssistantEventTextStart) }

// AppendText adds to a text block.
func (t *Turn) AppendText(i int, delta string) {
	if delta == "" {
		return
	}
	t.Message.Content[i].Text += delta
	t.push(AssistantMessageEvent{Type: AssistantEventTextDelta, ContentIndex: i, Delta: delta})
}

// CloseText finishes a text block.
func (t *Turn) CloseText(i int) {
	t.push(AssistantMessageEvent{Type: AssistantEventTextEnd, ContentIndex: i, Content: t.Message.Content[i].Text})
}

// OpenThinking starts a thinking block.
func (t *Turn) OpenThinking() int { return t.open(ThinkingBlock("", ""), AssistantEventThinkingStart) }

// AppendThinking adds to a thinking block.
func (t *Turn) AppendThinking(i int, delta string) {
	if delta == "" {
		return
	}
	t.Message.Content[i].Thinking += delta
	t.push(AssistantMessageEvent{Type: AssistantEventThinkingDelta, ContentIndex: i, Delta: delta})
}

// CloseThinking finishes a thinking block.
func (t *Turn) CloseThinking(i int) {
	t.push(AssistantMessageEvent{Type: AssistantEventThinkingEnd, ContentIndex: i, Content: t.Message.Content[i].Thinking})
}

// OpenToolCall starts a tool call.
func (t *Turn) OpenToolCall(id, name string) int {
	i := t.open(ToolCallBlock(id, name, nil), AssistantEventToolCallStart)
	t.rawArgs[i] = &strings.Builder{}
	return i
}

// AppendToolCall adds a fragment of a tool call's JSON arguments.
func (t *Turn) AppendToolCall(i int, delta string) {
	if delta == "" {
		return
	}
	raw := t.rawArgs[i]
	raw.WriteString(delta)
	t.Message.Content[i].Arguments = ParseStreamingJSON(raw.String())
	t.push(AssistantMessageEvent{Type: AssistantEventToolCallDelta, ContentIndex: i, Delta: delta})
}

// CloseToolCall finishes a tool call. Arguments that are not a JSON object are reported in the
// block's ArgumentsError, so the call is never run with missing input.
func (t *Turn) CloseToolCall(i int) {
	b := &t.Message.Content[i]
	b.Arguments, b.ArgumentsError = ParseToolCallArguments(t.rawArgs[i].String())
	call := t.Message.Clone().Content[i]
	t.push(AssistantMessageEvent{Type: AssistantEventToolCallEnd, ContentIndex: i, ToolCall: &call})
}

func (t *Turn) fail(ctx context.Context, err error) {
	t.Message.StopReason = StopError
	if ctx.Err() != nil {
		t.Message.StopReason = StopAborted
		err = errRequestAborted
	}
	t.Message.ErrorMessage = err.Error()
	final := t.Message.Clone()
	t.stream.Push(AssistantMessageEvent{Type: AssistantEventError, Reason: final.StopReason, Error: &final})
	t.stream.End(&final)
}

// Run performs the turn's request in the background and returns its event stream. build
// prepares the request; decode reads the response body until the turn is complete and must set
// Message.StopReason. Errors from either end the turn. Run takes care of timeouts, aborts,
// StreamOptions' client and retry settings, and responses that are plain JSON errors.
func (t *Turn) Run(ctx context.Context, opts StreamOptions, build func() (StreamRequest, error), decode func(io.Reader) error) *EventStream {
	go func() {
		req, err := build()
		if err != nil {
			t.fail(ctx, err)
			return
		}
		reqCtx, watchdog := NewIdleWatchdog(ctx, opts.Timeout)
		defer watchdog.Stop()
		if opts.HTTPClient != nil {
			req.Client = opts.HTTPClient
		}
		req.Provider = t.model.Provider
		req.MaxRetries, req.MaxRetryDelay = opts.MaxRetries, opts.MaxRetryDelay
		req.Watchdog = watchdog

		started := false
		err = func() error {
			resp, err := req.Do(reqCtx)
			if err != nil {
				return err
			}
			defer resp.Body.Close()
			watchdog.Reset(0)
			body := watchdog.Reader(resp.Body)
			if mt, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type")); mt == "application/json" {
				b, _ := io.ReadAll(io.LimitReader(body, 64<<10))
				return errors.New(FormatHTTPError(t.model.Provider, resp.StatusCode, b))
			}
			started = true
			t.push(AssistantMessageEvent{Type: AssistantEventStart})
			if err := decode(body); err != nil {
				return err
			}
			if t.Message.StopReason == StopPending {
				return fmt.Errorf("%s stream ended without a stop reason", t.model.Provider)
			}
			return nil
		}()
		if err == nil && ctx.Err() != nil {
			err = errRequestAborted
		}
		if err != nil {
			if watchdog.Tripped() && ctx.Err() == nil {
				what := "stream request timed out"
				if started {
					what = "SSE stream idle timeout"
				}
				err = fmt.Errorf("%s %s after %s", t.model.Provider, what, watchdog.Timeout())
			}
			t.fail(ctx, err)
			return
		}
		final := t.Message.Clone()
		t.stream.Push(AssistantMessageEvent{Type: AssistantEventDone, Reason: final.StopReason, Message: &final})
		t.stream.End(&final)
	}()
	return t.stream
}

// ReadSSE calls fn with the data of each server-sent event until fn returns an error or r ends.
// Returning io.EOF from fn stops reading without an error.
func ReadSSE(r io.Reader, fn func(data []byte) error) error {
	br := bufio.NewReaderSize(r, 64<<10)
	var data []byte
	flush := func() error {
		if len(data) == 0 {
			return nil
		}
		err := fn(data)
		data = data[:0]
		return err
	}
	for {
		line, readErr := br.ReadBytes('\n')
		line = bytes.TrimRight(line, "\r\n")
		var err error
		if len(line) == 0 {
			err = flush()
		} else if rest, ok := bytes.CutPrefix(line, []byte("data:")); ok {
			if len(data) > 0 {
				data = append(data, '\n')
			}
			data = append(data, bytes.TrimPrefix(rest, []byte(" "))...)
		}
		if err == nil && readErr != nil {
			if readErr != io.EOF {
				return fmt.Errorf("stream read failed: %w", readErr)
			}
			if err = flush(); err == nil {
				return nil
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// StreamHeaders returns the headers of a streaming JSON request: the User-Agent, the API key
// under keyHeader ("Authorization" sends it as a bearer token), then model and per-call
// overrides. It fails when the provider needs a key and none was given.
func StreamHeaders(model Model, opts StreamOptions, keyHeader string) (http.Header, error) {
	h := make(http.Header)
	h.Set("Content-Type", "application/json")
	h.Set("Accept", "text/event-stream")
	h.Set("User-Agent", UserAgent)
	for _, m := range []map[string]string{model.Headers, opts.Headers} {
		for k, v := range m {
			h.Set(k, v)
		}
	}
	noAuth := model.Compat != nil && model.Compat.AuthHeader != nil && !*model.Compat.AuthHeader
	hasOwn := h.Get("Authorization") != "" || h.Get(keyHeader) != "" || h.Get("Cf-Aig-Authorization") != ""
	switch {
	case noAuth || hasOwn:
	case opts.APIKey == "":
		return nil, fmt.Errorf("No API key for provider: %s", model.Provider)
	case http.CanonicalHeaderKey(keyHeader) == "Authorization":
		h.Set("Authorization", "Bearer "+opts.APIKey)
	default:
		h.Set(keyHeader, opts.APIKey)
	}
	return h, nil
}

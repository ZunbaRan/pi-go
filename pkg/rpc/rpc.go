// Package rpc implements Pi's headless JSONL stdin/stdout RPC protocol
// (matching @earendil-works/pi-coding-agent/modes/rpc v1.9.0).
package rpc

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
)

// Server serves Pi's JSONL RPC protocol over an input reader and output writer.
type Server struct {
	rt      *runtime.SessionRuntime
	ui      *rpcUIContext
	writeMu sync.Mutex
	out     io.Writer
}

// NewServer creates a new RPC Server bound to rt and writing JSONL lines to out.
func NewServer(rt *runtime.SessionRuntime, out io.Writer) *Server {
	s := &Server{
		rt:  rt,
		out: out,
	}
	s.ui = newRPCUIContext(s)
	return s
}

// WriteJSONLine serializes v as a single strict LF-terminated JSONL record without HTML escaping.
func WriteJSONLine(w io.Writer, v any) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return err
	}
	_, err := w.Write(buf.Bytes())
	return err
}

func (s *Server) writeObj(v any) {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	_ = WriteJSONLine(s.out, v)
	if f, ok := s.out.(interface{ Flush() error }); ok {
		_ = f.Flush()
	}
}

func okResp(id, command string, data any) map[string]any {
	r := map[string]any{
		"type":    "response",
		"command": command,
		"success": true,
	}
	if id != "" {
		r["id"] = id
	}
	if data != nil {
		r["data"] = data
	}
	return r
}

func errResp(id, command, msg string) map[string]any {
	r := map[string]any{
		"type":    "response",
		"command": command,
		"success": false,
		"error":   msg,
	}
	if id != "" {
		r["id"] = id
	}
	return r
}

type rpcEnvelope struct {
	ID                 string             `json:"id"`
	Type               string             `json:"type"`
	Message            string             `json:"message"`
	Images             []ai.ContentBlock  `json:"images"`
	StreamingBehavior  string             `json:"streamingBehavior"`
	ParentSession      string             `json:"parentSession"`
	Provider           string             `json:"provider"`
	ModelID            string             `json:"modelId"`
	Level              ai.ThinkingLevel   `json:"level"`
	Mode               agent.QueueMode    `json:"mode"`
	CustomInstructions string             `json:"customInstructions"`
	Enabled            bool               `json:"enabled"`
	Command            string             `json:"command"`
	ExcludeFromContext bool               `json:"excludeFromContext"`
	SessionPath        string             `json:"sessionPath"`
	EntryID            string             `json:"entryId"`
	TargetID           string             `json:"targetId"`
	Summarize          bool               `json:"summarize"`
	Label              string             `json:"label"`
	Since              *string            `json:"since"`
	Name               string             `json:"name"`
	Value              string             `json:"value"`
	Confirmed          bool               `json:"confirmed"`
	Cancelled          bool               `json:"cancelled"`
}

type cmdQueue struct {
	mu     sync.Mutex
	items  []rpcEnvelope
	closed bool
	notify chan struct{}
}

func newCmdQueue() *cmdQueue {
	return &cmdQueue{
		notify: make(chan struct{}, 1),
	}
}

func (q *cmdQueue) enqueue(cmd rpcEnvelope) {
	q.mu.Lock()
	if !q.closed {
		q.items = append(q.items, cmd)
	}
	q.mu.Unlock()
	select {
	case q.notify <- struct{}{}:
	default:
	}
}

func (q *cmdQueue) close() {
	q.mu.Lock()
	q.closed = true
	q.mu.Unlock()
	select {
	case q.notify <- struct{}{}:
	default:
	}
}

func (q *cmdQueue) dequeue(ctx context.Context) (rpcEnvelope, bool) {
	for {
		q.mu.Lock()
		if ctx.Err() != nil {
			q.items = nil
			q.mu.Unlock()
			return rpcEnvelope{}, false
		}
		if len(q.items) > 0 {
			item := q.items[0]
			q.items[0] = rpcEnvelope{}
			q.items = q.items[1:]
			if len(q.items) == 0 {
				q.items = nil
			}
			q.mu.Unlock()
			return item, true
		}
		closed := q.closed
		q.mu.Unlock()
		if closed {
			return rpcEnvelope{}, false
		}
		select {
		case <-q.notify:
		case <-ctx.Done():
			q.mu.Lock()
			q.items = nil
			q.mu.Unlock()
			return rpcEnvelope{}, false
		}
	}
}

// Serve reads LF-delimited JSONL commands from in until EOF or ctx cancellation,
// streaming events and responses to s.out.
func (s *Server) Serve(ctx context.Context, in io.Reader) error {
	srvCtx, cancelSrv := context.WithCancel(ctx)
	defer cancelSrv()

	s.ui.start(srvCtx)

	if runner := s.rt.ExtensionRunner(); runner != nil {
		runner.SetUIContext(s.ui, extensions.ModeRPC)
		unsubErr := runner.OnError(func(err extensions.ExtensionError) {
			s.writeObj(map[string]any{
				"type":          "extension_error",
				"extensionPath": err.ExtensionPath,
				"event":         err.Event,
				"error":         err.Error,
			})
		})
		defer unsubErr()
	}
	s.rt.SetShutdownHandler(func() {
		cancelSrv()
	})

	unsub := s.rt.Subscribe(func(ev runtime.SessionEvent) {
		s.writeObj(ev.ToWireMap())
	})
	defer unsub()

	queue := newCmdQueue()
	var workerWG sync.WaitGroup
	var promptWG sync.WaitGroup

	workerWG.Add(1)
	go func() {
		defer workerWG.Done()
		for {
			cmd, ok := queue.dequeue(srvCtx)
			if !ok {
				return
			}
			s.executeCommand(srvCtx, cmd)
		}
	}()

	defer func() {
		queue.close()
		s.ui.stop()
		workerWG.Wait()
		promptWG.Wait()
	}()

	br := bufio.NewReaderSize(in, 256*1024)
	for {
		if srvCtx.Err() != nil {
			return nil
		}
		rawLine, err := br.ReadBytes('\n')
		line := bytes.TrimSuffix(bytes.TrimSuffix(rawLine, []byte("\n")), []byte("\r"))
		if len(bytes.TrimSpace(line)) > 0 {
			s.handleLine(srvCtx, line, queue, &promptWG)
		}
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
	}
}

func (s *Server) handleLine(ctx context.Context, line []byte, queue *cmdQueue, promptWG *sync.WaitGroup) {
	var cmd rpcEnvelope
	if err := json.Unmarshal(line, &cmd); err != nil {
		s.writeObj(errResp("", "parse", fmt.Sprintf("Failed to parse command: %v", err)))
		return
	}

	switch cmd.Type {
	case "extension_ui_response":
		s.ui.resolve(uiResponsePayload{
			ID:        cmd.ID,
			Value:     cmd.Value,
			Confirmed: cmd.Confirmed,
			Cancelled: cmd.Cancelled,
		})
		return

	case "abort_bash":
		s.rt.AbortBash()
		s.writeObj(okResp(cmd.ID, "abort_bash", nil))
		return

	case "abort_retry":
		s.rt.AbortRetry()
		s.writeObj(okResp(cmd.ID, "abort_retry", nil))
		return

	case "prompt":
		id := cmd.ID
		var preflightSent sync.Once
		didPreflight := false
		var pfMu sync.Mutex

		promptWG.Add(1)
		go func() {
			defer promptWG.Done()
			_, err := s.rt.Prompt(ctx, cmd.Message, runtime.PromptOptions{
				Images:            cmd.Images,
				StreamingBehavior: cmd.StreamingBehavior,
				Source:            "rpc",
				OnPreflight: func(disp runtime.PromptDisposition) {
					preflightSent.Do(func() {
						pfMu.Lock()
						didPreflight = true
						pfMu.Unlock()
						s.writeObj(okResp(id, "prompt", map[string]any{"disposition": disp}))
					})
				},
			})
			pfMu.Lock()
			sent := didPreflight
			pfMu.Unlock()
			if err != nil && !sent {
				s.writeObj(errResp(id, "prompt", err.Error()))
			}
		}()
		return
	}

	queue.enqueue(cmd)
}

func (s *Server) executeCommand(ctx context.Context, cmd rpcEnvelope) {
	id := cmd.ID
	switch cmd.Type {
	case "steer":
		disp := s.rt.Steer(cmd.Message, cmd.Images)
		s.writeObj(okResp(id, "steer", map[string]any{"disposition": disp}))

	case "follow_up":
		disp := s.rt.FollowUp(cmd.Message, cmd.Images)
		s.writeObj(okResp(id, "follow_up", map[string]any{"disposition": disp}))

	case "abort":
		s.rt.Abort(ctx)
		s.writeObj(okResp(id, "abort", nil))

	case "clear_queue":
		st, fu := s.rt.ClearQueue()
		s.writeObj(okResp(id, "clear_queue", map[string]any{
			"steering": st,
			"followUp": fu,
		}))

	case "new_session":
		if err := s.rt.NewSession(ctx, cmd.ParentSession); err != nil {
			s.writeObj(errResp(id, "new_session", err.Error()))
			return
		}
		s.writeObj(okResp(id, "new_session", map[string]any{"cancelled": false}))

	case "get_state":
		s.writeObj(okResp(id, "get_state", s.rt.GetState()))

	case "set_model":
		m, err := s.rt.SetModel(cmd.Provider, cmd.ModelID)
		if err != nil {
			s.writeObj(errResp(id, "set_model", err.Error()))
			return
		}
		s.writeObj(okResp(id, "set_model", m))

	case "cycle_model":
		m, lvl := s.rt.CycleModel()
		if m == nil {
			r := okResp(id, "cycle_model", nil)
			r["data"] = nil
			s.writeObj(r)
			return
		}
		s.writeObj(okResp(id, "cycle_model", map[string]any{
			"model":         m,
			"thinkingLevel": lvl,
			"isScoped":      false,
		}))

	case "get_available_models":
		s.writeObj(okResp(id, "get_available_models", map[string]any{
			"models": s.rt.GetAvailableModels(),
		}))

	case "set_thinking_level":
		s.rt.SetThinkingLevel(cmd.Level)
		s.writeObj(okResp(id, "set_thinking_level", nil))

	case "cycle_thinking_level":
		lvl := s.rt.CycleThinkingLevel()
		if lvl == nil {
			r := okResp(id, "cycle_thinking_level", nil)
			r["data"] = nil
			s.writeObj(r)
			return
		}
		s.writeObj(okResp(id, "cycle_thinking_level", map[string]any{"level": *lvl}))

	case "get_available_thinking_levels":
		s.writeObj(okResp(id, "get_available_thinking_levels", map[string]any{
			"levels": s.rt.GetAvailableThinkingLevels(),
		}))

	case "set_steering_mode":
		s.rt.Agent().SetSteeringMode(cmd.Mode)
		s.writeObj(okResp(id, "set_steering_mode", nil))

	case "set_follow_up_mode":
		s.rt.Agent().SetFollowUpMode(cmd.Mode)
		s.writeObj(okResp(id, "set_follow_up_mode", nil))

	case "compact":
		res, err := s.rt.Compact(ctx, cmd.CustomInstructions)
		if err != nil {
			s.writeObj(errResp(id, "compact", err.Error()))
			return
		}
		s.writeObj(okResp(id, "compact", res))

	case "set_auto_compaction":
		s.rt.SetAutoCompactionEnabled(cmd.Enabled)
		s.writeObj(okResp(id, "set_auto_compaction", nil))

	case "set_auto_retry":
		s.rt.SetAutoRetryEnabled(cmd.Enabled)
		s.writeObj(okResp(id, "set_auto_retry", nil))

	case "bash":
		res, err := s.rt.ExecuteBash(ctx, cmd.Command, cmd.ExcludeFromContext)
		if err != nil {
			s.writeObj(errResp(id, "bash", err.Error()))
			return
		}
		s.writeObj(okResp(id, "bash", res))

	case "get_session_stats":
		s.writeObj(okResp(id, "get_session_stats", s.rt.GetSessionStats()))

	case "switch_session":
		if err := s.rt.SwitchSession(ctx, cmd.SessionPath); err != nil {
			s.writeObj(errResp(id, "switch_session", err.Error()))
			return
		}
		s.writeObj(okResp(id, "switch_session", map[string]any{"cancelled": false}))

	case "fork":
		txt, err := s.rt.Fork(ctx, cmd.EntryID, false)
		if err != nil {
			s.writeObj(errResp(id, "fork", err.Error()))
			return
		}
		s.writeObj(okResp(id, "fork", map[string]any{
			"text":      txt,
			"cancelled": false,
		}))

	case "clone":
		leaf := s.rt.SessionManager().LeafID()
		if leaf == nil {
			s.writeObj(errResp(id, "clone", "Cannot clone session: no current entry selected"))
			return
		}
		if _, err := s.rt.Fork(ctx, *leaf, true); err != nil {
			s.writeObj(errResp(id, "clone", err.Error()))
			return
		}
		s.writeObj(okResp(id, "clone", map[string]any{"cancelled": false}))

	case "get_fork_messages":
		s.writeObj(okResp(id, "get_fork_messages", map[string]any{
			"messages": s.rt.GetForkMessages(),
		}))

	case "get_entries":
		entries := s.rt.SessionManager().Entries()
		if cmd.Since != nil {
			sinceID := *cmd.Since
			idx := slices.IndexFunc(entries, func(e session.Entry) bool { return e.ID == sinceID })
			if idx < 0 {
				s.writeObj(errResp(id, "get_entries", fmt.Sprintf("Entry not found: %s", sinceID)))
				return
			}
			entries = entries[idx+1:]
		}
		if entries == nil {
			entries = []session.Entry{}
		}
		s.writeObj(okResp(id, "get_entries", map[string]any{
			"entries": entries,
			"leafId":  s.rt.SessionManager().LeafID(),
		}))

	case "get_tree":
		s.writeObj(okResp(id, "get_tree", map[string]any{
			"tree":   s.rt.SessionManager().GetTree(),
			"leafId": s.rt.SessionManager().LeafID(),
		}))

	case "get_last_assistant_text":
		r := okResp(id, "get_last_assistant_text", map[string]any{
			"text": s.rt.GetLastAssistantText(),
		})
		s.writeObj(r)

	case "set_session_name":
		trimmed := strings.TrimSpace(cmd.Name)
		if trimmed == "" {
			s.writeObj(errResp(id, "set_session_name", "Session name cannot be empty"))
			return
		}
		s.rt.SetSessionName(trimmed)
		s.writeObj(okResp(id, "set_session_name", nil))

	case "get_messages":
		all := s.rt.Agent().Messages()
		msgs := make([]ai.Message, 0, len(all))
		for _, m := range all {
			if m.Role != ai.RoleSystem {
				msgs = append(msgs, m)
			}
		}
		s.writeObj(okResp(id, "get_messages", map[string]any{"messages": msgs}))

	case "get_commands":
		cmds := s.rt.GetCommands()
		if cmds == nil {
			cmds = []extensions.SlashCommandInfo{}
		}
		s.writeObj(okResp(id, "get_commands", map[string]any{"commands": cmds}))

	case "navigate_tree":
		target := cmd.TargetID
		if target == "" {
			target = cmd.EntryID
		}
		res, err := s.rt.NavigateTreeWithResult(ctx, target, extensions.NavigateTreeOptions{
			Summarize:          cmd.Summarize,
			CustomInstructions: cmd.CustomInstructions,
			Label:              cmd.Label,
		})
		if err != nil {
			s.writeObj(errResp(id, "navigate_tree", err.Error()))
			return
		}
		data := map[string]any{"cancelled": res.Cancelled}
		if res.EditorText != "" {
			data["editorText"] = res.EditorText
		}
		s.writeObj(okResp(id, "navigate_tree", data))

	case "reload":
		if err := s.rt.Reload(ctx); err != nil {
			s.writeObj(errResp(id, "reload", err.Error()))
			return
		}
		s.writeObj(okResp(id, "reload", nil))

	case "export_html":
		s.writeObj(errResp(id, "export_html", "HTML export is not supported in pi-go"))

	default:
		s.writeObj(errResp(id, cmd.Type, fmt.Sprintf("Unknown command: %s", cmd.Type)))
	}
}

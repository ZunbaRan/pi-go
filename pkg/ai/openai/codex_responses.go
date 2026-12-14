package openai

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/oauth"
)

// CodexResponsesDriverName is the canonical API identifier for OpenAI Codex's ChatGPT backend Responses API.
const CodexResponsesDriverName = "openai-codex-responses"

const defaultCodexBaseURL = "https://chatgpt.com/backend-api"

// CodexResponsesDriver implements ai.APIDriver for OpenAI Codex OAuth ("openai-codex" -> /codex/responses).
type CodexResponsesDriver struct {
	Client    *http.Client
	UserAgent string
}

// NewCodexResponses creates a new OpenAI Codex Responses SSE driver.
func NewCodexResponses() *CodexResponsesDriver {
	return &CodexResponsesDriver{
		Client:    newDefaultHTTPClient(),
		UserAgent: DefaultUserAgent,
	}
}

// API returns "openai-codex-responses".
func (d *CodexResponsesDriver) API() string { return CodexResponsesDriverName }

func resolveCodexURL(baseURL string) string {
	raw := strings.TrimSpace(baseURL)
	if raw == "" {
		raw = defaultCodexBaseURL
	}
	norm := strings.TrimRight(raw, "/")
	switch {
	case strings.HasSuffix(norm, "/codex/responses"):
		return norm
	case strings.HasSuffix(norm, "/codex"):
		return norm + "/responses"
	default:
		return norm + "/codex/responses"
	}
}

// Stream executes a streaming OpenAI Codex Responses SSE request.
func (d *CodexResponsesDriver) Stream(ctx context.Context, model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
	stream := ai.NewEventStream(256)
	supportsMidSys := model.Compat != nil && model.Compat.SupportsMidConvoSystemMessages != nil && *model.Compat.SupportsMidConvoSystemMessages
	normalized := ai.ResolveTranscript(transcript, supportsMidSys)

	go func() {
		output := ai.Message{
			Role:            ai.RoleAssistant,
			Content:         []ai.ContentBlock{},
			ContentIsBlocks: true,
			API:             CodexResponsesDriverName,
			Provider:        model.Provider,
			Model:           model.ID,
			Usage:           &ai.Usage{},
			StopReason:      ai.StopPending,
			Timestamp:       ai.NowMillis(),
		}

		failStream := func(err error) {
			for i := range output.Content {
				if output.Content[i].Type == ai.ContentToolCall && output.Content[i].Arguments == nil {
					output.Content[i].Arguments = map[string]any{}
				}
			}
			if ctx.Err() != nil {
				output.StopReason = ai.StopAborted
			} else {
				output.StopReason = ai.StopError
			}
			output.ErrorMessage = err.Error()
			final := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:   ai.AssistantEventError,
				Reason: output.StopReason,
				Error:  &final,
			})
			stream.End(&final)
		}

		apiKey := strings.TrimSpace(opts.APIKey)
		if apiKey == "" {
			failStream(fmt.Errorf("No API key for provider: %s", model.Provider))
			return
		}
		accountID := ""
		for _, h := range []map[string]string{opts.Headers, model.Headers} {
			for k, v := range h {
				if strings.EqualFold(k, "chatgpt-account-id") && strings.TrimSpace(v) != "" {
					accountID = strings.TrimSpace(v)
				}
			}
		}
		if accountID == "" {
			var err error
			accountID, err = oauth.ExtractChatGPTAccountID(apiKey)
			if err != nil {
				failStream(err)
				return
			}
		}

		cacheRetention := resolveCacheRetention(opts.CacheRetention, opts.Env)
		codexSessionID := ""
		if cacheRetention != "none" {
			codexSessionID = clampPromptCacheKey(opts.SessionID)
		}

		payload := buildCodexResponsesPayload(model, normalized, opts, codexSessionID)
		bodyBytes, err := marshalNoEscape(payload)
		if err != nil {
			failStream(err)
			return
		}

		defaultHeaders := map[string]string{
			"originator":         "pi",
			"OpenAI-Beta":        "responses=experimental",
			"chatgpt-account-id": accountID,
		}
		if codexSessionID != "" {
			defaultHeaders["session-id"] = codexSessionID
			defaultHeaders["x-client-request-id"] = codexSessionID
		}

		endpoint := resolveCodexURL(model.BaseURL)
		httpClient := opts.HTTPClient
		if httpClient == nil {
			httpClient = d.Client
		}
		if httpClient == nil {
			httpClient = http.DefaultClient
		}

		idleTimeout := opts.Timeout
		if idleTimeout <= 0 {
			idleTimeout = defaultSSEIdleTimeout
		}
		reqCtx, cancelIdle := context.WithCancel(ctx)
		var idleTripped atomic.Bool
		idleTimer := time.AfterFunc(idleTimeout, func() {
			idleTripped.Store(true)
			cancelIdle()
		})
		defer func() {
			idleTimer.Stop()
			cancelIdle()
		}()

		resp, err := doHTTPWithRetry(reqCtx, httpClient, d.UserAgent, endpoint, apiKey, model, opts, defaultHeaders, bodyBytes)
		if err != nil {
			if idleTripped.Load() && ctx.Err() == nil {
				failStream(fmt.Errorf("%s stream request timed out after %s", model.Provider, idleTimeout))
				return
			}
			failStream(err)
			return
		}
		defer resp.Body.Close()
		idleTimer.Reset(idleTimeout)

		startSnap := output.Clone()
		stream.Push(ai.AssistantMessageEvent{
			Type:    ai.AssistantEventStart,
			Partial: &startSnap,
		})

		watchedBody := &idleWatchdogReader{
			r:       resp.Body,
			timer:   idleTimer,
			timeout: idleTimeout,
		}
		if err := processResponsesSSE(reqCtx, watchedBody, model, opts.ServiceTier, true, &output, stream); err != nil {
			if idleTripped.Load() && ctx.Err() == nil {
				failStream(fmt.Errorf("%s SSE stream idle timeout after %s", model.Provider, idleTimeout))
				return
			}
			failStream(err)
			return
		}
		if ctx.Err() != nil {
			failStream(errors.New("Request was aborted"))
			return
		}
		if output.StopReason == ai.StopPending {
			failStream(errors.New("Codex stream ended without a stop reason"))
			return
		}
		if output.StopReason == ai.StopError || output.StopReason == ai.StopAborted {
			errText := output.ErrorMessage
			if errText == "" {
				errText = "An unknown error occurred"
			}
			failStream(errors.New(errText))
			return
		}

		final := output.Clone()
		stream.Push(ai.AssistantMessageEvent{
			Type:    ai.AssistantEventDone,
			Reason:  output.StopReason,
			Message: &final,
		})
		stream.End(&final)
	}()

	return stream
}

func buildCodexResponsesPayload(
	model ai.Model,
	transcript ai.TranscriptContext,
	opts ai.StreamOptions,
	cacheSessionID string,
) map[string]any {
	supportsStrict := true
	supportsMidSys := false
	supportsAddTools := false
	supportsToolSearch := false
	if mc := model.Compat; mc != nil {
		if mc.SupportsStrictMode != nil {
			supportsStrict = *mc.SupportsStrictMode
		}
		if mc.SupportsMidConvoSystemMessages != nil {
			supportsMidSys = *mc.SupportsMidConvoSystemMessages
		}
		if mc.SupportsAdditionalTools != nil {
			supportsAddTools = *mc.SupportsAdditionalTools
		}
		if mc.SupportsToolSearch != nil {
			supportsToolSearch = *mc.SupportsToolSearch
		}
	}

	requestTools := resolveResponsesRequestTools(transcript.Messages, supportsAddTools || supportsToolSearch)
	inputItems := convertResponsesMessages(model, transcript, responsesMessageConvertOptions{
		includeSystemPrompt:            false,
		supportsMidConvoSystemMessages: supportsMidSys,
		supportsAdditionalTools:        supportsAddTools,
		supportsToolSearch:             supportsToolSearch,
		supportsStrictMode:             supportsStrict,
		defaultStrict:                  nil,
	})

	instructions := ""
	if len(transcript.Messages) > 0 && transcript.Messages[0].Role == ai.RoleSystem {
		instructions = ai.GetSystemMessageText(transcript.Messages[0])
	}
	if strings.TrimSpace(instructions) == "" {
		instructions = "You are a helpful assistant."
	}

	toolChoice := strings.TrimSpace(opts.ToolChoice)
	if toolChoice == "" {
		toolChoice = "auto"
	}

	body := map[string]any{
		"model":               model.ID,
		"store":               false,
		"stream":              true,
		"instructions":        instructions,
		"input":               inputItems,
		"text":                map[string]any{"verbosity": "low"},
		"include":             []string{"reasoning.encrypted_content"},
		"tool_choice":         toolChoice,
		"parallel_tool_calls": true,
	}
	if cacheSessionID != "" {
		body["prompt_cache_key"] = cacheSessionID
	}
	if opts.Temperature != nil {
		body["temperature"] = *opts.Temperature
	}
	if strings.TrimSpace(opts.ServiceTier) != "" {
		body["service_tier"] = strings.TrimSpace(opts.ServiceTier)
	}
	if len(requestTools) > 0 {
		body["tools"] = convertResponsesTools(requestTools, supportsStrict, nil, false)
	}

	clamped := ai.ThinkingOff
	if opts.Reasoning != "" {
		clamped = ai.ClampThinkingLevel(model, opts.Reasoning)
	}
	if clamped != "" && clamped != ai.ThinkingOff {
		effort := mappedThinkingEffort(model, clamped)
		if effort == "" {
			effort = string(clamped)
		}
		body["reasoning"] = map[string]any{
			"effort":  effort,
			"summary": "auto",
		}
	} else if model.Reasoning && !isThinkingOffExplicitlyNull(model) {
		offEffort := "none"
		if model.ThinkingLevelMap != nil {
			if rawOff, ok := model.ThinkingLevelMap["off"]; ok {
				if s, okStr := rawOff.(string); okStr && s != "" {
					offEffort = s
				}
			}
		}
		body["reasoning"] = map[string]any{"effort": offEffort}
	}

	for k, v := range opts.SamplingParams {
		body[k] = v
	}
	return body
}

// Package openai implements the "openai-completions" streaming SSE APIDriver
// with full compatibility for DeepSeek, OpenAI, OpenRouter, Qwen, Z.AI, and
// local OpenAI-compatible servers (matching @earendil-works/pi-ai v1.9.0).
package openai

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"pi-go/pkg/ai"
)

// DriverName is the canonical API identifier.
const DriverName = "openai-completions"

// Driver implements ai.APIDriver for OpenAI Chat Completions SSE endpoints.
type Driver struct {
	Client    *http.Client
	UserAgent string
}

const defaultSSEIdleTimeout = 90 * time.Second

func newDefaultHTTPClient() *http.Client {
	transport := &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   15 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          100,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   15 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ResponseHeaderTimeout: 90 * time.Second,
	}
	return &http.Client{Transport: transport}
}

// DefaultUserAgent is sent on outgoing OpenAI-family HTTP requests.
const DefaultUserAgent = "pi-go/1.9.2"

// New creates a new OpenAI Chat Completions driver with production-hardened transport timeouts.
func New() *Driver {
	return &Driver{
		Client:    newDefaultHTTPClient(),
		UserAgent: DefaultUserAgent,
	}
}

type idleWatchdogReader struct {
	r       io.Reader
	timer   *time.Timer
	timeout time.Duration
}

func (w *idleWatchdogReader) Read(p []byte) (int, error) {
	n, err := w.r.Read(p)
	if n > 0 {
		w.timer.Reset(w.timeout)
	}
	return n, err
}

// API returns "openai-completions".
func (d *Driver) API() string { return DriverName }

type resolvedCompat struct {
	supportsStore                               bool
	supportsDeveloperRole                       bool
	supportsReasoningEffort                     bool
	supportsUsageInStreaming                    bool
	supportsFinishReason                        bool
	maxTokensField                              string
	requiresToolResultName                      bool
	requiresAssistantAfterToolResult            bool
	requiresThinkingAsText                      bool
	requiresReasoningContentOnAssistantMessages bool
	thinkingFormat                              string
	supportsStrictMode                          bool
	supportsMidConvoSystemMessages              bool
	supportsMidConvoToolAdditions               bool
}

func resolveCompat(m ai.Model) resolvedCompat {
	prov := strings.ToLower(m.Provider)
	base := strings.ToLower(m.BaseURL)
	idLow := strings.ToLower(m.ID)

	isDeepSeek := prov == "deepseek" || strings.Contains(base, "deepseek.com")
	isAntLing := prov == "ant-ling" || strings.Contains(base, "api.ant-ling.com")
	isZai := prov == "zai" || prov == "zai-coding-cn" || strings.Contains(base, "api.z.ai") || strings.Contains(base, "open.bigmodel.cn")
	isOpenRouter := prov == "openrouter" || strings.Contains(base, "openrouter.ai")
	isMoonshot := prov == "moonshotai" || prov == "moonshotai-cn" || strings.Contains(base, "api.moonshot.")
	isDashScope := prov == "dashscope" || strings.Contains(base, "dashscope.aliyuncs.com")
	isTogether := prov == "together" || strings.Contains(base, "together.ai") || strings.Contains(base, "together.xyz")
	isGrok := prov == "xai" || strings.Contains(base, "api.x.ai")
	isNvidia := prov == "nvidia" || strings.Contains(base, "api.nvidia.com")
	isOpenAINative := prov == "openai" || prov == "azure" || strings.Contains(base, "api.openai.com") || strings.Contains(base, ".openai.azure.com")
	isOpenRouterDevRole := isOpenRouter && (strings.HasPrefix(idLow, "anthropic/") || strings.HasPrefix(idLow, "openai/"))

	isNonStandard := isDeepSeek || isAntLing || isZai || isMoonshot || isOpenRouter || isDashScope || isTogether || isGrok || isNvidia || !isOpenAINative

	c := resolvedCompat{
		supportsStore:                               isOpenAINative,
		supportsDeveloperRole:                       isOpenAINative || isOpenRouterDevRole,
		supportsReasoningEffort:                     !isZai && !isMoonshot && !isTogether && !isGrok && !isNvidia && !isAntLing,
		supportsUsageInStreaming:                    true,
		supportsFinishReason:                        true,
		maxTokensField:                              "max_completion_tokens",
		requiresReasoningContentOnAssistantMessages: isDeepSeek || (!isOpenRouter && (strings.Contains(idLow, "deepseek") || strings.Contains(idLow, "kimi"))),
		thinkingFormat:                              "openai",
	}
	if isNonStandard && !isOpenAINative && !isOpenRouter {
		c.maxTokensField = "max_tokens"
	}
	switch {
	case isDeepSeek, isAntLing:
		c.thinkingFormat = "deepseek"
	case isZai:
		c.thinkingFormat = "zai"
	case isTogether:
		c.thinkingFormat = "together"
	case isOpenRouter:
		c.thinkingFormat = "openrouter"
	}

	if mc := m.Compat; mc != nil {
		if mc.SupportsStore != nil {
			c.supportsStore = *mc.SupportsStore
		}
		if mc.SupportsDeveloperRole != nil {
			c.supportsDeveloperRole = *mc.SupportsDeveloperRole
		}
		if mc.SupportsReasoningEffort != nil {
			c.supportsReasoningEffort = *mc.SupportsReasoningEffort
		}
		if mc.SupportsUsageInStreaming != nil {
			c.supportsUsageInStreaming = *mc.SupportsUsageInStreaming
		}
		if mc.SupportsFinishReason != nil {
			c.supportsFinishReason = *mc.SupportsFinishReason
		}
		if mc.MaxTokensField != "" {
			c.maxTokensField = mc.MaxTokensField
		}
		if mc.RequiresToolResultName != nil {
			c.requiresToolResultName = *mc.RequiresToolResultName
		}
		if mc.RequiresAssistantAfterToolResult != nil {
			c.requiresAssistantAfterToolResult = *mc.RequiresAssistantAfterToolResult
		}
		if mc.RequiresThinkingAsText != nil {
			c.requiresThinkingAsText = *mc.RequiresThinkingAsText
		}
		if mc.RequiresReasoningContentOnAssistantMessages != nil {
			c.requiresReasoningContentOnAssistantMessages = *mc.RequiresReasoningContentOnAssistantMessages
		}
		if mc.ThinkingFormat != "" {
			tf := mc.ThinkingFormat
			if tf == "ant-ling" {
				tf = "deepseek"
			}
			c.thinkingFormat = tf
		}
		if mc.SupportsStrictMode != nil {
			c.supportsStrictMode = *mc.SupportsStrictMode
		}
		if mc.SupportsMidConvoSystemMessages != nil {
			c.supportsMidConvoSystemMessages = *mc.SupportsMidConvoSystemMessages
		}
		if mc.SupportsMidConvoToolAdditions != nil {
			c.supportsMidConvoToolAdditions = *mc.SupportsMidConvoToolAdditions
		}
	}
	return c
}

// Stream executes a streaming Chat Completions SSE request and emits normalized AssistantMessageEvents.
func (d *Driver) Stream(ctx context.Context, model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
	stream := ai.NewEventStream(256)
	compat := resolveCompat(model)
	normalized := ai.ResolveTranscript(transcript, compat.supportsMidConvoSystemMessages)

	go func() {
		output := ai.Message{
			Role:            ai.RoleAssistant,
			Content:         []ai.ContentBlock{},
			ContentIsBlocks: true,
			API:             model.API,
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

		apiKey, err := resolveClientKey(model, opts.APIKey, opts.Headers, model.Headers)
		if err != nil {
			failStream(err)
			return
		}

		payload, err := buildRequestPayload(model, normalized, opts, compat)
		if err != nil {
			failStream(err)
			return
		}
		bodyBytes, err := marshalNoEscape(payload)
		if err != nil {
			failStream(err)
			return
		}

		endpoint := buildCompletionsURL(model.BaseURL)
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

		resp, err := d.doWithRetry(reqCtx, httpClient, endpoint, apiKey, model, opts, bodyBytes)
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
		if err := consumeSSEStream(reqCtx, watchedBody, model, compat, &output, stream); err != nil {
			if idleTripped.Load() && ctx.Err() == nil {
				failStream(fmt.Errorf("%s SSE stream idle timeout after %s", model.Provider, idleTimeout))
				return
			}
			failStream(err)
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

func isAuthHeaderDisabled(model ai.Model) bool {
	return model.Compat != nil && model.Compat.AuthHeader != nil && !*model.Compat.AuthHeader
}

func resolveClientKey(model ai.Model, apiKey string, optHeaders, modelHeaders map[string]string) (string, error) {
	if isAuthHeaderDisabled(model) {
		return "unused", nil
	}
	if apiKey != "" {
		return apiKey, nil
	}
	for _, h := range []map[string]string{optHeaders, modelHeaders} {
		for k, v := range h {
			if (strings.EqualFold(k, "authorization") || strings.EqualFold(k, "cf-aig-authorization")) && strings.TrimSpace(v) != "" {
				return "unused", nil
			}
		}
	}
	return "", missingAPIKeyError(model.Provider)
}

func missingAPIKeyError(provider string) error {
	prov := strings.TrimSpace(provider)
	switch strings.ToLower(prov) {
	case "deepseek":
		return fmt.Errorf("No API key for provider: %s. Set DEEPSEEK_API_KEY, authenticate another provider with --login <provider> (e.g. openai, openai-codex, antigravity), select a configured provider with --provider <name>, or check --auth-status", prov)
	case OpenAIProviderID:
		return fmt.Errorf("No API key for provider: %s. Set OPENAI_API_KEY, run --login openai, select another provider with --provider <name>, or check --auth-status", prov)
	case OpenAICodexProviderID:
		return fmt.Errorf("No API key for provider: %s. Run --login openai-codex (or --login openai-codex-device), select another provider with --provider <name>, or check --auth-status", prov)
	default:
		return fmt.Errorf("No API key for provider: %s. Configure an API key in environment, models.json, or auth.json, run --login <provider> for a supported provider, select another provider with --provider <name>, or check --auth-status", prov)
	}
}

func buildCompletionsURL(baseURL string) string {
	b := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(b, "/chat/completions") {
		return b
	}
	// DeepSeek's baseUrl is "https://api.deepseek.com" -> OpenAI SDK appends "/chat/completions"
	// (DeepSeek supports both /chat/completions and /v1/chat/completions; local fake servers use ".../v1").
	return b + "/chat/completions"
}

func (d *Driver) doWithRetry(
	ctx context.Context,
	client *http.Client,
	endpoint, apiKey string,
	model ai.Model,
	opts ai.StreamOptions,
	bodyBytes []byte,
) (*http.Response, error) {
	return doHTTPWithRetry(ctx, client, d.UserAgent, endpoint, apiKey, model, opts, nil, bodyBytes)
}

func doHTTPWithRetry(
	ctx context.Context,
	client *http.Client,
	userAgent, endpoint, apiKey string,
	model ai.Model,
	opts ai.StreamOptions,
	defaultHeaders map[string]string,
	bodyBytes []byte,
) (*http.Response, error) {
	maxRetries := opts.MaxRetries
	if maxRetries < 0 {
		maxRetries = 0
	}
	maxDelay := opts.MaxRetryDelay
	if maxDelay <= 0 {
		maxDelay = 60 * time.Second
	}

	var lastErr error
	for attempt := 0; attempt <= maxRetries; attempt++ {
		if ctx.Err() != nil {
			return nil, errors.New("Request was aborted")
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Accept", "text/event-stream")
		if userAgent != "" {
			req.Header.Set("User-Agent", userAgent)
		}
		for k, v := range defaultHeaders {
			req.Header.Set(k, v)
		}
		if !isAuthHeaderDisabled(model) && apiKey != "" && apiKey != "unused" {
			req.Header.Set("Authorization", "Bearer "+apiKey)
		}
		for k, v := range model.Headers {
			req.Header.Set(k, v)
		}
		for k, v := range opts.Headers {
			req.Header.Set(k, v)
		}

		resp, err := client.Do(req)
		if err != nil {
			if ctx.Err() != nil {
				return nil, errors.New("Request was aborted")
			}
			lastErr = fmt.Errorf("%s network error: %w", model.Provider, err)
			if attempt < maxRetries {
				if sleepErr := sleepCtx(ctx, backoffDuration(attempt, 0, maxDelay)); sleepErr != nil {
					return nil, errors.New("Request was aborted")
				}
				continue
			}
			return nil, lastErr
		}

		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			return resp, nil
		}

		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		resp.Body.Close()
		formatted := formatHTTPError(model.Provider, resp.StatusCode, errBody)
		lastErr = errors.New(formatted)

		retryableStatus := resp.StatusCode == 408 || resp.StatusCode == 429 || (resp.StatusCode >= 500 && resp.StatusCode != 501)
		if retryableStatus && attempt < maxRetries && !isTerminalQuotaError(string(errBody)) {
			retryAfter := parseRetryAfterHeaders(resp.Header)
			if maxDelay > 0 && retryAfter > maxDelay {
				return nil, lastErr
			}
			if sleepErr := sleepCtx(ctx, backoffDuration(attempt, retryAfter, maxDelay)); sleepErr != nil {
				return nil, errors.New("Request was aborted")
			}
			continue
		}
		return nil, lastErr
	}
	return nil, lastErr
}

func isTerminalQuotaError(body string) bool {
	low := strings.ToLower(body)
	for _, kw := range []string{
		"gousagelimiterror",
		"freeusagelimiterror",
		"monthly usage limit reached",
		"insufficient_quota",
		"out of budget",
		"subscription_sharing_usage_limit_exceeded",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func parseRetryAfterHeaders(h http.Header) time.Duration {
	if msStr := strings.TrimSpace(h.Get("retry-after-ms")); msStr != "" {
		if ms, err := strconv.ParseFloat(msStr, 64); err == nil && ms > 0 {
			return time.Duration(ms * float64(time.Millisecond))
		}
	}
	return parseRetryAfter(h.Get("Retry-After"))
}

func formatHTTPError(provider string, status int, body []byte) string {
	trimmed := strings.TrimSpace(string(body))
	if trimmed == "" {
		return fmt.Sprintf("%s API error (%d): (no body)", provider, status)
	}
	// Extract standard {"error":{"message":"...", "code":"...", "type":"..."}} if present.
	var parsed struct {
		Error any    `json:"error"`
		Msg   string `json:"message"`
	}
	if json.Unmarshal(body, &parsed) == nil {
		switch e := parsed.Error.(type) {
		case string:
			if e != "" {
				return fmt.Sprintf("%s API error (%d): %s", provider, status, e)
			}
		case map[string]any:
			msg, _ := e["message"].(string)
			code, _ := e["code"].(string)
			typ, _ := e["type"].(string)
			if msg != "" {
				qual := firstNonEmpty(code, typ)
				if qual != "" && !strings.Contains(msg, qual) {
					return fmt.Sprintf("%s API error (%d) [%s]: %s", provider, status, qual, msg)
				}
				return fmt.Sprintf("%s API error (%d): %s", provider, status, msg)
			}
		}
		if parsed.Msg != "" {
			return fmt.Sprintf("%s API error (%d): %s", provider, status, parsed.Msg)
		}
	}
	return fmt.Sprintf("%s API error (%d): %s", provider, status, trimmed)
}

func firstNonEmpty(xs ...string) string {
	for _, x := range xs {
		if x != "" {
			return x
		}
	}
	return ""
}

func parseRetryAfter(h string) time.Duration {
	h = strings.TrimSpace(h)
	if h == "" {
		return 0
	}
	if secs, err := strconv.Atoi(h); err == nil && secs > 0 {
		return time.Duration(secs) * time.Second
	}
	if t, err := http.ParseTime(h); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

func backoffDuration(attempt int, retryAfter, maxDelay time.Duration) time.Duration {
	if retryAfter > 0 {
		return retryAfter
	}
	d := 500 * time.Millisecond * time.Duration(1<<min(attempt, 5))
	if maxDelay > 0 && d > maxDelay {
		return maxDelay
	}
	return d
}

func sleepCtx(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

func buildRequestPayload(model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions, compat resolvedCompat) (map[string]any, error) {
	messages := convertMessages(model, transcript, compat)
	requestTools := ai.GetCurrentTools(transcript.Messages)

	params := map[string]any{
		"model":    model.ID,
		"messages": messages,
		"stream":   true,
	}
	if compat.supportsUsageInStreaming {
		params["stream_options"] = map[string]any{"include_usage": true}
	}
	if compat.supportsStore {
		params["store"] = false
	}

	maxTok := opts.MaxTokens
	if maxTok <= 0 && model.MaxTokens > 0 {
		// Default sensible cap so providers requiring explicit max_tokens work smoothly.
		maxTok = min(model.MaxTokens, 32768)
	}
	if maxTok > 0 {
		if compat.maxTokensField == "max_tokens" {
			params["max_tokens"] = maxTok
		} else {
			params["max_completion_tokens"] = maxTok
		}
	}
	if opts.Temperature != nil {
		params["temperature"] = *opts.Temperature
	}

	if len(requestTools) > 0 {
		params["tools"] = convertTools(requestTools, compat)
	} else if hasToolHistory(transcript.Messages) {
		params["tools"] = []any{}
	}
	if opts.ToolChoice != "" {
		params["tool_choice"] = opts.ToolChoice
	}

	clamped := ai.ClampThinkingLevel(model, opts.Reasoning)
	hasReasoning := clamped != "" && clamped != ai.ThinkingOff

	if model.Reasoning {
		switch compat.thinkingFormat {
		case "deepseek":
			if hasReasoning {
				params["thinking"] = map[string]any{"type": "enabled"}
				if compat.supportsReasoningEffort {
					effort := mappedThinkingEffort(model, clamped)
					if effort != "" {
						params["reasoning_effort"] = effort
					}
				}
			} else {
				if v, exists := model.ThinkingLevelMap["off"]; !exists || v != nil {
					params["thinking"] = map[string]any{"type": "disabled"}
				}
			}
		case "zai":
			if hasReasoning {
				params["thinking"] = map[string]any{"type": "enabled", "clear_thinking": false}
				if compat.supportsReasoningEffort {
					if effort := mappedThinkingEffort(model, clamped); effort != "" {
						params["reasoning_effort"] = effort
					}
				}
			} else {
				params["thinking"] = map[string]any{"type": "disabled"}
			}
		case "qwen":
			params["enable_thinking"] = hasReasoning
			if hasReasoning && compat.supportsReasoningEffort {
				if effort := mappedThinkingEffort(model, clamped); effort != "" {
					params["reasoning_effort"] = effort
				}
			}
		case "qwen-chat-template":
			params["chat_template_kwargs"] = map[string]any{
				"enable_thinking":   hasReasoning,
				"preserve_thinking": true,
			}
		case "together":
			params["reasoning"] = map[string]any{"enabled": hasReasoning}
			if hasReasoning && compat.supportsReasoningEffort {
				if effort := mappedThinkingEffort(model, clamped); effort != "" {
					params["reasoning_effort"] = effort
				}
			}
		case "string-thinking":
			if hasReasoning {
				params["thinking"] = mappedThinkingEffort(model, clamped)
			} else if v, exists := model.ThinkingLevelMap["off"]; !exists || v != nil {
				if s, ok := v.(string); ok && s != "" {
					params["thinking"] = s
				} else {
					params["thinking"] = "none"
				}
			}
		case "openrouter":
			if hasReasoning {
				params["reasoning"] = map[string]any{"effort": mappedThinkingEffort(model, clamped)}
			} else if v, exists := model.ThinkingLevelMap["off"]; !exists || v != nil {
				if s, ok := v.(string); ok && s != "" {
					params["reasoning"] = map[string]any{"effort": s}
				} else {
					params["reasoning"] = map[string]any{"effort": "none"}
				}
			}
		default:
			if hasReasoning && compat.supportsReasoningEffort {
				if effort := mappedThinkingEffort(model, clamped); effort != "" {
					params["reasoning_effort"] = effort
				}
			} else if !hasReasoning && compat.supportsReasoningEffort && model.ThinkingLevelMap != nil {
				if offStr, ok := model.ThinkingLevelMap["off"].(string); ok && offStr != "" {
					params["reasoning_effort"] = offStr
				}
			}
		}
	}

	for k, v := range opts.SamplingParams {
		params[k] = v
	}
	return params, nil
}

func mappedThinkingEffort(model ai.Model, level ai.ThinkingLevel) string {
	if model.ThinkingLevelMap != nil {
		if v, ok := model.ThinkingLevelMap[string(level)]; ok {
			if s, isStr := v.(string); isStr {
				return s
			}
			if v == nil {
				return ""
			}
		}
	}
	return string(level)
}

func hasToolHistory(messages []ai.Message) bool {
	for _, m := range messages {
		if m.Role == ai.RoleToolResult {
			return true
		}
		if m.Role == ai.RoleAssistant && len(m.ToolCalls()) > 0 {
			return true
		}
	}
	return false
}

func normalizeToolCallID(model ai.Model, id string) string {
	if idx := strings.IndexByte(id, '|'); idx >= 0 {
		callID := sanitizeIDChars(id[:idx])
		itemID := sanitizeIDChars(id[idx+1:])
		combined := callID
		if itemID != "" {
			combined = callID + "_" + itemID
		}
		if len(combined) <= 40 {
			return combined
		}
		sum := sha256.Sum256([]byte(id))
		h := hex.EncodeToString(sum[:])[:8]
		prefixLen := max(1, 40-len(h)-1)
		if prefixLen > len(callID) {
			prefixLen = len(callID)
		}
		return callID[:prefixLen] + "_" + h
	}
	if model.Provider == "openai" && len(id) > 40 {
		return id[:40]
	}
	return id
}

func sanitizeIDChars(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

func convertMessages(model ai.Model, transcript ai.TranscriptContext, compat resolvedCompat) []map[string]any {
	transformed := ai.TransformMessages(transcript.Messages, model, func(id string) string {
		return normalizeToolCallID(model, id)
	})
	instructionRole := "system"
	if model.Reasoning && compat.supportsDeveloperRole {
		instructionRole = "developer"
	}

	out := make([]map[string]any, 0, len(transformed))
	var lastRole ai.Role

	for i := 0; i < len(transformed); i++ {
		msg := transformed[i]
		if compat.requiresAssistantAfterToolResult && lastRole == ai.RoleToolResult && msg.Role == ai.RoleUser {
			out = append(out, map[string]any{
				"role":    "assistant",
				"content": "I have processed the tool results.",
			})
		}

		switch msg.Role {
		case ai.RoleSystem:
			var text string
			if i == 0 {
				text = ai.GetSystemMessageText(msg)
			} else {
				text = ai.RenderSystemMessageUpdate(msg)
			}
			if text != "" {
				out = append(out, map[string]any{
					"role":    instructionRole,
					"content": text,
				})
			}

		case ai.RoleUser:
			if !msg.ContentIsBlocks {
				out = append(out, map[string]any{
					"role":    "user",
					"content": msg.RawText,
				})
			} else {
				parts := make([]map[string]any, 0, len(msg.Content))
				for _, item := range msg.Content {
					switch item.Type {
					case ai.ContentText:
						if item.Text != "" {
							parts = append(parts, map[string]any{"type": "text", "text": item.Text})
						}
					case ai.ContentImage:
						parts = append(parts, map[string]any{
							"type": "image_url",
							"image_url": map[string]any{
								"url": fmt.Sprintf("data:%s;base64,%s", item.MimeType, item.Data),
							},
						})
					}
				}
				if len(parts) == 0 {
					continue
				}
				out = append(out, map[string]any{
					"role":    "user",
					"content": parts,
				})
			}

		case ai.RoleAssistant:
			assistantMsg := map[string]any{
				"role": "assistant",
			}
			if compat.requiresAssistantAfterToolResult {
				assistantMsg["content"] = ""
			} else {
				assistantMsg["content"] = nil
			}

			var textParts []string
			var thinkingBlocks []ai.ContentBlock
			var nonEmptyThinking []ai.ContentBlock
			var toolCalls []ai.ContentBlock
			for _, b := range msg.Content {
				switch b.Type {
				case ai.ContentText:
					if strings.TrimSpace(b.Text) != "" {
						textParts = append(textParts, b.Text)
					}
				case ai.ContentThinking:
					thinkingBlocks = append(thinkingBlocks, b)
					if strings.TrimSpace(b.Thinking) != "" {
						nonEmptyThinking = append(nonEmptyThinking, b)
					}
				case ai.ContentToolCall:
					toolCalls = append(toolCalls, b)
				}
			}
			assistantText := strings.Join(textParts, "")
			replay := resolveReasoningReplay(thinkingBlocks, toolCalls)

			if len(nonEmptyThinking) > 0 {
				if compat.requiresThinkingAsText {
					var tParts []string
					for _, tb := range nonEmptyThinking {
						tParts = append(tParts, tb.Thinking)
					}
					combined := strings.Join(tParts, "\n\n")
					blocks := []map[string]any{{"type": "text", "text": combined}}
					for _, tp := range textParts {
						blocks = append(blocks, map[string]any{"type": "text", "text": tp})
					}
					assistantMsg["content"] = blocks
				} else {
					if assistantText != "" {
						assistantMsg["content"] = assistantText
					}
					if replay.kind != "details" {
						field := replay.field
						if field == "" {
							field = "reasoning_content"
						}
						if model.Provider == "opencode-go" && field == "reasoning" {
							field = "reasoning_content"
						}
						if isReasoningField(field) {
							var tParts []string
							for _, tb := range nonEmptyThinking {
								tParts = append(tParts, tb.Thinking)
							}
							assistantMsg[field] = strings.Join(tParts, "\n")
						}
					}
				}
			} else if assistantText != "" {
				assistantMsg["content"] = assistantText
			}

			if len(toolCalls) > 0 {
				wireCalls := make([]map[string]any, 0, len(toolCalls))
				for _, tc := range toolCalls {
					argsMap := tc.Arguments
					if argsMap == nil {
						argsMap = map[string]any{}
					}
					argsJSON, _ := marshalNoEscape(argsMap)
					wireCalls = append(wireCalls, map[string]any{
						"id":   tc.ID,
						"type": "function",
						"function": map[string]any{
							"name":      tc.Name,
							"arguments": string(argsJSON),
						},
					})
				}
				assistantMsg["tool_calls"] = wireCalls
			}

			switch replay.kind {
			case "details":
				assistantMsg["reasoning_details"] = replay.details
			case "opaque":
				assistantMsg["reasoning_opaque"] = replay.opaque
			}

			// Critical DeepSeek requirement: multi-turn reasoning conversations require
			// reasoning_content on EVERY assistant message (even empty string "").
			if compat.requiresReasoningContentOnAssistantMessages && model.Reasoning {
				if _, exists := assistantMsg["reasoning_content"]; !exists {
					assistantMsg["reasoning_content"] = ""
				}
			}

			hasContent := false
			switch c := assistantMsg["content"].(type) {
			case string:
				hasContent = len(c) > 0
			case []map[string]any:
				hasContent = len(c) > 0
			}
			if !hasContent && len(toolCalls) == 0 {
				continue
			}
			out = append(out, assistantMsg)

		case ai.RoleToolResult:
			var imageBlocks []map[string]any
			j := i
			for ; j < len(transformed) && transformed[j].Role == ai.RoleToolResult; j++ {
				tMsg := transformed[j]
				var texts []string
				hasImg := false
				for _, b := range tMsg.Content {
					if b.Type == ai.ContentText {
						texts = append(texts, b.Text)
					} else if b.Type == ai.ContentImage {
						hasImg = true
					}
				}
				textRes := strings.Join(texts, "\n")
				if textRes == "" {
					if hasImg {
						textRes = "(see attached image)"
					} else {
						textRes = "(no tool output)"
					}
				}
				wireTool := map[string]any{
					"role":         "tool",
					"content":      textRes,
					"tool_call_id": tMsg.ToolCallID,
				}
				if compat.requiresToolResultName && tMsg.ToolName != "" {
					wireTool["name"] = tMsg.ToolName
				}
				out = append(out, wireTool)

				if hasImg && model.SupportsImages() {
					for _, b := range tMsg.Content {
						if b.Type == ai.ContentImage {
							imageBlocks = append(imageBlocks, map[string]any{
								"type": "image_url",
								"image_url": map[string]any{
									"url": fmt.Sprintf("data:%s;base64,%s", b.MimeType, b.Data),
								},
							})
						}
					}
				}
			}
			i = j - 1
			if len(imageBlocks) > 0 {
				if compat.requiresAssistantAfterToolResult {
					out = append(out, map[string]any{
						"role":    "assistant",
						"content": "I have processed the tool results.",
					})
				}
				userImgParts := make([]map[string]any, 0, len(imageBlocks)+1)
				userImgParts = append(userImgParts, map[string]any{
					"type": "text",
					"text": "Attached image(s) from tool result:",
				})
				userImgParts = append(userImgParts, imageBlocks...)
				out = append(out, map[string]any{
					"role":    "user",
					"content": userImgParts,
				})
				lastRole = ai.RoleUser
			} else {
				lastRole = ai.RoleToolResult
			}
			continue
		}
		lastRole = msg.Role
	}
	return out
}

func convertTools(tools []ai.ToolDeclaration, compat resolvedCompat) []map[string]any {
	out := make([]map[string]any, 0, len(tools))
	for _, t := range tools {
		params := t.Parameters
		if params == nil {
			params = map[string]any{"type": "object", "properties": map[string]any{}}
		} else {
			if _, ok := params["type"]; !ok {
				cp := make(map[string]any, len(params)+2)
				for k, v := range params {
					cp[k] = v
				}
				cp["type"] = "object"
				if _, hasProps := cp["properties"]; !hasProps {
					cp["properties"] = map[string]any{}
				}
				params = cp
			}
		}
		fn := map[string]any{
			"name":        t.Name,
			"description": t.Description,
			"parameters":  params,
		}
		if compat.supportsStrictMode {
			fn["strict"] = false
		}
		out = append(out, map[string]any{
			"type":     "function",
			"function": fn,
		})
	}
	return out
}

// sseChunk mirrors OpenAI/DeepSeek streaming ChatCompletionChunk JSON.
type sseChunk struct {
	ID      string     `json:"id"`
	Model   string     `json:"model"`
	Usage   *rawUsage  `json:"usage"`
	Choices []sseChoice `json:"choices"`
}

type sseChoice struct {
	Index        int       `json:"index"`
	FinishReason *string   `json:"finish_reason"`
	Usage        *rawUsage `json:"usage"`
	Delta        sseDelta  `json:"delta"`
}

type sseDelta struct {
	Content          *string          `json:"content"`
	ReasoningContent *string          `json:"reasoning_content"`
	Reasoning        *string          `json:"reasoning"`
	ReasoningText    *string          `json:"reasoning_text"`
	ReasoningOpaque  *string          `json:"reasoning_opaque"`
	ReasoningDetails []map[string]any `json:"reasoning_details"`
	ToolCalls        []sseToolCall    `json:"tool_calls"`
}

type sseToolCall struct {
	Index    *int   `json:"index"`
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function *struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type rawUsage struct {
	PromptTokens          int `json:"prompt_tokens"`
	CompletionTokens      int `json:"completion_tokens"`
	PromptCacheHitTokens  *int `json:"prompt_cache_hit_tokens"`
	CachedTokens          *int `json:"cached_tokens"`
	PromptTokensDetails   *struct {
		CachedTokens     *int `json:"cached_tokens"`
		CacheWriteTokens int  `json:"cache_write_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails *struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

func parseUsage(ru *rawUsage, model ai.Model) ai.Usage {
	promptTokens := ru.PromptTokens
	cacheRead := 0
	cacheWrite := 0
	if ru.PromptTokensDetails != nil {
		if ru.PromptTokensDetails.CachedTokens != nil {
			cacheRead = *ru.PromptTokensDetails.CachedTokens
		}
		cacheWrite = ru.PromptTokensDetails.CacheWriteTokens
	} else if ru.PromptCacheHitTokens != nil {
		cacheRead = *ru.PromptCacheHitTokens
	} else if ru.CachedTokens != nil {
		cacheRead = *ru.CachedTokens
	}
	input := max(0, promptTokens-cacheRead-cacheWrite)
	outputTok := ru.CompletionTokens
	reasoningTok := 0
	if ru.CompletionTokensDetails != nil {
		reasoningTok = ru.CompletionTokensDetails.ReasoningTokens
	}
	u := ai.Usage{
		Input:       input,
		Output:      outputTok,
		CacheRead:   cacheRead,
		CacheWrite:  cacheWrite,
		Reasoning:   reasoningTok,
		TotalTokens: input + outputTok + cacheRead + cacheWrite,
	}
	ai.CalculateCost(model, &u)
	return u
}

func mapFinishReason(reason string) (ai.StopReason, string) {
	switch reason {
	case "", "stop", "end":
		return ai.StopComplete, ""
	case "length":
		return ai.StopLength, ""
	case "function_call", "tool_calls":
		return ai.StopToolUse, ""
	case "content_filter":
		return ai.StopError, "Provider finish_reason: content_filter"
	case "network_error":
		return ai.StopError, "Provider finish_reason: network_error"
	default:
		return ai.StopError, "Provider finish_reason: " + reason
	}
}

type activeToolCall struct {
	contentIdx  int
	partialArgs string
}

func consumeSSEStream(
	ctx context.Context,
	body io.Reader,
	model ai.Model,
	compat resolvedCompat,
	output *ai.Message,
	stream *ai.EventStream,
) error {
	br := bufio.NewReaderSize(body, 64*1024)

	textIdx := -1
	thinkingIdx := -1
	hasFinishReason := false
	byStreamIdx := make(map[int]*activeToolCall)
	byCallID := make(map[string]*activeToolCall)

	var streamedReasoningDetails []map[string]any
	var streamedReasoningField string
	var streamedReasoningOpaque string

	applyStreamedReplayData := func() {
		if thinkingIdx < 0 || thinkingIdx >= len(output.Content) {
			return
		}
		if len(streamedReasoningDetails) > 0 {
			if raw, err := marshalNoEscape(streamedReasoningDetails); err == nil {
				output.Content[thinkingIdx].ThinkingSignature = string(raw)
			}
		} else if streamedReasoningOpaque != "" {
			payload := map[string]any{"reasoning_opaque": streamedReasoningOpaque}
			if streamedReasoningField != "" {
				payload["field"] = streamedReasoningField
			}
			if raw, err := marshalNoEscape(payload); err == nil {
				output.Content[thinkingIdx].ThinkingSignature = string(raw)
			}
		}
	}

	ensureText := func() int {
		if textIdx < 0 {
			output.Content = append(output.Content, ai.TextBlock(""))
			textIdx = len(output.Content) - 1
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventTextStart,
				ContentIndex: textIdx,
				Partial:      &snap,
			})
		}
		return textIdx
	}

	ensureThinking := func(sig string) int {
		if thinkingIdx < 0 {
			output.Content = append(output.Content, ai.ThinkingBlock("", sig))
			thinkingIdx = len(output.Content) - 1
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingStart,
				ContentIndex: thinkingIdx,
				Partial:      &snap,
			})
		}
		return thinkingIdx
	}

	ensureToolCall := func(tc sseToolCall) *activeToolCall {
		var ac *activeToolCall
		if tc.Index != nil {
			ac = byStreamIdx[*tc.Index]
		}
		if ac == nil && tc.ID != "" {
			ac = byCallID[tc.ID]
		}
		name := ""
		if tc.Function != nil {
			name = tc.Function.Name
		}
		if ac == nil {
			output.Content = append(output.Content, ai.ToolCallBlock(tc.ID, name, map[string]any{}))
			ac = &activeToolCall{contentIdx: len(output.Content) - 1}
			if tc.Index != nil {
				byStreamIdx[*tc.Index] = ac
			}
			if tc.ID != "" {
				byCallID[tc.ID] = ac
			}
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventToolCallStart,
				ContentIndex: ac.contentIdx,
				Partial:      &snap,
			})
		} else {
			if tc.Index != nil {
				byStreamIdx[*tc.Index] = ac
			}
			if tc.ID != "" {
				if output.Content[ac.contentIdx].ID == "" {
					output.Content[ac.contentIdx].ID = tc.ID
				}
				byCallID[tc.ID] = ac
			}
			if output.Content[ac.contentIdx].Name == "" && name != "" {
				output.Content[ac.contentIdx].Name = name
			}
		}
		return ac
	}

	var dataLines []string
	processEvent := func() (bool, error) {
		if len(dataLines) == 0 {
			return false, nil
		}
		payload := strings.Join(dataLines, "\n")
		dataLines = dataLines[:0]
		trimmed := strings.TrimSpace(payload)
		if trimmed == "" {
			return false, nil
		}
		if trimmed == "[DONE]" {
			return true, nil
		}

		var chunk sseChunk
		if err := json.Unmarshal([]byte(trimmed), &chunk); err != nil {
			// Check for inline error payload in SSE stream
			var inlineErr struct {
				Error struct {
					Message string `json:"message"`
				} `json:"error"`
			}
			if json.Unmarshal([]byte(trimmed), &inlineErr) == nil && inlineErr.Error.Message != "" {
				return false, errors.New(inlineErr.Error.Message)
			}
			return false, nil
		}

		if output.ResponseID == "" && chunk.ID != "" {
			output.ResponseID = chunk.ID
		}
		if output.ResponseModel == "" && chunk.Model != "" && chunk.Model != model.ID {
			output.ResponseModel = chunk.Model
		}
		if chunk.Usage != nil {
			u := parseUsage(chunk.Usage, model)
			output.Usage = &u
		}

		if len(chunk.Choices) == 0 {
			return false, nil
		}
		choice := chunk.Choices[0]
		if chunk.Usage == nil && choice.Usage != nil {
			u := parseUsage(choice.Usage, model)
			output.Usage = &u
		}
		if choice.FinishReason != nil && *choice.FinishReason != "" {
			output.RawStopReason = *choice.FinishReason
			sr, errMsg := mapFinishReason(*choice.FinishReason)
			output.StopReason = sr
			if errMsg != "" {
				output.ErrorMessage = errMsg
			}
			hasFinishReason = true
		}

		delta := choice.Delta
		// Handle reasoning before content so combined reasoning+answer chunks keep thinking before text.
		var rField, rVal string
		switch {
		case delta.ReasoningContent != nil && *delta.ReasoningContent != "":
			rField, rVal = "reasoning_content", *delta.ReasoningContent
		case delta.Reasoning != nil && *delta.Reasoning != "":
			rField, rVal = "reasoning", *delta.Reasoning
		case delta.ReasoningText != nil && *delta.ReasoningText != "":
			rField, rVal = "reasoning_text", *delta.ReasoningText
		}
		if rField != "" {
			if model.Provider == "opencode-go" && rField == "reasoning" {
				rField = "reasoning_content"
			}
			streamedReasoningField = rField
			idx := ensureThinking(rField)
			output.Content[idx].Thinking += rVal
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingDelta,
				ContentIndex: idx,
				Delta:        rVal,
				Partial:      &snap,
			})
		}
		if delta.ReasoningOpaque != nil && *delta.ReasoningOpaque != "" {
			ensureThinking("")
			streamedReasoningOpaque = *delta.ReasoningOpaque
		}
		for _, rawDetail := range delta.ReasoningDetails {
			if norm, ok := parseOpenAIReasoningDetail(rawDetail); ok {
				ensureThinking("")
				streamedReasoningDetails = appendOpenAIReasoningDetail(streamedReasoningDetails, norm)
			}
		}

		if delta.Content != nil && *delta.Content != "" {
			idx := ensureText()
			output.Content[idx].Text += *delta.Content
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventTextDelta,
				ContentIndex: idx,
				Delta:        *delta.Content,
				Partial:      &snap,
			})
		}

		for _, tc := range delta.ToolCalls {
			ac := ensureToolCall(tc)
			argDelta := ""
			if tc.Function != nil && tc.Function.Arguments != "" {
				argDelta = tc.Function.Arguments
				ac.partialArgs += argDelta
				output.Content[ac.contentIdx].Arguments = ai.ParseStreamingJSON(ac.partialArgs)
			}
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventToolCallDelta,
				ContentIndex: ac.contentIdx,
				Delta:        argDelta,
				Partial:      &snap,
			})
		}
		return false, nil
	}

	for {
		if ctx.Err() != nil {
			applyStreamedReplayData()
			return errors.New("Request was aborted")
		}
		lineBytes, err := br.ReadBytes('\n')
		if len(lineBytes) > 0 {
			line := strings.TrimRight(string(lineBytes), "\r\n")
			if line == "" {
				done, procErr := processEvent()
				if procErr != nil {
					applyStreamedReplayData()
					return procErr
				}
				if done {
					break
				}
			} else if strings.HasPrefix(line, "data:") {
				val := strings.TrimPrefix(line, "data:")
				if strings.HasPrefix(val, " ") {
					val = val[1:]
				}
				dataLines = append(dataLines, val)
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				if _, procErr := processEvent(); procErr != nil {
					applyStreamedReplayData()
					return procErr
				}
				break
			}
			applyStreamedReplayData()
			if ctx.Err() != nil {
				return errors.New("Request was aborted")
			}
			return err
		}
	}

	// Finalize all blocks in content order.
	rawArgsByContentIdx := make(map[int]string)
	for _, ac := range byStreamIdx {
		rawArgsByContentIdx[ac.contentIdx] = ac.partialArgs
	}
	for _, ac := range byCallID {
		rawArgsByContentIdx[ac.contentIdx] = ac.partialArgs
	}

	for idx := range output.Content {
		b := &output.Content[idx]
		switch b.Type {
		case ai.ContentText:
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventTextEnd,
				ContentIndex: idx,
				Content:      b.Text,
				Partial:      &snap,
			})
		case ai.ContentThinking:
			applyStreamedReplayData()
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingEnd,
				ContentIndex: idx,
				Content:      b.Thinking,
				Partial:      &snap,
			})
		case ai.ContentToolCall:
			rawArgs := rawArgsByContentIdx[idx]
			args, argsErr := ai.ParseToolCallArguments(rawArgs)
			b.Arguments = args
			b.ArgumentsError = argsErr
			if b.ID == "" {
				b.ID = fmt.Sprintf("call_%d", idx+1)
			}
			tcCopy := *b
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventToolCallEnd,
				ContentIndex: idx,
				ToolCall:     &tcCopy,
				Partial:      &snap,
			})
		}
	}

	if ctx.Err() != nil {
		return errors.New("Request was aborted")
	}
	if !hasFinishReason && !compat.supportsFinishReason {
		if len(output.ToolCalls()) > 0 {
			output.StopReason = ai.StopToolUse
		} else {
			output.StopReason = ai.StopComplete
		}
	}
	if output.StopReason == ai.StopError {
		if output.ErrorMessage != "" {
			return errors.New(output.ErrorMessage)
		}
		return errors.New("Provider returned an error stop reason")
	}
	if (compat.supportsFinishReason && !hasFinishReason) || output.StopReason == ai.StopPending {
		return errors.New("Stream ended without finish_reason")
	}
	// If the model emitted tool calls despite reporting finish_reason "stop" (some proxies do),
	// normalize StopReason to StopToolUse unless truncated by length.
	if output.StopReason == ai.StopComplete && len(output.ToolCalls()) > 0 {
		output.StopReason = ai.StopToolUse
	}
	return nil
}

func marshalNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

// --- OpenAI-completions reasoning_details / reasoning_opaque replay helpers (matching pi-ai v1.9.0) ---

type decodedReasoningSignature struct {
	kind    string
	field   string
	details []map[string]any
	opaque  string
}

func isReasoningField(field string) bool {
	return field == "reasoning_content" || field == "reasoning" || field == "reasoning_text"
}

func hasValidCommonReasoningDetailFields(d map[string]any) bool {
	if id, exists := d["id"]; exists && id != nil {
		if _, ok := id.(string); !ok {
			return false
		}
	}
	if format, exists := d["format"]; exists && format != nil {
		if _, ok := format.(string); !ok {
			return false
		}
	}
	if idx, exists := d["index"]; exists && idx != nil {
		switch idx.(type) {
		case float64, int, int64:
		default:
			return false
		}
	}
	return true
}

func isOpenAIReasoningDetail(d map[string]any) bool {
	if d == nil || !hasValidCommonReasoningDetailFields(d) {
		return false
	}
	typ, _ := d["type"].(string)
	switch typ {
	case "reasoning.summary":
		_, ok := d["summary"].(string)
		return ok
	case "reasoning.encrypted":
		_, ok := d["data"].(string)
		return ok
	case "reasoning.text":
		if _, ok := d["text"].(string); !ok {
			return false
		}
		if sig, exists := d["signature"]; exists && sig != nil {
			if _, ok := sig.(string); !ok {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func cloneReasoningDetail(d map[string]any) map[string]any {
	cp := make(map[string]any, len(d)+1)
	for k, v := range d {
		cp[k] = v
	}
	return cp
}

// parseOpenAIReasoningDetail validates a streamed reasoning_details delta, normalizing
// signature-only reasoning.text deltas (where text is nil/omitted) to text: "".
func parseOpenAIReasoningDetail(d map[string]any) (map[string]any, bool) {
	if isOpenAIReasoningDetail(d) {
		return cloneReasoningDetail(d), true
	}
	if d != nil && hasValidCommonReasoningDetailFields(d) {
		typ, _ := d["type"].(string)
		txt, hasTxt := d["text"]
		sig, _ := d["signature"].(string)
		if typ == "reasoning.text" && (!hasTxt || txt == nil) && sig != "" {
			cp := cloneReasoningDetail(d)
			cp["text"] = ""
			return cp, true
		}
	}
	return nil, false
}

func reasoningDetailIndex(d map[string]any) (int, bool) {
	v, exists := d["index"]
	if !exists || v == nil {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return int(n), true
	case int:
		return n, true
	case int64:
		return int(n), true
	default:
		return 0, false
	}
}

func fillMissingCommonReasoningDetailFields(target, source map[string]any) {
	if v, ok := target["id"]; !ok || v == nil {
		if sv, sok := source["id"]; sok && sv != nil {
			target["id"] = sv
		}
	}
	if s, _ := target["format"].(string); s == "" {
		if sf, _ := source["format"].(string); sf != "" {
			target["format"] = sf
		}
	}
	if _, hasIdx := reasoningDetailIndex(target); !hasIdx {
		if _, sHasIdx := reasoningDetailIndex(source); sHasIdx {
			target["index"] = source["index"]
		}
	}
}

// appendOpenAIReasoningDetail merges consecutive reasoning.text or reasoning.summary deltas
// only when they share the same index (or index is omitted on either side); different indices
// and reasoning.encrypted entries remain discrete.
func appendOpenAIReasoningDetail(details []map[string]any, detail map[string]any) []map[string]any {
	if len(details) > 0 {
		last := details[len(details)-1]
		dIdx, dHas := reasoningDetailIndex(detail)
		lIdx, lHas := reasoningDetailIndex(last)
		sameIndex := !dHas || !lHas || dIdx == lIdx
		dType, _ := detail["type"].(string)
		lType, _ := last["type"].(string)
		if sameIndex && dType == "reasoning.text" && lType == "reasoning.text" {
			lt, _ := last["text"].(string)
			dt, _ := detail["text"].(string)
			last["text"] = lt + dt
			if dSig, _ := detail["signature"].(string); dSig != "" {
				if lSig, _ := last["signature"].(string); lSig == "" {
					last["signature"] = dSig
				}
			}
			fillMissingCommonReasoningDetailFields(last, detail)
			return details
		}
		if sameIndex && dType == "reasoning.summary" && lType == "reasoning.summary" {
			ls, _ := last["summary"].(string)
			ds, _ := detail["summary"].(string)
			last["summary"] = ls + ds
			fillMissingCommonReasoningDetailFields(last, detail)
			return details
		}
	}
	return append(details, cloneReasoningDetail(detail))
}

func decodeThinkingSignature(sig string) (decodedReasoningSignature, bool) {
	if sig == "" {
		return decodedReasoningSignature{}, false
	}
	if isReasoningField(sig) {
		return decodedReasoningSignature{kind: "field", field: sig}, true
	}
	switch sig[0] {
	case '[':
		var arr []map[string]any
		if json.Unmarshal([]byte(sig), &arr) != nil || len(arr) == 0 {
			return decodedReasoningSignature{}, false
		}
		for _, item := range arr {
			if !isOpenAIReasoningDetail(item) {
				return decodedReasoningSignature{}, false
			}
		}
		return decodedReasoningSignature{kind: "details", details: arr}, true
	case '{':
		var obj map[string]any
		if json.Unmarshal([]byte(sig), &obj) != nil {
			return decodedReasoningSignature{}, false
		}
		opaque, _ := obj["reasoning_opaque"].(string)
		if opaque == "" {
			return decodedReasoningSignature{}, false
		}
		if rawField, exists := obj["field"]; exists && rawField != nil {
			f, ok := rawField.(string)
			if !ok || !isReasoningField(f) {
				return decodedReasoningSignature{}, false
			}
			return decodedReasoningSignature{kind: "opaque", field: f, opaque: opaque}, true
		}
		return decodedReasoningSignature{kind: "opaque", opaque: opaque}, true
	default:
		return decodedReasoningSignature{}, false
	}
}

func decodeLegacyToolCallReasoningDetail(thoughtSig string) (map[string]any, bool) {
	if !strings.HasPrefix(thoughtSig, "{") {
		return nil, false
	}
	var obj map[string]any
	if json.Unmarshal([]byte(thoughtSig), &obj) != nil || !isOpenAIReasoningDetail(obj) {
		return nil, false
	}
	typ, _ := obj["type"].(string)
	id, _ := obj["id"].(string)
	data, _ := obj["data"].(string)
	if typ == "reasoning.encrypted" && id != "" && data != "" {
		return obj, true
	}
	return nil, false
}

func resolveReasoningReplay(thinkingBlocks, toolCalls []ai.ContentBlock) decodedReasoningSignature {
	sigs := make([]decodedReasoningSignature, len(thinkingBlocks))
	for i, tb := range thinkingBlocks {
		if dec, ok := decodeThinkingSignature(tb.ThinkingSignature); ok {
			sigs[i] = dec
		}
	}
	for _, s := range sigs {
		if s.kind == "details" {
			return s
		}
	}
	var legacy []map[string]any
	for _, tc := range toolCalls {
		if d, ok := decodeLegacyToolCallReasoningDetail(tc.ThoughtSignature); ok {
			legacy = append(legacy, d)
		}
	}
	if len(legacy) > 0 {
		return decodedReasoningSignature{kind: "details", details: legacy}
	}
	for i := len(sigs) - 1; i >= 0; i-- {
		if sigs[i].kind == "opaque" {
			return sigs[i]
		}
	}
	for i, tb := range thinkingBlocks {
		if strings.TrimSpace(tb.Thinking) != "" {
			if sigs[i].kind == "field" {
				return sigs[i]
			}
			break
		}
	}
	return decodedReasoningSignature{}
}

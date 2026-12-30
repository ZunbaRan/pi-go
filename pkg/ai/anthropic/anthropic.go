// Package anthropic implements the "anthropic-messages" streaming APIDriver for the Claude API
// and hosts compatible with it, such as the Kimi Coding Plan.
//
// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.
package anthropic

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strings"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/claudesub"
)

const (
	// DriverName is the canonical API identifier.
	DriverName = "anthropic-messages"
	// DefaultBaseURL is the Claude API.
	DefaultBaseURL = "https://api.anthropic.com"
	// APIVersion is sent as the anthropic-version header.
	APIVersion = "2023-06-01"

	defaultBetas        = "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"
	bindingControlsBeta = "thinking-binding-controls-2026-08-01"

	redactedPlaceholder = "[Reasoning redacted]"
	fallbackMaxTokens   = 16_384
	maxDefaultTokens    = 64_000
	minThinkingBudget   = 1024
)

// Driver implements ai.APIDriver for the Anthropic Messages API.
type Driver struct {
	Client *http.Client
}

// New creates a Messages API driver.
func New() *Driver { return &Driver{Client: ai.NewHTTPClient()} }

// API returns "anthropic-messages".
func (d *Driver) API() string { return DriverName }

// Stream executes a streaming Messages request.
func (d *Driver) Stream(ctx context.Context, model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
	turn := ai.NewTurn(model)
	build := func() (ai.StreamRequest, error) {
		isSub := model.Provider == ai.ProviderClaudeSubscription
		if !isSub && strings.HasPrefix(opts.APIKey, "sk-ant-oat") {
			return ai.StreamRequest{}, errors.New("this is a Claude subscription OAuth token; use provider \"claude-subscription\" instead of an API-key provider")
		}
		keyHeader := "X-Api-Key"
		if isSub {
			keyHeader = "Authorization"
		}
		header, err := ai.StreamHeaders(model, opts, keyHeader)
		if err != nil {
			return ai.StreamRequest{}, err
		}
		if header.Get("Anthropic-Version") == "" {
			header.Set("Anthropic-Version", APIVersion)
		}
		collapsed := ai.CollapseSystemMessages(transcript).Messages
		payload, betas := buildPayload(model, collapsed, opts)
		header.Set("Anthropic-Beta", joinBetas(header.Get("Anthropic-Beta"), betas))
		body, err := marshal(payload)
		if err != nil {
			return ai.StreamRequest{}, err
		}
		if isSub {
			acctUUID := ""
			dataDir := ""
			if opts.Env != nil {
				acctUUID = opts.Env["CLAUDE_SUBSCRIPTION_ACCOUNT_UUID"]
				dataDir = opts.Env["PI_CODING_AGENT_DIR"]
			}
			cloakedBody, cloakHeaders, cloakErr := claudesub.DefaultCloak.CloakRequest(body, model.ID, opts.SessionID, acctUUID, dataDir, true)
			if cloakErr != nil {
				return ai.StreamRequest{}, cloakErr
			}
			body = cloakedBody
			for k, v := range cloakHeaders {
				if strings.EqualFold(k, "Anthropic-Beta") {
					header.Set("Anthropic-Beta", joinBetas(v, betas))
				} else {
					header.Set(k, v)
				}
			}
		}
		return ai.StreamRequest{
			Client: d.Client, URL: messagesURL(model.BaseURL), Header: header, Body: body,
			Recover: func(status int, response []byte) []byte {
				if status != http.StatusBadRequest || !invalidSignature.Match(response) {
					return nil
				}
				// The replayed thinking no longer matches this history. Go on without it.
				payload["messages"] = convertMessages(model, withoutThinking(collapsed), rulesFor(model.ID), cacheControl(model, opts))
				fixed, err := marshal(payload)
				if err != nil {
					return nil
				}
				if isSub {
					acctUUID := ""
					dataDir := ""
					if opts.Env != nil {
						acctUUID = opts.Env["CLAUDE_SUBSCRIPTION_ACCOUNT_UUID"]
						dataDir = opts.Env["PI_CODING_AGENT_DIR"]
					}
					if reCloaked, _, cErr := claudesub.DefaultCloak.CloakRequest(fixed, model.ID, opts.SessionID, acctUUID, dataDir, true); cErr == nil {
						return reCloaked
					}
				}
				return fixed
			},
		}, nil
	}
	return turn.Run(ctx, opts, build, func(r io.Reader) error {
		return decodeStream(r, model, turn)
	})
}

func messagesURL(base string) string {
	base = strings.TrimRight(strings.TrimSpace(base), "/")
	switch {
	case base == "":
		base = DefaultBaseURL
	case strings.HasSuffix(base, "/messages"):
		return base
	}
	if u, err := url.Parse(base); err == nil && u.Path == "" {
		base += "/v1"
	}
	return base + "/messages"
}

func isClaudeAPI(base string) bool {
	if strings.TrimSpace(base) == "" {
		return true
	}
	u, err := url.Parse(strings.TrimSpace(base))
	return err == nil && strings.EqualFold(u.Hostname(), "api.anthropic.com")
}

func joinBetas(lists ...string) string {
	seen := map[string]bool{}
	var out []string
	for _, l := range lists {
		for _, b := range strings.Split(l, ",") {
			if b = strings.TrimSpace(b); b != "" && !seen[b] {
				seen[b] = true
				out = append(out, b)
			}
		}
	}
	return strings.Join(out, ",")
}

func marshal(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

func cacheControl(model ai.Model, opts ai.StreamOptions) map[string]any {
	retention := strings.TrimSpace(opts.CacheRetention)
	if retention == "" {
		retention = strings.TrimSpace(opts.Env["PI_CACHE_RETENTION"])
	}
	if retention == "none" {
		return nil
	}
	cc := map[string]any{"type": "ephemeral"}
	long := isClaudeAPI(model.BaseURL)
	if model.Compat != nil && model.Compat.SupportsLongCacheRetention != nil {
		long = *model.Compat.SupportsLongCacheRetention
	}
	if retention == "long" && long {
		cc["ttl"] = "1h"
	}
	return cc
}

var invalidSignature = regexp.MustCompile("(?i)invalid `?signature`? in `?thinking`? block")

func withoutThinking(messages []ai.Message) []ai.Message {
	out := make([]ai.Message, len(messages))
	for i, m := range messages {
		m = m.Clone()
		m.Content = slices.DeleteFunc(m.Content, func(b ai.ContentBlock) bool { return b.Type == ai.ContentThinking })
		out[i] = m
	}
	return out
}

// buildPayload returns the request body and the beta features it relies on.
func buildPayload(model ai.Model, messages []ai.Message, opts ai.StreamOptions) (map[string]any, string) {
	rules := rulesFor(model.ID)
	betas := defaultBetas
	cache := cacheControl(model, opts)

	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = fallbackMaxTokens
		if model.MaxTokens > 0 {
			maxTokens = min(model.MaxTokens, maxDefaultTokens)
		}
	}
	p := map[string]any{
		"model":      model.ID,
		"max_tokens": maxTokens,
		"stream":     true,
		"messages":   convertMessages(model, messages, rules, cache),
	}
	if system := strings.TrimSpace(ai.GetCurrentSystemPrompt(messages)); system != "" {
		p["system"] = []any{withCache(map[string]any{"type": "text", "text": system}, cache)}
	}

	tools := convertTools(ai.GetCurrentTools(messages), cache)
	if len(tools) > 0 {
		p["tools"] = tools
	}
	forced := false
	if len(tools) > 0 && opts.ToolChoice != "" {
		p["tool_choice"], forced = toolChoice(opts.ToolChoice, rules)
	}

	level := ai.ClampThinkingLevel(model, opts.Reasoning)
	thinks := model.Reasoning && level != ai.ThinkingOff && level != ""
	if forced && rules.off != offNever {
		thinks = false // a forced tool call and thinking exclude each other
	}
	switch {
	case !model.Reasoning:
	case rules.adaptive && (thinks || rules.off == offNever):
		thinking := map[string]any{"type": "adaptive"}
		effort := "low"
		if thinks {
			thinking["display"] = "summarized"
			effort = effortFor(model, level, rules)
		}
		if rules.bindsHistory && isClaudeAPI(model.BaseURL) {
			// Compaction, tool changes and a new system prompt all edit the history; drop the
			// thinking they invalidate instead of failing the request.
			thinking["block_binding"] = map[string]any{"prefix_mismatch_behavior": "drop_block"}
			betas = joinBetas(betas, bindingControlsBeta)
		}
		p["thinking"] = thinking
		p["output_config"] = map[string]any{"effort": effort}
	case thinks:
		budget := min(thinkingBudgets[level], maxTokens-minThinkingBudget)
		if thinks = budget >= minThinkingBudget; thinks {
			p["thinking"] = map[string]any{"type": "enabled", "budget_tokens": budget}
		}
	case rules.off == offDisabled:
		p["thinking"] = map[string]any{"type": "disabled"}
	case rules.off == offBetweenTools:
		p["thinking"] = map[string]any{"type": "between_tools"}
	}

	sampling := rules.sampling && !thinks
	if opts.Temperature != nil && sampling {
		p["temperature"] = *opts.Temperature
	}
	for k, v := range opts.SamplingParams {
		if !sampling && (k == "temperature" || k == "top_p" || k == "top_k") {
			continue
		}
		p[k] = v
	}
	return p, betas
}

var thinkingBudgets = map[ai.ThinkingLevel]int{
	ai.ThinkingMinimal: 1024,
	ai.ThinkingLow:     4096,
	ai.ThinkingMedium:  10_240,
	ai.ThinkingHigh:    20_480,
	ai.ThinkingXHigh:   32_000,
	ai.ThinkingMax:     32_000,
}

func effortFor(model ai.Model, level ai.ThinkingLevel, rules modelRules) string {
	effort := string(level)
	if s, ok := model.ThinkingLevelMap[effort].(string); ok && s != "" {
		effort = s
	}
	switch {
	case effort == "minimal":
		return "low"
	case effort == "xhigh" && !rules.xhigh:
		return "high"
	}
	return effort
}

// toolChoice converts a pi tool choice ("auto", "none", "any", "required" or a tool name).
func toolChoice(choice string, rules modelRules) (value map[string]any, forced bool) {
	switch choice {
	case "auto", "none":
		return map[string]any{"type": choice}, false
	}
	if !rules.forcedTool {
		return map[string]any{"type": "auto"}, false
	}
	if choice == "any" || choice == "required" {
		return map[string]any{"type": "any"}, true
	}
	return map[string]any{"type": "tool", "name": choice}, true
}

func convertTools(tools []ai.ToolDeclaration, cache map[string]any) []any {
	out := make([]any, 0, len(tools))
	for i, t := range tools {
		schema := map[string]any{"type": "object", "properties": map[string]any{}}
		for k, v := range t.Parameters {
			schema[k] = v
		}
		tool := map[string]any{"name": t.Name, "description": t.Description, "input_schema": schema}
		if i == len(tools)-1 {
			tool = withCache(tool, cache)
		}
		out = append(out, tool)
	}
	return out
}

func withCache(block, cache map[string]any) map[string]any {
	if cache != nil {
		block["cache_control"] = cache
	}
	return block
}

var invalidToolID = regexp.MustCompile(`[^a-zA-Z0-9_-]`)

// normalizeToolID fits another provider's tool call ID to ^[a-zA-Z0-9_-]{1,64}$.
func normalizeToolID(id string) string {
	clean := invalidToolID.ReplaceAllString(id, "_")
	if len(clean) > 64 {
		sum := sha256.Sum256([]byte(id))
		clean = clean[:55] + "_" + hex.EncodeToString(sum[:4])
	}
	return clean
}

func convertMessages(model ai.Model, messages []ai.Message, rules modelRules, cache map[string]any) []any {
	out := []any{}
	var results []any // consecutive tool results share one user message
	flush := func() {
		if len(results) > 0 {
			out = append(out, map[string]any{"role": "user", "content": results})
			results = nil
		}
	}
	for _, m := range ai.TransformMessages(messages, model, normalizeToolID) {
		if m.Role != ai.RoleToolResult {
			flush()
		}
		switch m.Role {
		case ai.RoleUser:
			if blocks := convertUserBlocks(m.ContentBlocks()); len(blocks) > 0 {
				out = append(out, map[string]any{"role": "user", "content": blocks})
			}
		case ai.RoleAssistant:
			if blocks := convertAssistantBlocks(m.Content, rules); len(blocks) > 0 {
				out = append(out, map[string]any{"role": "assistant", "content": blocks})
			}
		case ai.RoleToolResult:
			blocks := convertUserBlocks(m.ContentBlocks())
			if m.IsError {
				blocks = textOnly(blocks) // failed results may only hold text
			}
			if len(blocks) == 0 {
				blocks = []any{map[string]any{"type": "text", "text": "(no output)"}}
			}
			r := map[string]any{"type": "tool_result", "tool_use_id": m.ToolCallID, "content": blocks}
			if m.IsError {
				r["is_error"] = true
			}
			results = append(results, r)
		}
	}
	flush()

	// Cache the conversation up to its newest user message.
	for i := len(out) - 1; i >= 0; i-- {
		msg := out[i].(map[string]any)
		if msg["role"] == "user" {
			blocks := msg["content"].([]any)
			withCache(blocks[len(blocks)-1].(map[string]any), cache)
			break
		}
	}
	return out
}

func convertUserBlocks(blocks []ai.ContentBlock) []any {
	var out []any
	for _, b := range blocks {
		switch b.Type {
		case ai.ContentText:
			if strings.TrimSpace(b.Text) != "" {
				out = append(out, map[string]any{"type": "text", "text": b.Text})
			}
		case ai.ContentImage:
			out = append(out, map[string]any{
				"type":   "image",
				"source": map[string]any{"type": "base64", "media_type": b.MimeType, "data": b.Data},
			})
		}
	}
	return out
}

func textOnly(blocks []any) []any {
	var out []any
	for _, b := range blocks {
		if b.(map[string]any)["type"] == "text" {
			out = append(out, b)
		}
	}
	return out
}

func convertAssistantBlocks(blocks []ai.ContentBlock, rules modelRules) []any {
	var out []any
	for _, b := range blocks {
		switch b.Type {
		case ai.ContentThinking:
			switch {
			case b.Redacted:
				if b.ThinkingSignature != "" {
					out = append(out, map[string]any{"type": "redacted_thinking", "data": b.ThinkingSignature})
				}
			case b.ThinkingSignature != "" || !rules.claude:
				// Signed blocks go back exactly as they came, even with empty text.
				out = append(out, map[string]any{"type": "thinking", "thinking": b.Thinking, "signature": b.ThinkingSignature})
			}
		case ai.ContentText:
			if strings.TrimSpace(b.Text) != "" {
				out = append(out, map[string]any{"type": "text", "text": b.Text})
			}
		case ai.ContentToolCall:
			args := b.Arguments
			if args == nil {
				args = map[string]any{}
			}
			out = append(out, map[string]any{"type": "tool_use", "id": b.ID, "name": b.Name, "input": args})
		}
	}
	return out
}

type wireUsage struct {
	Input      *int `json:"input_tokens"`
	Output     *int `json:"output_tokens"`
	CacheRead  *int `json:"cache_read_input_tokens"`
	CacheWrite *int `json:"cache_creation_input_tokens"`
	Creation   *struct {
		Hour int `json:"ephemeral_1h_input_tokens"`
	} `json:"cache_creation"`
}

type wireEvent struct {
	Type    string `json:"type"`
	Index   int    `json:"index"`
	Message *struct {
		ID    string    `json:"id"`
		Model string    `json:"model"`
		Usage wireUsage `json:"usage"`
	} `json:"message"`
	ContentBlock struct {
		Type      string          `json:"type"`
		Text      string          `json:"text"`
		Thinking  string          `json:"thinking"`
		Signature string          `json:"signature"`
		Data      string          `json:"data"`
		ID        string          `json:"id"`
		Name      string          `json:"name"`
		Input     json.RawMessage `json:"input"`
	} `json:"content_block"`
	Delta struct {
		Type        string `json:"type"`
		Text        string `json:"text"`
		Thinking    string `json:"thinking"`
		Signature   string `json:"signature"`
		PartialJSON string `json:"partial_json"`
		StopReason  string `json:"stop_reason"`
		StopDetails *struct {
			Category    string `json:"category"`
			Explanation string `json:"explanation"`
		} `json:"stop_details"`
	} `json:"delta"`
	Usage wireUsage `json:"usage"`
	Error any       `json:"error"`
}

// openBlock tracks a content block that is still streaming.
type openBlock struct {
	kind     string
	index    int // in Message.Content
	input    string
	streamed bool
}

func decodeStream(r io.Reader, model ai.Model, turn *ai.Turn) error {
	msg := &turn.Message
	blocks := map[int]*openBlock{}
	hourWrites := 0
	complete := false

	addUsage := func(u wireUsage) {
		for _, f := range []struct {
			from *int
			to   *int
		}{{u.Input, &msg.Usage.Input}, {u.Output, &msg.Usage.Output}, {u.CacheRead, &msg.Usage.CacheRead}, {u.CacheWrite, &msg.Usage.CacheWrite}} {
			if f.from != nil {
				*f.to = *f.from
			}
		}
		if u.Creation != nil {
			hourWrites = u.Creation.Hour
		}
		us := msg.Usage
		us.TotalTokens = us.Input + us.Output + us.CacheRead + us.CacheWrite
		ai.CalculateCost(model, us)
		if hourWrites > 0 && us.CacheWrite > 0 {
			// Prices list the 5-minute write rate (1.25x input); one-hour writes cost 2x input.
			extra := us.Cost.CacheWrite * 0.6 * float64(min(hourWrites, us.CacheWrite)) / float64(us.CacheWrite)
			us.Cost.CacheWrite += extra
			us.Cost.Total += extra
		}
	}
	closeBlock := func(b *openBlock) {
		switch b.kind {
		case "text":
			turn.CloseText(b.index)
		case "thinking", "redacted_thinking":
			turn.CloseThinking(b.index)
		case "tool_use":
			if !b.streamed && b.input != "" {
				turn.AppendToolCall(b.index, b.input)
			}
			turn.CloseToolCall(b.index)
		}
	}

	err := ai.ReadSSE(r, func(data []byte) error {
		var ev wireEvent
		if err := json.Unmarshal(data, &ev); err != nil {
			return fmt.Errorf("%s sent an invalid stream event: %w", model.Provider, err)
		}
		switch ev.Type {
		case "message_start":
			if ev.Message != nil {
				msg.ResponseID, msg.ResponseModel = ev.Message.ID, ev.Message.Model
				addUsage(ev.Message.Usage)
			}
		case "content_block_start":
			cb := ev.ContentBlock
			b := &openBlock{kind: cb.Type}
			switch cb.Type {
			case "text":
				b.index = turn.OpenText()
				turn.AppendText(b.index, cb.Text)
			case "thinking":
				b.index = turn.OpenThinking()
				msg.Content[b.index].ThinkingSignature = cb.Signature
				turn.AppendThinking(b.index, cb.Thinking)
			case "redacted_thinking":
				b.index = turn.OpenThinking()
				c := &msg.Content[b.index]
				c.Thinking, c.ThinkingSignature, c.Redacted = redactedPlaceholder, cb.Data, true
			case "tool_use":
				b.index = turn.OpenToolCall(cb.ID, cb.Name)
				if s := strings.TrimSpace(string(cb.Input)); s != "{}" && s != "null" {
					b.input = s // some hosts send the whole input up front
				}
			}
			blocks[ev.Index] = b
		case "content_block_delta":
			b := blocks[ev.Index]
			if b == nil {
				return nil
			}
			switch {
			case ev.Delta.Type == "text_delta" && b.kind == "text":
				turn.AppendText(b.index, ev.Delta.Text)
			case ev.Delta.Type == "thinking_delta" && b.kind == "thinking":
				turn.AppendThinking(b.index, ev.Delta.Thinking)
			case ev.Delta.Type == "signature_delta" && b.kind == "thinking":
				msg.Content[b.index].ThinkingSignature += ev.Delta.Signature
			case ev.Delta.Type == "input_json_delta" && b.kind == "tool_use":
				b.streamed = b.streamed || ev.Delta.PartialJSON != ""
				turn.AppendToolCall(b.index, ev.Delta.PartialJSON)
			}
		case "content_block_stop":
			if b := blocks[ev.Index]; b != nil {
				delete(blocks, ev.Index)
				closeBlock(b)
			}
		case "message_delta":
			addUsage(ev.Usage)
			if ev.Delta.StopReason != "" {
				msg.RawStopReason = ev.Delta.StopReason
				explanation := ""
				if d := ev.Delta.StopDetails; d != nil {
					explanation = d.Explanation
					if explanation == "" {
						explanation = d.Category
					}
				}
				reason, err := mapStopReason(ev.Delta.StopReason, explanation)
				if err != nil {
					return err
				}
				msg.StopReason = reason
			}
		case "message_stop":
			complete = true
			return io.EOF
		case "error":
			message, kind := ai.ParseErrorObject(ev.Error)
			if message == "" {
				message = string(data)
			}
			if kind != "" {
				kind = " [" + kind + "]"
			}
			return fmt.Errorf("%s API error%s: %s", model.Provider, kind, message)
		}
		return nil
	})
	if err != nil {
		return err
	}
	if !complete && msg.StopReason == ai.StopPending {
		return fmt.Errorf("%s stream ended before message_stop", model.Provider)
	}
	for _, i := range slices.Sorted(maps.Keys(blocks)) {
		closeBlock(blocks[i])
	}
	return nil
}

func mapStopReason(reason, explanation string) (ai.StopReason, error) {
	switch reason {
	case "max_tokens", "model_context_window_exceeded":
		return ai.StopLength, nil
	case "tool_use":
		return ai.StopToolUse, nil
	case "refusal":
		if explanation == "" {
			explanation = "no reason given"
		}
		return "", fmt.Errorf("the model declined this request (refusal): %s", explanation)
	case "schema_enforcement_failed":
		return "", errors.New("the model's output did not match the required schema (schema_enforcement_failed)")
	default: // end_turn, stop_sequence, pause_turn
		return ai.StopComplete, nil
	}
}

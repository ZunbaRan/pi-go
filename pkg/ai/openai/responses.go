package openai

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"pi-go/pkg/ai"
)

// ResponsesDriverName is the canonical API identifier for OpenAI's /v1/responses protocol.
const ResponsesDriverName = "openai-responses"

const (
	openAIResponsesMinOutputTokens = 16
	openAIPromptCacheKeyMaxRunes   = 64
	chatGPTUsageURL                = "https://chatgpt.com/settings/usage"
)

var openAIToolCallProviders = map[string]bool{
	"openai":       true,
	"openai-codex": true,
	"opencode":     true,
}

// ResponsesDriver implements ai.APIDriver for OpenAI Responses SSE endpoints (/v1/responses),
// supporting official OpenAI API keys, "Sign in with ChatGPT" direct OAuth tokens, Azure OpenAI,
// OpenRouter, and arbitrary custom OpenAI-Responses-compatible gateways.
type ResponsesDriver struct {
	Client    *http.Client
	UserAgent string
	Endpoint  Endpoint
}

// NewResponses creates a new OpenAI Responses driver with production-hardened transport timeouts.
func NewResponses() *ResponsesDriver {
	return &ResponsesDriver{
		Client:    ai.NewHTTPClient(),
		UserAgent: DefaultUserAgent,
	}
}

// API returns "openai-responses" unless Endpoint overrides it.
func (d *ResponsesDriver) API() string { return firstNonEmpty(d.Endpoint.API, ResponsesDriverName) }

type resolvedResponsesCompat struct {
	supportsStore                   bool
	supportsDeveloperRole           bool
	supportsMidConvoSystemMessages  bool
	sessionAffinityFormat           string
	supportsLongCacheRetention      bool
	supportsStrictMode              bool
	supportsOpenAIGrammarTools      bool
	supportsAdditionalTools         bool
	supportsToolSearch              bool
	supportsExplicitPromptCacheMode bool
	supportsMaxOutputTokens         bool
	supportsReasoningEffort         bool
}

func detectResponsesSessionAffinity(m ai.Model) string {
	if strings.EqualFold(m.Provider, "openrouter") || strings.Contains(strings.ToLower(m.BaseURL), "openrouter.ai") {
		return "openrouter"
	}
	return "openai"
}

func resolveResponsesCompat(m ai.Model) resolvedResponsesCompat {
	c := resolvedResponsesCompat{
		supportsStore:                  false,
		supportsDeveloperRole:          true,
		supportsMidConvoSystemMessages: false,
		sessionAffinityFormat:          detectResponsesSessionAffinity(m),
		supportsLongCacheRetention:     true,
		supportsStrictMode:             false,
		supportsMaxOutputTokens:        true,
		supportsReasoningEffort:        true,
	}
	if mc := m.Compat; mc != nil {
		if mc.SupportsStore != nil {
			c.supportsStore = *mc.SupportsStore
		}
		if mc.SupportsDeveloperRole != nil {
			c.supportsDeveloperRole = *mc.SupportsDeveloperRole
		}
		if mc.SupportsMidConvoSystemMessages != nil {
			c.supportsMidConvoSystemMessages = *mc.SupportsMidConvoSystemMessages
		}
		if mc.SessionAffinityFormat != "" {
			c.sessionAffinityFormat = mc.SessionAffinityFormat
		}
		if mc.SupportsLongCacheRetention != nil {
			c.supportsLongCacheRetention = *mc.SupportsLongCacheRetention
		}
		if mc.SupportsStrictMode != nil {
			c.supportsStrictMode = *mc.SupportsStrictMode
		}
		if mc.SupportsOpenAIGrammarTools != nil {
			c.supportsOpenAIGrammarTools = *mc.SupportsOpenAIGrammarTools
		}
		if mc.SupportsAdditionalTools != nil {
			c.supportsAdditionalTools = *mc.SupportsAdditionalTools
		}
		if mc.SupportsToolSearch != nil {
			c.supportsToolSearch = *mc.SupportsToolSearch
		}
		if mc.SupportsExplicitPromptCacheMode != nil {
			c.supportsExplicitPromptCacheMode = *mc.SupportsExplicitPromptCacheMode
		}
		if mc.SupportsMaxOutputTokens != nil {
			c.supportsMaxOutputTokens = *mc.SupportsMaxOutputTokens
		}
		if mc.SupportsReasoningEffort != nil {
			c.supportsReasoningEffort = *mc.SupportsReasoningEffort
		}
	}
	return c
}

// isChatGPTSignIn reports whether the request uses an OpenAI "Sign in with ChatGPT"
// OAuth access token directly against https://api.openai.com/v1 (which rejects
// max_output_tokens, temperature, prompt_cache_retention, and prompt_cache_options).
func isChatGPTSignIn(model ai.Model, apiKey string) bool {
	if model.Provider != "openai" {
		return false
	}
	base := strings.TrimRight(strings.TrimSpace(model.BaseURL), "/")
	if base != "https://api.openai.com/v1" {
		return false
	}
	return apiKey != "" && apiKey != "unused" && !strings.HasPrefix(apiKey, "sk-")
}

func resolveCacheRetention(explicit string, env map[string]string) string {
	if s := strings.TrimSpace(explicit); s != "" {
		return s
	}
	if env != nil {
		if strings.TrimSpace(env["PI_CACHE_RETENTION"]) == "long" {
			return "long"
		}
	}
	return "short"
}

func clampPromptCacheKey(key string) string {
	s := strings.TrimSpace(key)
	if s == "" {
		return ""
	}
	runes := []rune(s)
	if len(runes) <= openAIPromptCacheKeyMaxRunes {
		return s
	}
	return string(runes[:openAIPromptCacheKeyMaxRunes])
}

func buildResponsesURL(baseURL string) string {
	b := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if b == "" {
		return "https://api.openai.com/v1/responses"
	}
	if strings.HasSuffix(b, "/responses") {
		return b
	}
	return b + "/responses"
}

// Stream executes a streaming OpenAI Responses SSE request (/v1/responses).
func (d *ResponsesDriver) Stream(ctx context.Context, model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
	stream := ai.NewEventStream(256)
	compat := resolveResponsesCompat(model)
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
			msg := err.Error()
			if strings.Contains(msg, "subscription_sharing_usage_limit_exceeded") && !strings.Contains(msg, chatGPTUsageURL) {
				msg = msg + "\nCheck your ChatGPT usage: " + chatGPTUsageURL
			}
			output.ErrorMessage = msg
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

		payload := buildResponsesPayload(model, normalized, opts, compat, apiKey)
		bodyBytes, err := marshalNoEscape(payload)
		if err != nil {
			failStream(err)
			return
		}

		cacheRetention := resolveCacheRetention(opts.CacheRetention, opts.Env)
		var affinityHeaders map[string]string
		if cacheRetention != "none" && strings.TrimSpace(opts.SessionID) != "" && compat.sessionAffinityFormat != "none" {
			sid := strings.TrimSpace(opts.SessionID)
			affinityHeaders = make(map[string]string, 2)
			if compat.sessionAffinityFormat == "openrouter" {
				affinityHeaders["x-session-id"] = sid
			} else {
				if compat.sessionAffinityFormat == "openai" {
					affinityHeaders["session_id"] = sid
				}
				affinityHeaders["x-client-request-id"] = sid
			}
		}

		endpoint := buildResponsesURL(model.BaseURL)
		if d.Endpoint.URL != nil {
			if endpoint, err = d.Endpoint.URL(model, opts.Env); err != nil {
				failStream(err)
				return
			}
		}
		reqCtx, watchdog := ai.NewIdleWatchdog(ctx, opts.Timeout)
		defer watchdog.Stop()

		resp, err := post(reqCtx, watchdog, d.Client, d.UserAgent, endpoint, d.Endpoint.KeyHeader, apiKey, model, opts, affinityHeaders, bodyBytes)
		if err != nil {
			if watchdog.Tripped() && ctx.Err() == nil {
				failStream(fmt.Errorf("%s stream request timed out after %s", model.Provider, watchdog.Timeout()))
				return
			}
			failStream(err)
			return
		}
		defer resp.Body.Close()
		watchdog.Reset(0)

		startSnap := output.Clone()
		stream.Push(ai.AssistantMessageEvent{
			Type:    ai.AssistantEventStart,
			Partial: &startSnap,
		})

		if err := processResponsesSSE(reqCtx, watchdog.Reader(resp.Body), model, opts.ServiceTier, false, &output, stream); err != nil {
			if watchdog.Tripped() && ctx.Err() == nil {
				failStream(fmt.Errorf("%s SSE stream idle timeout after %s", model.Provider, watchdog.Timeout()))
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
			failStream(errors.New("OpenAI Responses stream ended without a stop reason"))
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

type responsesMessageConvertOptions struct {
	includeSystemPrompt            bool
	supportsMidConvoSystemMessages bool
	supportsAdditionalTools        bool
	supportsToolSearch             bool
	supportsStrictMode             bool
	defaultStrict                  any // bool or nil (null)
}

func buildResponsesPayload(
	model ai.Model,
	transcript ai.TranscriptContext,
	opts ai.StreamOptions,
	compat resolvedResponsesCompat,
	apiKey string,
) map[string]any {
	anchorsTools := compat.supportsAdditionalTools || compat.supportsToolSearch
	requestTools := resolveResponsesRequestTools(transcript.Messages, anchorsTools)
	inputItems := convertResponsesMessages(model, transcript, responsesMessageConvertOptions{
		includeSystemPrompt:            true,
		supportsMidConvoSystemMessages: compat.supportsMidConvoSystemMessages,
		supportsAdditionalTools:        compat.supportsAdditionalTools,
		supportsToolSearch:             compat.supportsToolSearch,
		supportsStrictMode:             compat.supportsStrictMode,
		defaultStrict:                  false,
	})

	cacheRetention := resolveCacheRetention(opts.CacheRetention, opts.Env)
	omitChatGPTUnsupported := isChatGPTSignIn(model, apiKey)

	payload := map[string]any{
		"model":  model.ID,
		"input":  inputItems,
		"stream": true,
		"store":  compat.supportsStore,
	}
	if cacheRetention != "none" {
		if cacheKey := clampPromptCacheKey(opts.SessionID); cacheKey != "" {
			payload["prompt_cache_key"] = cacheKey
		}
	}
	if !omitChatGPTUnsupported {
		if cacheRetention == "long" && compat.supportsLongCacheRetention && !compat.supportsExplicitPromptCacheMode {
			payload["prompt_cache_retention"] = "24h"
		}
		if compat.supportsExplicitPromptCacheMode {
			switch cacheRetention {
			case "none":
				payload["prompt_cache_options"] = map[string]any{"mode": "explicit"}
			case "long":
				if compat.supportsLongCacheRetention {
					payload["prompt_cache_options"] = map[string]any{"ttl": "30m"}
				}
			}
		}
		maxTok := opts.MaxTokens
		if maxTok <= 0 && model.MaxTokens > 0 && compat.supportsMaxOutputTokens {
			// Match buildBaseOptions default maxTokens when caller sets MaxTokens explicitly;
			// only send max_output_tokens when opts.MaxTokens > 0 (matching streamSimple/buildParams).
		}
		if opts.MaxTokens > 0 && compat.supportsMaxOutputTokens {
			if maxTok < openAIResponsesMinOutputTokens {
				maxTok = openAIResponsesMinOutputTokens
			}
			payload["max_output_tokens"] = maxTok
		}
		if opts.Temperature != nil {
			payload["temperature"] = *opts.Temperature
		}
	}
	if strings.TrimSpace(opts.ServiceTier) != "" {
		payload["service_tier"] = strings.TrimSpace(opts.ServiceTier)
	}
	if len(requestTools) > 0 {
		payload["tools"] = convertResponsesTools(requestTools, compat.supportsStrictMode, false, false)
	}
	if strings.TrimSpace(opts.ToolChoice) != "" {
		payload["tool_choice"] = opts.ToolChoice
	}

	if model.Reasoning && compat.supportsReasoningEffort {
		clamped := ai.ThinkingOff
		if opts.Reasoning != "" {
			clamped = ai.ClampThinkingLevel(model, opts.Reasoning)
		}
		if clamped != "" && clamped != ai.ThinkingOff {
			effort := mappedThinkingEffort(model, clamped)
			if effort == "" {
				effort = string(clamped)
			}
			payload["reasoning"] = map[string]any{
				"effort":  effort,
				"summary": "auto",
			}
			payload["include"] = []string{"reasoning.encrypted_content"}
		} else if !strings.EqualFold(model.Provider, "github-copilot") && !isThinkingOffExplicitlyNull(model) {
			offEffort := "none"
			if model.ThinkingLevelMap != nil {
				if rawOff, ok := model.ThinkingLevelMap["off"]; ok {
					if s, okStr := rawOff.(string); okStr && s != "" {
						offEffort = s
					}
				}
			}
			payload["reasoning"] = map[string]any{
				"effort": offEffort,
			}
		}
		if strings.EqualFold(model.Provider, "xai") {
			payload["include"] = []string{"reasoning.encrypted_content"}
		}
	}

	for k, v := range opts.SamplingParams {
		payload[k] = v
	}
	return payload
}

func isThinkingOffExplicitlyNull(m ai.Model) bool {
	if m.ThinkingLevelMap == nil {
		return false
	}
	v, exists := m.ThinkingLevelMap["off"]
	return exists && v == nil
}

// resolveResponsesRequestTools returns the tools sent in top-level `tools`:
// when mid-conversation additional_tools / tool_search anchoring is enabled and the leading
// message is a system message, only the leading system message's toolsAdded go in top-level `tools`
// (subsequent toolsAdded are emitted inline in `input`); otherwise all active tools are returned.
func resolveResponsesRequestTools(messages []ai.Message, anchorMidConvoAdditions bool) []ai.ToolDeclaration {
	if anchorMidConvoAdditions && len(messages) > 0 && messages[0].Role == ai.RoleSystem {
		return append([]ai.ToolDeclaration(nil), messages[0].ToolsAdded...)
	}
	return ai.GetCurrentTools(messages)
}

func shortResponsesHash(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:8])
}

func normalizeResponsesIDPart(part string) string {
	var b strings.Builder
	b.Grow(len(part))
	for i := 0; i < len(part); i++ {
		c := part[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	res := b.String()
	if len(res) > 64 {
		res = res[:64]
	}
	return strings.TrimRight(res, "_")
}

type textSignatureV1 struct {
	V     int    `json:"v"`
	ID    string `json:"id"`
	Phase string `json:"phase,omitempty"`
}

func encodeResponsesTextSignature(id, phase string) string {
	if strings.TrimSpace(id) == "" {
		return ""
	}
	sig := textSignatureV1{V: 1, ID: id}
	if phase == "commentary" || phase == "final_answer" {
		sig.Phase = phase
	}
	b, err := json.Marshal(sig)
	if err != nil {
		return id
	}
	return string(b)
}

func decodeResponsesTextSignature(raw string) (id, phase string) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", ""
	}
	if strings.HasPrefix(s, "{") {
		var parsed textSignatureV1
		if err := json.Unmarshal([]byte(s), &parsed); err == nil && parsed.V == 1 && parsed.ID != "" {
			if parsed.Phase == "commentary" || parsed.Phase == "final_answer" {
				return parsed.ID, parsed.Phase
			}
			return parsed.ID, ""
		}
	}
	return s, ""
}

func convertResponsesToolResultOutput(model ai.Model, blocks []ai.ContentBlock) any {
	var textParts []string
	var images []ai.ContentBlock
	for _, b := range blocks {
		switch b.Type {
		case ai.ContentText:
			textParts = append(textParts, b.Text)
		case ai.ContentImage:
			images = append(images, b)
		}
	}
	textResult := strings.Join(textParts, "\n")
	hasText := len(textResult) > 0
	if len(images) == 0 || !model.SupportsImages() {
		if hasText {
			return textResult
		}
		if len(images) > 0 {
			return "(see attached image)"
		}
		return "(no tool output)"
	}
	out := make([]map[string]any, 0, len(images)+1)
	if hasText {
		out = append(out, map[string]any{
			"type": "input_text",
			"text": textResult,
		})
	}
	for _, img := range images {
		out = append(out, map[string]any{
			"type":      "input_image",
			"detail":    "auto",
			"image_url": fmt.Sprintf("data:%s;base64,%s", img.MimeType, img.Data),
		})
	}
	return out
}

func convertResponsesMessages(
	model ai.Model,
	transcript ai.TranscriptContext,
	convOpts responsesMessageConvertOptions,
) []any {
	normalized := ai.ResolveTranscript(transcript, convOpts.supportsMidConvoSystemMessages)
	normToolID := func(id string) string {
		if !openAIToolCallProviders[model.Provider] || !strings.Contains(id, "|") {
			return normalizeResponsesIDPart(id)
		}
		parts := strings.SplitN(id, "|", 2)
		callID := normalizeResponsesIDPart(parts[0])
		itemID := "fc_" + shortResponsesHash(parts[1])
		if len(itemID) > 64 {
			itemID = itemID[:64]
		}
		return callID + "|" + itemID
	}

	transformed := ai.TransformMessages(normalized.Messages, model, normToolID)
	anchorsAdditions := (convOpts.supportsAdditionalTools || convOpts.supportsToolSearch) &&
		len(normalized.Messages) > 0 && normalized.Messages[0].Role == ai.RoleSystem

	supportsDevRole := true
	if model.Compat != nil && model.Compat.SupportsDeveloperRole != nil {
		supportsDevRole = *model.Compat.SupportsDeveloperRole
	}
	instructionRole := "system"
	if model.Reasoning && supportsDevRole {
		instructionRole = "developer"
	}

	items := make([]any, 0, len(transformed))
	msgIndex := 0
	for sourceIndex, msg := range transformed {
		isLeadingSys := sourceIndex == 0 && msg.Role == ai.RoleSystem
		switch msg.Role {
		case ai.RoleSystem:
			if !isLeadingSys && anchorsAdditions && len(msg.ToolsAdded) > 0 {
				if convOpts.supportsAdditionalTools {
					items = append(items, map[string]any{
						"type":  "additional_tools",
						"role":  "developer",
						"tools": convertResponsesTools(msg.ToolsAdded, convOpts.supportsStrictMode, convOpts.defaultStrict, false),
					})
				} else if convOpts.supportsToolSearch {
					names := make([]string, 0, len(msg.ToolsAdded))
					for _, t := range msg.ToolsAdded {
						names = append(names, t.Name)
					}
					callID := fmt.Sprintf("pi_tool_load_%s", shortResponsesHash(fmt.Sprintf("system:%d:%s", msgIndex, strings.Join(names, ","))))
					items = append(items,
						map[string]any{
							"type":      "tool_search_call",
							"call_id":   callID,
							"execution": "client",
							"status":    "completed",
							"arguments": map[string]any{"query": strings.Join(names, " "), "limit": len(names)},
						},
						map[string]any{
							"type":      "tool_search_output",
							"call_id":   callID,
							"execution": "client",
							"status":    "completed",
							"tools":     convertResponsesTools(msg.ToolsAdded, convOpts.supportsStrictMode, convOpts.defaultStrict, true),
						},
					)
				}
			}
			if !isLeadingSys || convOpts.includeSystemPrompt {
				var text string
				if isLeadingSys {
					text = ai.GetSystemMessageText(msg)
				} else {
					text = ai.RenderSystemMessageUpdate(msg)
				}
				if text != "" {
					items = append(items, map[string]any{
						"role":    instructionRole,
						"content": text,
					})
				}
			}

		case ai.RoleUser:
			if !msg.ContentIsBlocks {
				items = append(items, map[string]any{
					"role": "user",
					"content": []map[string]any{
						{"type": "input_text", "text": msg.RawText},
					},
				})
			} else {
				content := make([]map[string]any, 0, len(msg.Content))
				for _, b := range msg.Content {
					switch b.Type {
					case ai.ContentText:
						content = append(content, map[string]any{
							"type": "input_text",
							"text": b.Text,
						})
					case ai.ContentImage:
						content = append(content, map[string]any{
							"type":      "input_image",
							"detail":    "auto",
							"image_url": fmt.Sprintf("data:%s;base64,%s", b.MimeType, b.Data),
						})
					}
				}
				if len(content) > 0 {
					items = append(items, map[string]any{
						"role":    "user",
						"content": content,
					})
				}
			}

		case ai.RoleAssistant:
			isSameProviderAndAPI := msg.Provider == model.Provider && msg.API == model.API
			isSameModel := isSameProviderAndAPI && msg.Model == model.ID
			isDifferentModel := isSameProviderAndAPI && msg.Model != model.ID
			textBlockIdx := 0
			for _, b := range msg.Content {
				switch b.Type {
				case ai.ContentThinking:
					if strings.TrimSpace(b.ThinkingSignature) != "" {
						var reasoningItem any
						if err := json.Unmarshal([]byte(b.ThinkingSignature), &reasoningItem); err == nil && reasoningItem != nil {
							items = append(items, reasoningItem)
						}
					}
				case ai.ContentText:
					sigID, sigPhase := decodeResponsesTextSignature(b.TextSignature)
					fallbackID := fmt.Sprintf("msg_pi_%d", msgIndex)
					if textBlockIdx > 0 {
						fallbackID = fmt.Sprintf("msg_pi_%d_%d", msgIndex, textBlockIdx)
					}
					textBlockIdx++
					msgID := sigID
					if msgID == "" {
						msgID = fallbackID
					} else if len(msgID) > 64 {
						msgID = "msg_" + shortResponsesHash(msgID)
					}
					item := map[string]any{
						"type": "message",
						"role": "assistant",
						"content": []map[string]any{
							{
								"type":        "output_text",
								"text":        b.Text,
								"annotations": []any{},
							},
						},
						"status": "completed",
						"id":     msgID,
					}
					if sigPhase != "" {
						item["phase"] = sigPhase
					}
					items = append(items, item)

				case ai.ContentToolCall:
					callID := b.ID
					itemID := ""
					if idx := strings.IndexByte(b.ID, '|'); idx >= 0 {
						callID = b.ID[:idx]
						itemID = b.ID[idx+1:]
					}
					argsMap := b.Arguments
					if argsMap == nil {
						argsMap = map[string]any{}
					}
					argsBytes, _ := marshalNoEscape(argsMap)
					fcItem := map[string]any{
						"type":      "function_call",
						"call_id":   callID,
						"name":      b.Name,
						"arguments": string(argsBytes),
					}
					if !isDifferentModel && strings.HasPrefix(itemID, "fc_") {
						fcItem["id"] = itemID
					}
					if isSameModel && b.Namespace != "" {
						fcItem["namespace"] = b.Namespace
					}
					items = append(items, fcItem)
				}
			}

		case ai.RoleToolResult:
			callID := msg.ToolCallID
			if idx := strings.IndexByte(callID, '|'); idx >= 0 {
				callID = callID[:idx]
			}
			items = append(items, map[string]any{
				"type":    "function_call_output",
				"call_id": callID,
				"output":  convertResponsesToolResultOutput(model, msg.Content),
			})
		}
		if !isLeadingSys {
			msgIndex++
		}
	}
	return items
}

func convertResponsesTools(
	tools []ai.ToolDeclaration,
	supportsStrictMode bool,
	defaultStrict any,
	toolSearchResult bool,
) []map[string]any {
	out := make([]map[string]any, 0, len(tools))
	for _, t := range tools {
		params := t.Parameters
		if params == nil {
			params = map[string]any{"type": "object", "properties": map[string]any{}}
		} else if _, hasType := params["type"]; !hasType {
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
		strictVal := defaultStrict
		if t.ConstrainedSampling != nil {
			if st, ok := t.ConstrainedSampling["strict"].(bool); ok && supportsStrictMode {
				strictVal = st
			}
		}
		fn := map[string]any{
			"type":        "function",
			"name":        t.Name,
			"description": t.Description,
			"parameters":  params,
		}
		if toolSearchResult {
			fn["defer_loading"] = true
		}
		if supportsStrictMode {
			fn["strict"] = strictVal
		}
		out = append(out, fn)
	}
	return out
}

type responsesSlot struct {
	kind         ai.ContentType
	contentIndex int
	outputIndex  int
	itemID       string
	callID       string
	partialJSON  string
	isCustomTool bool
	finished     bool
}

type responsesSSEEvent struct {
	Type        string          `json:"type"`
	OutputIndex *int            `json:"output_index"` // GitHub Copilot may omit it
	ItemID      string          `json:"item_id"`
	Delta       string          `json:"delta"`
	Arguments   string          `json:"arguments"`
	Input       string          `json:"input"`
	Code        any             `json:"code"`
	Message     string          `json:"message"`
	Error       any             `json:"error"`
	Item        json.RawMessage `json:"item"`
	Response    json.RawMessage `json:"response"`
}

type responsesItemWire struct {
	ID               string `json:"id"`
	Type             string `json:"type"`
	CallID           string `json:"call_id"`
	Name             string `json:"name"`
	Namespace        string `json:"namespace"`
	Arguments        string `json:"arguments"`
	Input            string `json:"input"`
	Phase            string `json:"phase"`
	EncryptedContent string `json:"encrypted_content"`
	Summary          []struct {
		Text string `json:"text"`
	} `json:"summary"`
	Content []struct {
		Type    string `json:"type"`
		Text    string `json:"text"`
		Refusal string `json:"refusal"`
	} `json:"content"`
}

type responsesTerminalWire struct {
	ID                string            `json:"id"`
	Model             string            `json:"model"`
	Status            string            `json:"status"`
	ServiceTier       string            `json:"service_tier"`
	Output            []json.RawMessage `json:"output"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error any `json:"error"`
	Usage *struct {
		InputTokens        int `json:"input_tokens"`
		OutputTokens       int `json:"output_tokens"`
		TotalTokens        int `json:"total_tokens"`
		InputTokensDetails *struct {
			CachedTokens     int `json:"cached_tokens"`
			CacheWriteTokens int `json:"cache_write_tokens"`
		} `json:"input_tokens_details"`
		OutputTokensDetails *struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"output_tokens_details"`
	} `json:"usage"`
}

func applyResponsesServiceTierPricing(u *ai.Usage, serviceTier string, model ai.Model, isCodex bool) {
	mult := 1.0
	switch serviceTier {
	case "flex":
		mult = 0.5
	case "priority":
		if model.ID == "gpt-5.5" {
			mult = 2.5
		} else {
			mult = 2.0
		}
	case "fast":
		if !isCodex {
			if model.ID == "gpt-5.5" {
				mult = 2.5
			} else {
				mult = 2.0
			}
		}
	}
	if mult == 1.0 {
		return
	}
	u.Cost.Input *= mult
	u.Cost.Output *= mult
	u.Cost.CacheRead *= mult
	u.Cost.CacheWrite *= mult
	u.Cost.Total = u.Cost.Input + u.Cost.Output + u.Cost.CacheRead + u.Cost.CacheWrite
}

func mapResponsesStopReason(status, incompleteReason string) (ai.StopReason, string, error) {
	if status == "" {
		return ai.StopComplete, "", nil
	}
	switch status {
	case "completed", "in_progress", "queued":
		return ai.StopComplete, "", nil
	case "incomplete":
		if incompleteReason == "max_output_tokens" {
			return ai.StopLength, "", nil
		}
		if incompleteReason != "" {
			return ai.StopError, "Response incomplete: " + incompleteReason, nil
		}
		return ai.StopError, "Response incomplete without a provider reason", nil
	case "failed", "cancelled":
		return ai.StopError, "", nil
	default:
		return ai.StopError, "", fmt.Errorf("unhandled Responses status: %s", status)
	}
}

// responsesError renders an error reported inside a stream. Numeric codes are HTTP statuses and
// are formatted like failed requests so they are classified the same way.
func responsesError(prefix, provider, code, message string) error {
	message = firstNonEmpty(message, "no message")
	if n, err := strconv.Atoi(code); err == nil && n >= 400 && n <= 599 {
		return fmt.Errorf("%s API error (%d): %s", provider, n, message)
	}
	return fmt.Errorf("%s%s: %s", prefix, firstNonEmpty(code, "unknown"), message)
}

func processResponsesSSE(
	ctx context.Context,
	r io.Reader,
	model ai.Model,
	requestedServiceTier string,
	isCodex bool,
	output *ai.Message,
	stream *ai.EventStream,
) error {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)

	slots := make(map[int]*responsesSlot)
	reasoningIndexByID := make(map[string]int)
	var unfinishedToolSlots []*responsesSlot
	sawTerminal := false

	// Without an output_index, items get made-up negative indexes and later events are matched
	// by ID, else to the most recently opened item of the right kind.
	nextSynthetic := -1
	newIndex := func(ev responsesSSEEvent) int {
		if ev.OutputIndex != nil {
			return *ev.OutputIndex
		}
		nextSynthetic--
		return nextSynthetic
	}
	findSlot := func(ev responsesSSEEvent, item responsesItemWire, kind ai.ContentType, custom bool) *responsesSlot {
		if ev.OutputIndex != nil {
			return slots[*ev.OutputIndex]
		}
		var latest *responsesSlot
		for _, s := range slots {
			if s.kind != kind || s.isCustomTool != custom {
				continue
			}
			if (item.CallID != "" && s.callID == item.CallID) ||
				(s.itemID != "" && (s.itemID == ev.ItemID || s.itemID == item.ID)) {
				return s
			}
			if latest == nil || s.contentIndex > latest.contentIndex {
				latest = s
			}
		}
		if item.CallID != "" && latest != nil && latest.callID != "" {
			return nil // a different call, never announced
		}
		return latest
	}
	forItem := func(ev responsesSSEEvent, item responsesItemWire) *responsesSlot {
		switch item.Type {
		case "reasoning":
			return findSlot(ev, item, ai.ContentThinking, false)
		case "message":
			return findSlot(ev, item, ai.ContentText, false)
		case "function_call", "custom_tool_call":
			return findSlot(ev, item, ai.ContentToolCall, item.Type == "custom_tool_call")
		}
		return nil
	}

	openSlot := func(outputIdx int, item responsesItemWire, rawItem json.RawMessage) *responsesSlot {
		switch item.Type {
		case "reasoning":
			output.Content = append(output.Content, ai.ContentBlock{
				Type:     ai.ContentThinking,
				Thinking: "",
			})
			slot := &responsesSlot{
				kind:         ai.ContentThinking,
				contentIndex: len(output.Content) - 1,
			}
			slots[outputIdx] = slot
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingStart,
				ContentIndex: slot.contentIndex,
				Partial:      &snap,
			})
			return slot

		case "message":
			if item.Phase == "final_answer" {
				output.StopReason = ai.StopComplete
			}
			output.Content = append(output.Content, ai.ContentBlock{
				Type: ai.ContentText,
				Text: "",
			})
			slot := &responsesSlot{
				kind:         ai.ContentText,
				contentIndex: len(output.Content) - 1,
			}
			slots[outputIdx] = slot
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventTextStart,
				ContentIndex: slot.contentIndex,
				Partial:      &snap,
			})
			return slot

		case "function_call":
			tcID := item.CallID
			if item.ID != "" {
				if tcID != "" {
					tcID = tcID + "|" + item.ID
				} else {
					tcID = item.ID
				}
			}
			output.Content = append(output.Content, ai.ContentBlock{
				Type:      ai.ContentToolCall,
				ID:        tcID,
				Name:      item.Name,
				Namespace: item.Namespace,
				Arguments: map[string]any{},
			})
			slot := &responsesSlot{
				kind:         ai.ContentToolCall,
				contentIndex: len(output.Content) - 1,
				partialJSON:  item.Arguments,
			}
			slots[outputIdx] = slot
			unfinishedToolSlots = append(unfinishedToolSlots, slot)
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventToolCallStart,
				ContentIndex: slot.contentIndex,
				Partial:      &snap,
			})
			return slot

		case "custom_tool_call":
			tcID := item.CallID
			if item.ID != "" {
				if tcID != "" {
					tcID = tcID + "|" + item.ID
				} else {
					tcID = item.ID
				}
			}
			output.Content = append(output.Content, ai.ContentBlock{
				Type:      ai.ContentToolCall,
				ID:        tcID,
				Name:      item.Name,
				Namespace: item.Namespace,
				Arguments: map[string]any{"input": item.Input},
			})
			slot := &responsesSlot{
				kind:         ai.ContentToolCall,
				contentIndex: len(output.Content) - 1,
				partialJSON:  item.Input,
				isCustomTool: true,
			}
			slots[outputIdx] = slot
			unfinishedToolSlots = append(unfinishedToolSlots, slot)
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventToolCallStart,
				ContentIndex: slot.contentIndex,
				Partial:      &snap,
			})
			return slot
		}
		_ = rawItem
		return nil
	}

	createSlot := func(ev responsesSSEEvent, item responsesItemWire) *responsesSlot {
		idx := newIndex(ev)
		slot := openSlot(idx, item, ev.Item)
		if slot != nil {
			slot.outputIndex, slot.itemID, slot.callID = idx, item.ID, item.CallID
		}
		return slot
	}

	backfillReasoningSignatures := func(rawOutputs []json.RawMessage) {
		for _, rawOut := range rawOutputs {
			var item responsesItemWire
			if json.Unmarshal(rawOut, &item) != nil || item.Type != "reasoning" || item.EncryptedContent == "" || item.ID == "" {
				continue
			}
			cIdx, ok := reasoningIndexByID[item.ID]
			if !ok || cIdx < 0 || cIdx >= len(output.Content) {
				continue
			}
			sig := output.Content[cIdx].ThinkingSignature
			if sig == "" {
				continue
			}
			var stored map[string]any
			if json.Unmarshal([]byte(sig), &stored) != nil {
				continue
			}
			if enc, _ := stored["encrypted_content"].(string); enc != "" {
				continue
			}
			stored["encrypted_content"] = item.EncryptedContent
			if updated, err := marshalNoEscape(stored); err == nil {
				output.Content[cIdx].ThinkingSignature = string(updated)
			}
		}
	}

	var dataLines []string
	processFrame := func(rawPayload string) error {
		trimmed := strings.TrimSpace(rawPayload)
		if trimmed == "" || trimmed == "[DONE]" {
			return nil
		}
		var ev responsesSSEEvent
		if err := json.Unmarshal([]byte(trimmed), &ev); err != nil {
			return nil
		}

		switch ev.Type {
		case "response.created":
			var resp responsesTerminalWire
			if json.Unmarshal(ev.Response, &resp) == nil {
				if resp.ID != "" {
					output.ResponseID = resp.ID
				}
				if resp.Model != "" {
					output.ResponseModel = resp.Model
				}
			}

		case "response.output_item.added":
			var item responsesItemWire
			if json.Unmarshal(ev.Item, &item) == nil {
				createSlot(ev, item)
			}

		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			slot := findSlot(ev, responsesItemWire{}, ai.ContentThinking, false)
			if slot == nil || slot.kind != ai.ContentThinking {
				return nil
			}
			output.Content[slot.contentIndex].Thinking += ev.Delta
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingDelta,
				ContentIndex: slot.contentIndex,
				Delta:        ev.Delta,
				Partial:      &snap,
			})

		case "response.reasoning_summary_part.done":
			slot := findSlot(ev, responsesItemWire{}, ai.ContentThinking, false)
			if slot == nil || slot.kind != ai.ContentThinking {
				return nil
			}
			output.Content[slot.contentIndex].Thinking += "\n\n"
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingDelta,
				ContentIndex: slot.contentIndex,
				Delta:        "\n\n",
				Partial:      &snap,
			})

		case "response.output_text.delta", "response.refusal.delta":
			slot := findSlot(ev, responsesItemWire{}, ai.ContentText, false)
			if slot == nil || slot.kind != ai.ContentText {
				return nil
			}
			output.Content[slot.contentIndex].Text += ev.Delta
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventTextDelta,
				ContentIndex: slot.contentIndex,
				Delta:        ev.Delta,
				Partial:      &snap,
			})

		case "response.function_call_arguments.delta":
			slot := findSlot(ev, responsesItemWire{}, ai.ContentToolCall, false)
			if slot == nil || slot.kind != ai.ContentToolCall || slot.isCustomTool {
				return nil
			}
			slot.partialJSON += ev.Delta
			output.Content[slot.contentIndex].Arguments = ai.ParseStreamingJSON(slot.partialJSON)
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventToolCallDelta,
				ContentIndex: slot.contentIndex,
				Delta:        ev.Delta,
				Partial:      &snap,
			})

		case "response.function_call_arguments.done":
			slot := findSlot(ev, responsesItemWire{}, ai.ContentToolCall, false)
			if slot == nil || slot.kind != ai.ContentToolCall || slot.isCustomTool {
				return nil
			}
			prev := slot.partialJSON
			slot.partialJSON = ev.Arguments
			output.Content[slot.contentIndex].Arguments = ai.ParseStreamingJSON(slot.partialJSON)
			if strings.HasPrefix(ev.Arguments, prev) && len(ev.Arguments) > len(prev) {
				delta := ev.Arguments[len(prev):]
				snap := output.Clone()
				stream.Push(ai.AssistantMessageEvent{
					Type:         ai.AssistantEventToolCallDelta,
					ContentIndex: slot.contentIndex,
					Delta:        delta,
					Partial:      &snap,
				})
			}

		case "response.custom_tool_call_input.delta":
			slot := findSlot(ev, responsesItemWire{}, ai.ContentToolCall, true)
			if slot == nil || slot.kind != ai.ContentToolCall || !slot.isCustomTool {
				return nil
			}
			slot.partialJSON += ev.Delta
			output.Content[slot.contentIndex].Arguments = map[string]any{"input": slot.partialJSON}
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventToolCallDelta,
				ContentIndex: slot.contentIndex,
				Delta:        ev.Delta,
				Partial:      &snap,
			})

		case "response.custom_tool_call_input.done":
			slot := findSlot(ev, responsesItemWire{}, ai.ContentToolCall, true)
			if slot == nil || slot.kind != ai.ContentToolCall || !slot.isCustomTool {
				return nil
			}
			slot.partialJSON = ev.Input
			output.Content[slot.contentIndex].Arguments = map[string]any{"input": ev.Input}

		case "response.output_item.done":
			var item responsesItemWire
			if json.Unmarshal(ev.Item, &item) != nil {
				return nil
			}
			if item.Type == "message" && item.Phase == "final_answer" {
				output.StopReason = ai.StopComplete
			}
			slot := forItem(ev, item)
			if slot == nil {
				slot = createSlot(ev, item)
			}
			if slot == nil {
				return nil
			}
			switch item.Type {
			case "reasoning":
				if slot.kind == ai.ContentThinking {
					var summaries []string
					for _, s := range item.Summary {
						if s.Text != "" {
							summaries = append(summaries, s.Text)
						}
					}
					var contents []string
					for _, c := range item.Content {
						if c.Text != "" {
							contents = append(contents, c.Text)
						}
					}
					switch {
					case len(summaries) > 0:
						output.Content[slot.contentIndex].Thinking = strings.Join(summaries, "\n\n")
					case len(contents) > 0:
						output.Content[slot.contentIndex].Thinking = strings.Join(contents, "\n\n")
					}
					output.Content[slot.contentIndex].ThinkingSignature = strings.TrimSpace(string(ev.Item))
					if item.ID != "" {
						reasoningIndexByID[item.ID] = slot.contentIndex
					}
					slot.finished = true
					snap := output.Clone()
					stream.Push(ai.AssistantMessageEvent{
						Type:         ai.AssistantEventThinkingEnd,
						ContentIndex: slot.contentIndex,
						Content:      output.Content[slot.contentIndex].Thinking,
						Partial:      &snap,
					})
					delete(slots, slot.outputIndex)
				}

			case "message":
				if slot.kind == ai.ContentText {
					if len(item.Content) > 0 {
						var sb strings.Builder
						for _, c := range item.Content {
							if c.Type == "output_text" {
								sb.WriteString(c.Text)
							} else {
								sb.WriteString(c.Refusal)
							}
						}
						output.Content[slot.contentIndex].Text = sb.String()
					}
					output.Content[slot.contentIndex].TextSignature = encodeResponsesTextSignature(item.ID, item.Phase)
					slot.finished = true
					snap := output.Clone()
					stream.Push(ai.AssistantMessageEvent{
						Type:         ai.AssistantEventTextEnd,
						ContentIndex: slot.contentIndex,
						Content:      output.Content[slot.contentIndex].Text,
						Partial:      &snap,
					})
					delete(slots, slot.outputIndex)
				}

			case "function_call":
				if slot.kind == ai.ContentToolCall && !slot.isCustomTool {
					rawArgs := item.Arguments
					if rawArgs == "" {
						rawArgs = slot.partialJSON
					}
					if strings.TrimSpace(rawArgs) == "" {
						rawArgs = "{}"
					}
					parsedArgs, argsErr := ai.ParseToolCallArguments(rawArgs)
					output.Content[slot.contentIndex].Arguments = parsedArgs
					// Arguments recovered from malformed JSON are for display only: the error
					// stays set so the call is reported back instead of being run.
					output.Content[slot.contentIndex].ArgumentsError = argsErr
					if argsErr != "" {
						if partial := ai.ParseStreamingJSON(rawArgs); len(partial) > 0 {
							output.Content[slot.contentIndex].Arguments = partial
						}
					}
					if item.Namespace != "" {
						output.Content[slot.contentIndex].Namespace = item.Namespace
					}
					slot.finished = true
					tcCopy := output.Content[slot.contentIndex]
					snap := output.Clone()
					stream.Push(ai.AssistantMessageEvent{
						Type:         ai.AssistantEventToolCallEnd,
						ContentIndex: slot.contentIndex,
						ToolCall:     &tcCopy,
						Partial:      &snap,
					})
					delete(slots, slot.outputIndex)
				}

			case "custom_tool_call":
				if slot.kind == ai.ContentToolCall && slot.isCustomTool {
					inVal := item.Input
					if inVal == "" {
						inVal = slot.partialJSON
					}
					output.Content[slot.contentIndex].Arguments = map[string]any{"input": inVal}
					if item.Namespace != "" {
						output.Content[slot.contentIndex].Namespace = item.Namespace
					}
					slot.finished = true
					tcCopy := output.Content[slot.contentIndex]
					snap := output.Clone()
					stream.Push(ai.AssistantMessageEvent{
						Type:         ai.AssistantEventToolCallEnd,
						ContentIndex: slot.contentIndex,
						ToolCall:     &tcCopy,
						Partial:      &snap,
					})
					delete(slots, slot.outputIndex)
				}
			}

		case "response.completed", "response.incomplete":
			sawTerminal = true
			var resp responsesTerminalWire
			if err := json.Unmarshal(ev.Response, &resp); err != nil {
				return fmt.Errorf("parsing %s response payload: %w", ev.Type, err)
			}
			backfillReasoningSignatures(resp.Output)
			if resp.ID != "" {
				output.ResponseID = resp.ID
			}
			if resp.Model != "" {
				output.ResponseModel = resp.Model
			}
			if resp.Usage != nil {
				cached := 0
				cacheWrite := 0
				if resp.Usage.InputTokensDetails != nil {
					cached = resp.Usage.InputTokensDetails.CachedTokens
					cacheWrite = resp.Usage.InputTokensDetails.CacheWriteTokens
				}
				reasoningToks := 0
				if resp.Usage.OutputTokensDetails != nil {
					reasoningToks = resp.Usage.OutputTokensDetails.ReasoningTokens
				}
				netInput := resp.Usage.InputTokens - cached - cacheWrite
				if netInput < 0 {
					netInput = 0
				}
				u := ai.Usage{
					Input:       netInput,
					Output:      resp.Usage.OutputTokens,
					CacheRead:   cached,
					CacheWrite:  cacheWrite,
					Reasoning:   reasoningToks,
					TotalTokens: resp.Usage.TotalTokens,
				}
				ai.CalculateCost(model, &u)
				effTier := resp.ServiceTier
				if isCodex && effTier == "default" && (requestedServiceTier == "flex" || requestedServiceTier == "priority") {
					effTier = requestedServiceTier
				}
				if effTier == "" {
					effTier = requestedServiceTier
				}
				applyResponsesServiceTierPricing(&u, effTier, model, isCodex)
				output.Usage = &u
			}

			incReason := ""
			if resp.IncompleteDetails != nil {
				incReason = resp.IncompleteDetails.Reason
			}
			if incReason != "" {
				output.RawStopReason = resp.Status + "." + incReason
			} else {
				output.RawStopReason = resp.Status
			}
			stopReason, errMsg, mapErr := mapResponsesStopReason(resp.Status, incReason)
			if mapErr != nil {
				return mapErr
			}
			output.StopReason = stopReason
			output.ErrorMessage = errMsg
			hasToolCall := false
			for _, b := range output.Content {
				if b.Type == ai.ContentToolCall {
					hasToolCall = true
					break
				}
			}
			if hasToolCall && output.StopReason == ai.StopComplete {
				output.StopReason = ai.StopToolUse
			}

		case "error":
			code, message := ai.ErrorCodeString(ev.Code), ev.Message
			if nested, nestedCode := ai.ParseErrorObject(ev.Error); nested != "" || nestedCode != "" {
				message, code = firstNonEmpty(message, nested), firstNonEmpty(code, nestedCode)
			}
			if code == "" && message == "" {
				return errors.New("OpenAI Responses SSE error event")
			}
			return responsesError("Error Code ", model.Provider, code, message)

		case "response.failed":
			sawTerminal = true
			var resp responsesTerminalWire
			_ = json.Unmarshal(ev.Response, &resp)
			output.RawStopReason = resp.Status
			if resp.Error != nil {
				message, code := ai.ParseErrorObject(resp.Error)
				return responsesError("", model.Provider, code, message)
			}
			if resp.IncompleteDetails != nil && resp.IncompleteDetails.Reason != "" {
				return fmt.Errorf("incomplete: %s", resp.IncompleteDetails.Reason)
			}
			return errors.New("Unknown error (no error details in response)")
		}
		return nil
	}

	for scanner.Scan() {
		if ctx.Err() != nil {
			return errors.New("Request was aborted")
		}
		line := strings.TrimRight(scanner.Text(), "\r")
		if line == "" {
			if len(dataLines) > 0 {
				payload := strings.Join(dataLines, "\n")
				dataLines = dataLines[:0]
				if err := processFrame(payload); err != nil {
					return err
				}
			}
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue
		}
		if after, ok := strings.CutPrefix(line, "data:"); ok {
			dataLines = append(dataLines, strings.TrimPrefix(after, " "))
		}
	}
	if len(dataLines) > 0 {
		if err := processFrame(strings.Join(dataLines, "\n")); err != nil {
			return err
		}
	}
	if err := scanner.Err(); err != nil {
		if ctx.Err() != nil {
			return errors.New("Request was aborted")
		}
		return err
	}
	if !sawTerminal {
		return errors.New("OpenAI Responses stream ended before a terminal response event")
	}
	if output.StopReason == ai.StopToolUse {
		for _, slot := range unfinishedToolSlots {
			if !slot.finished {
				b := output.Content[slot.contentIndex]
				return fmt.Errorf("OpenAI Responses stream completed with an unfinished tool call: %s (%s)", b.Name, b.ID)
			}
		}
	}
	return nil
}

// Package ai defines the provider-neutral LLM message, transcript, streaming
// event, model catalog, and pluggable provider/API interfaces (matching
// @earendil-works/pi-ai v1.9.0).
package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"
)

// Role identifies the sender or kind of a transcript/agent message.
type Role string

const (
	RoleSystem            Role = "system"
	RoleUser              Role = "user"
	RoleAssistant         Role = "assistant"
	RoleToolResult        Role = "toolResult"
	RoleCustom            Role = "custom"
	RoleBashExecution     Role = "bashExecution"
	RoleBranchSummary     Role = "branchSummary"
	RoleCompactionSummary Role = "compactionSummary"
)

// ThinkingLevel controls model reasoning intensity.
type ThinkingLevel string

const (
	ThinkingOff     ThinkingLevel = "off"
	ThinkingMinimal ThinkingLevel = "minimal"
	ThinkingLow     ThinkingLevel = "low"
	ThinkingMedium  ThinkingLevel = "medium"
	ThinkingHigh    ThinkingLevel = "high"
	ThinkingXHigh   ThinkingLevel = "xhigh"
	ThinkingMax     ThinkingLevel = "max"
)

// AllThinkingLevels lists all canonical thinking levels in ascending order.
var AllThinkingLevels = []ThinkingLevel{
	ThinkingOff,
	ThinkingMinimal,
	ThinkingLow,
	ThinkingMedium,
	ThinkingHigh,
	ThinkingXHigh,
	ThinkingMax,
}

// IsValidThinkingLevel reports whether s is a valid ThinkingLevel.
func IsValidThinkingLevel(s string) bool {
	return slices.Contains(AllThinkingLevels, ThinkingLevel(s))
}

// StopReason describes why an assistant turn terminated.
type StopReason string

const (
	StopPending  StopReason = "pending"
	StopComplete StopReason = "stop"
	StopLength   StopReason = "length"
	StopToolUse  StopReason = "toolUse"
	StopError    StopReason = "error"
	StopAborted  StopReason = "aborted"
	StopDeferred StopReason = "deferred"
)

// ContentType identifies a ContentBlock variant.
type ContentType string

const (
	ContentText     ContentType = "text"
	ContentThinking ContentType = "thinking"
	ContentImage    ContentType = "image"
	ContentToolCall ContentType = "toolCall"
)

// ContentBlock represents a polymorphic content item inside a Message.
// Wire JSON matches Pi's discriminated union on "type".
type ContentBlock struct {
	Type ContentType `json:"type"`

	// Text block fields (type == "text")
	Text          string `json:"text,omitempty"`
	TextSignature string `json:"textSignature,omitempty"`

	// Thinking block fields (type == "thinking")
	Thinking          string `json:"thinking,omitempty"`
	ThinkingSignature string `json:"thinkingSignature,omitempty"`
	Redacted          bool   `json:"redacted,omitempty"`

	// Image block fields (type == "image")
	Data     string `json:"data,omitempty"`
	MimeType string `json:"mimeType,omitempty"`

	// ToolCall block fields (type == "toolCall")
	ID               string         `json:"id,omitempty"`
	Name             string         `json:"name,omitempty"`
	Arguments        map[string]any `json:"arguments,omitempty"`
	ThoughtSignature string         `json:"thoughtSignature,omitempty"`
	Namespace        string         `json:"namespace,omitempty"`
	ArgumentsError   string         `json:"argumentsError,omitempty"`
}

// MarshalJSON ensures required fields per block type (such as empty text/thinking
// strings or empty arguments object) are preserved just like upstream Pi.
func (b ContentBlock) MarshalJSON() ([]byte, error) {
	switch b.Type {
	case ContentText:
		out := struct {
			Type          ContentType `json:"type"`
			Text          string      `json:"text"`
			TextSignature string      `json:"textSignature,omitempty"`
		}{Type: ContentText, Text: b.Text, TextSignature: b.TextSignature}
		return json.Marshal(out)
	case ContentThinking:
		out := struct {
			Type              ContentType `json:"type"`
			Thinking          string      `json:"thinking"`
			ThinkingSignature string      `json:"thinkingSignature,omitempty"`
			Redacted          bool        `json:"redacted,omitempty"`
		}{Type: ContentThinking, Thinking: b.Thinking, ThinkingSignature: b.ThinkingSignature, Redacted: b.Redacted}
		return json.Marshal(out)
	case ContentImage:
		out := struct {
			Type     ContentType `json:"type"`
			Data     string      `json:"data"`
			MimeType string      `json:"mimeType"`
		}{Type: ContentImage, Data: b.Data, MimeType: b.MimeType}
		return json.Marshal(out)
	case ContentToolCall:
		args := b.Arguments
		if args == nil {
			args = map[string]any{}
		}
		out := struct {
			Type             ContentType    `json:"type"`
			ID               string         `json:"id"`
			Name             string         `json:"name"`
			Arguments        map[string]any `json:"arguments"`
			ThoughtSignature string         `json:"thoughtSignature,omitempty"`
			Namespace        string         `json:"namespace,omitempty"`
			ArgumentsError   string         `json:"argumentsError,omitempty"`
		}{
			Type:             ContentToolCall,
			ID:               b.ID,
			Name:             b.Name,
			Arguments:        args,
			ThoughtSignature: b.ThoughtSignature,
			Namespace:        b.Namespace,
			ArgumentsError:   b.ArgumentsError,
		}
		return json.Marshal(out)
	default:
		type alias ContentBlock
		return json.Marshal(alias(b))
	}
}

// TextBlock constructs a text ContentBlock.
func TextBlock(text string) ContentBlock {
	return ContentBlock{Type: ContentText, Text: text}
}

// ThinkingBlock constructs a thinking ContentBlock.
func ThinkingBlock(thinking, signature string) ContentBlock {
	return ContentBlock{Type: ContentThinking, Thinking: thinking, ThinkingSignature: signature}
}

// ImageBlock constructs an image ContentBlock.
func ImageBlock(data, mimeType string) ContentBlock {
	return ContentBlock{Type: ContentImage, Data: data, MimeType: mimeType}
}

// ToolCallBlock constructs a toolCall ContentBlock.
func ToolCallBlock(id, name string, args map[string]any) ContentBlock {
	if args == nil {
		args = map[string]any{}
	}
	return ContentBlock{Type: ContentToolCall, ID: id, Name: name, Arguments: args}
}

// UsageCost tracks USD cost components.
type UsageCost struct {
	Input             float64 `json:"input"`
	Output            float64 `json:"output"`
	CacheRead         float64 `json:"cacheRead"`
	CacheWrite        float64 `json:"cacheWrite"`
	Total             float64 `json:"total"`
	TotalFromProvider bool    `json:"totalFromProvider,omitempty"`
}

// Usage tracks token counts and cost for a single call or aggregated session.
type Usage struct {
	Input       int       `json:"input"`
	Output      int       `json:"output"`
	CacheRead   int       `json:"cacheRead"`
	CacheWrite  int       `json:"cacheWrite"`
	Reasoning   int       `json:"reasoning,omitempty"`
	TotalTokens int       `json:"totalTokens"`
	Cost        UsageCost `json:"cost"`
}

// Add adds u2 into u.
func (u *Usage) Add(u2 Usage) {
	u.Input += u2.Input
	u.Output += u2.Output
	u.CacheRead += u2.CacheRead
	u.CacheWrite += u2.CacheWrite
	u.Reasoning += u2.Reasoning
	u.TotalTokens += u2.TotalTokens
	u.Cost.Input += u2.Cost.Input
	u.Cost.Output += u2.Cost.Output
	u.Cost.CacheRead += u2.Cost.CacheRead
	u.Cost.CacheWrite += u2.Cost.CacheWrite
	u.Cost.Total += u2.Cost.Total
}

// ToolDeclaration is the serializable tool interface declared to the LLM.
type ToolDeclaration struct {
	Name                string         `json:"name"`
	Description         string         `json:"description"`
	Parameters          map[string]any `json:"parameters"`
	ConstrainedSampling map[string]any `json:"constrainedSampling,omitempty"`
}

// RemovedTool marks a tool name removed in a SystemMessage delta.
type RemovedTool struct {
	Name string `json:"name"`
}

// Message represents both LLM messages (system, user, assistant, toolResult)
// and Pi session/agent messages (custom, bashExecution, branchSummary, compactionSummary),
// preserving lossless JSON round-tripping with upstream Pi v3 sessions and RPC events.
type Message struct {
	Role Role `json:"role"`

	// Content holds blocks when ContentIsBlocks is true, or plain text in RawText
	// when ContentIsBlocks is false (for string-content user/system/custom messages).
	RawText         string         `json:"-"`
	Content         []ContentBlock `json:"-"`
	ContentIsBlocks bool           `json:"-"`

	// System message fields
	// Sections maps section name -> pointer to string (nil pointer represents JSON null patch deletion).
	Sections     map[string]*string `json:"sections,omitempty"`
	ToolsAdded   []ToolDeclaration  `json:"toolsAdded,omitempty"`
	ToolsRemoved []RemovedTool      `json:"toolsRemoved,omitempty"`

	// Assistant message fields
	API           string        `json:"api,omitempty"`
	Provider      string        `json:"provider,omitempty"`
	Model         string        `json:"model,omitempty"`
	ResponseID    string        `json:"responseId,omitempty"`
	ResponseModel string        `json:"responseModel,omitempty"`
	Usage         *Usage        `json:"usage,omitempty"`
	StopReason    StopReason    `json:"stopReason,omitempty"`
	RawStopReason string        `json:"rawStopReason,omitempty"`
	ErrorMessage  string        `json:"errorMessage,omitempty"`
	ThinkingLevel ThinkingLevel `json:"thinkingLevel,omitempty"`

	// ToolResult message fields
	ToolCallID string `json:"toolCallId,omitempty"`
	ToolName   string `json:"toolName,omitempty"`
	Details    any    `json:"details,omitempty"`
	IsError    bool   `json:"isError,omitempty"`
	DurationMs *int64 `json:"durationMs,omitempty"`

	// Custom message fields
	CustomType string `json:"customType,omitempty"`
	Display    *bool  `json:"display,omitempty"`

	// BashExecution message fields
	Command            string `json:"command,omitempty"`
	Output             string `json:"output,omitempty"`
	ExitCode           *int   `json:"exitCode,omitempty"`
	Cancelled          bool   `json:"cancelled,omitempty"`
	Truncated          bool   `json:"truncated,omitempty"`
	FullOutputPath     string `json:"fullOutputPath,omitempty"`
	ExcludeFromContext bool   `json:"excludeFromContext,omitempty"`

	// CompactionSummary / BranchSummary message fields
	Summary      string `json:"summary,omitempty"`
	TokensBefore int    `json:"tokensBefore,omitempty"`
	FromID       string `json:"fromId,omitempty"`

	Timestamp int64 `json:"timestamp"`
}

// NowMillis returns current Unix epoch milliseconds.
func NowMillis() int64 {
	return time.Now().UnixMilli()
}

// NewUserTextMessage creates a user message with string content.
func NewUserTextMessage(text string) Message {
	return Message{
		Role:      RoleUser,
		RawText:   text,
		Timestamp: NowMillis(),
	}
}

// NewUserBlocksMessage creates a user message with text/image blocks.
func NewUserBlocksMessage(blocks []ContentBlock) Message {
	return Message{
		Role:            RoleUser,
		Content:         slices.Clone(blocks),
		ContentIsBlocks: true,
		Timestamp:       NowMillis(),
	}
}

// NewSystemMessage creates a system message with string content.
func NewSystemMessage(text string) Message {
	return Message{
		Role:      RoleSystem,
		RawText:   text,
		Timestamp: NowMillis(),
	}
}

// Clone returns a deep-enough copy of m for safe concurrent event emission.
func (m Message) Clone() Message {
	cp := m
	if m.Content != nil {
		cp.Content = make([]ContentBlock, len(m.Content))
		for i, b := range m.Content {
			cp.Content[i] = b
			if b.Arguments != nil {
				argsCopy := make(map[string]any, len(b.Arguments))
				for k, v := range b.Arguments {
					argsCopy[k] = v
				}
				cp.Content[i].Arguments = argsCopy
			}
		}
	}
	if m.Sections != nil {
		cp.Sections = make(map[string]*string, len(m.Sections))
		for k, v := range m.Sections {
			if v == nil {
				cp.Sections[k] = nil
			} else {
				s := *v
				cp.Sections[k] = &s
			}
		}
	}
	if m.ToolsAdded != nil {
		cp.ToolsAdded = slices.Clone(m.ToolsAdded)
	}
	if m.ToolsRemoved != nil {
		cp.ToolsRemoved = slices.Clone(m.ToolsRemoved)
	}
	if m.Usage != nil {
		u := *m.Usage
		cp.Usage = &u
	}
	return cp
}

// TextContent returns concatenated text from RawText or Text content blocks.
func (m Message) TextContent() string {
	if !m.ContentIsBlocks {
		return m.RawText
	}
	var sb strings.Builder
	for _, b := range m.Content {
		if b.Type == ContentText {
			sb.WriteString(b.Text)
		}
	}
	return sb.String()
}

// ContentBlocks returns Content when ContentIsBlocks is true, or wraps non-empty RawText.
func (m Message) ContentBlocks() []ContentBlock {
	if m.ContentIsBlocks {
		return m.Content
	}
	if m.RawText == "" {
		return nil
	}
	return []ContentBlock{TextBlock(m.RawText)}
}

// ToolCalls returns all toolCall blocks on an assistant message.
func (m Message) ToolCalls() []ContentBlock {
	var out []ContentBlock
	for _, b := range m.Content {
		if b.Type == ContentToolCall {
			out = append(out, b)
		}
	}
	return out
}

// MarshalJSON serializes Message in upstream Pi's exact JSON wire format.
func (m Message) MarshalJSON() ([]byte, error) {
	type wireMessage struct {
		Role               Role               `json:"role"`
		Content            any                `json:"content,omitempty"`
		Sections           map[string]*string `json:"sections,omitempty"`
		ToolsAdded         []ToolDeclaration  `json:"toolsAdded,omitempty"`
		ToolsRemoved       []RemovedTool      `json:"toolsRemoved,omitempty"`
		API                string             `json:"api,omitempty"`
		Provider           string             `json:"provider,omitempty"`
		Model              string             `json:"model,omitempty"`
		ResponseID         string             `json:"responseId,omitempty"`
		ResponseModel      string             `json:"responseModel,omitempty"`
		Usage              *Usage             `json:"usage,omitempty"`
		StopReason         StopReason         `json:"stopReason,omitempty"`
		RawStopReason      string             `json:"rawStopReason,omitempty"`
		ErrorMessage       string             `json:"errorMessage,omitempty"`
		ThinkingLevel      ThinkingLevel      `json:"thinkingLevel,omitempty"`
		ToolCallID         string             `json:"toolCallId,omitempty"`
		ToolName           string             `json:"toolName,omitempty"`
		Details            any                `json:"details,omitempty"`
		IsError            bool               `json:"isError"`
		DurationMs         *int64             `json:"durationMs,omitempty"`
		CustomType         string             `json:"customType,omitempty"`
		Display            *bool              `json:"display,omitempty"`
		Command            string             `json:"command,omitempty"`
		Output             string             `json:"output,omitempty"`
		ExitCode           *int               `json:"exitCode,omitempty"`
		Cancelled          bool               `json:"cancelled,omitempty"`
		Truncated          bool               `json:"truncated,omitempty"`
		FullOutputPath     string             `json:"fullOutputPath,omitempty"`
		ExcludeFromContext bool               `json:"excludeFromContext,omitempty"`
		Summary            string             `json:"summary,omitempty"`
		TokensBefore       int                `json:"tokensBefore,omitempty"`
		FromID             string             `json:"fromId,omitempty"`
		Timestamp          int64              `json:"timestamp"`
	}

	// Build role-appropriate representation so `isError` or `content` is always present where Pi expects it.
	raw := map[string]any{
		"role":      m.Role,
		"timestamp": m.Timestamp,
	}

	hasContentRole := m.Role == RoleSystem || m.Role == RoleUser || m.Role == RoleAssistant || m.Role == RoleToolResult || m.Role == RoleCustom
	if hasContentRole {
		if m.Role == RoleAssistant || m.Role == RoleToolResult || m.ContentIsBlocks {
			blocks := m.Content
			if blocks == nil {
				blocks = []ContentBlock{}
			}
			raw["content"] = blocks
		} else {
			raw["content"] = m.RawText
		}
	}

	if len(m.Sections) > 0 {
		raw["sections"] = m.Sections
	}
	if len(m.ToolsAdded) > 0 {
		raw["toolsAdded"] = m.ToolsAdded
	}
	if len(m.ToolsRemoved) > 0 {
		raw["toolsRemoved"] = m.ToolsRemoved
	}
	if m.API != "" {
		raw["api"] = m.API
	}
	if m.Provider != "" {
		raw["provider"] = m.Provider
	}
	if m.Model != "" {
		raw["model"] = m.Model
	}
	if m.ResponseID != "" {
		raw["responseId"] = m.ResponseID
	}
	if m.ResponseModel != "" {
		raw["responseModel"] = m.ResponseModel
	}
	if m.Usage != nil {
		raw["usage"] = m.Usage
	}
	if m.StopReason != "" {
		raw["stopReason"] = m.StopReason
	}
	if m.RawStopReason != "" {
		raw["rawStopReason"] = m.RawStopReason
	}
	if m.ErrorMessage != "" {
		raw["errorMessage"] = m.ErrorMessage
	}
	if m.ThinkingLevel != "" {
		raw["thinkingLevel"] = m.ThinkingLevel
	}
	if m.ToolCallID != "" {
		raw["toolCallId"] = m.ToolCallID
	}
	if m.ToolName != "" {
		raw["toolName"] = m.ToolName
	}
	if m.Details != nil {
		raw["details"] = m.Details
	}
	if m.Role == RoleToolResult || m.IsError {
		raw["isError"] = m.IsError
	}
	if m.DurationMs != nil {
		raw["durationMs"] = *m.DurationMs
	}
	if m.CustomType != "" {
		raw["customType"] = m.CustomType
	}
	if m.Display != nil {
		raw["display"] = *m.Display
	}
	if m.Role == RoleBashExecution {
		raw["command"] = m.Command
		raw["output"] = m.Output
		if m.ExitCode != nil {
			raw["exitCode"] = *m.ExitCode
		}
		raw["cancelled"] = m.Cancelled
		raw["truncated"] = m.Truncated
		if m.FullOutputPath != "" {
			raw["fullOutputPath"] = m.FullOutputPath
		}
		if m.ExcludeFromContext {
			raw["excludeFromContext"] = true
		}
	}
	if m.Role == RoleCompactionSummary {
		raw["summary"] = m.Summary
		raw["tokensBefore"] = m.TokensBefore
	}
	if m.Role == RoleBranchSummary {
		raw["summary"] = m.Summary
		raw["fromId"] = m.FromID
	}

	_ = wireMessage{}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(raw); err != nil {
		return nil, err
	}
	out := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	return out, nil
}

// UnmarshalJSON parses a Message from JSON, handling both string and array content.
func (m *Message) UnmarshalJSON(data []byte) error {
	type alias struct {
		Role               Role               `json:"role"`
		Content            json.RawMessage    `json:"content"`
		Sections           map[string]*string `json:"sections"`
		ToolsAdded         []ToolDeclaration  `json:"toolsAdded"`
		ToolsRemoved       []RemovedTool      `json:"toolsRemoved"`
		API                string             `json:"api"`
		Provider           string             `json:"provider"`
		Model              string             `json:"model"`
		ResponseID         string             `json:"responseId"`
		ResponseModel      string             `json:"responseModel"`
		Usage              *Usage             `json:"usage"`
		StopReason         StopReason         `json:"stopReason"`
		RawStopReason      string             `json:"rawStopReason"`
		ErrorMessage       string             `json:"errorMessage"`
		ThinkingLevel      ThinkingLevel      `json:"thinkingLevel"`
		ToolCallID         string             `json:"toolCallId"`
		ToolName           string             `json:"toolName"`
		Details            any                `json:"details"`
		IsError            bool               `json:"isError"`
		DurationMs         *int64             `json:"durationMs"`
		CustomType         string             `json:"customType"`
		Display            *bool              `json:"display"`
		Command            string             `json:"command"`
		Output             string             `json:"output"`
		ExitCode           *int               `json:"exitCode"`
		Cancelled          bool               `json:"cancelled"`
		Truncated          bool               `json:"truncated"`
		FullOutputPath     string             `json:"fullOutputPath"`
		ExcludeFromContext bool               `json:"excludeFromContext"`
		Summary            string             `json:"summary"`
		TokensBefore       int                `json:"tokensBefore"`
		FromID             string             `json:"fromId"`
		Timestamp          int64              `json:"timestamp"`
	}
	var a alias
	if err := json.Unmarshal(data, &a); err != nil {
		return err
	}
	*m = Message{
		Role:               a.Role,
		Sections:           a.Sections,
		ToolsAdded:         a.ToolsAdded,
		ToolsRemoved:       a.ToolsRemoved,
		API:                a.API,
		Provider:           a.Provider,
		Model:              a.Model,
		ResponseID:         a.ResponseID,
		ResponseModel:      a.ResponseModel,
		Usage:              a.Usage,
		StopReason:         a.StopReason,
		RawStopReason:      a.RawStopReason,
		ErrorMessage:       a.ErrorMessage,
		ThinkingLevel:      a.ThinkingLevel,
		ToolCallID:         a.ToolCallID,
		ToolName:           a.ToolName,
		Details:            a.Details,
		IsError:            a.IsError,
		DurationMs:         a.DurationMs,
		CustomType:         a.CustomType,
		Display:            a.Display,
		Command:            a.Command,
		Output:             a.Output,
		ExitCode:           a.ExitCode,
		Cancelled:          a.Cancelled,
		Truncated:          a.Truncated,
		FullOutputPath:     a.FullOutputPath,
		ExcludeFromContext: a.ExcludeFromContext,
		Summary:            a.Summary,
		TokensBefore:       a.TokensBefore,
		FromID:             a.FromID,
		Timestamp:          a.Timestamp,
	}
	trimmed := bytes.TrimSpace(a.Content)
	if len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) {
		if trimmed[0] == '[' {
			var blocks []ContentBlock
			if err := json.Unmarshal(trimmed, &blocks); err != nil {
				return err
			}
			m.Content = blocks
			m.ContentIsBlocks = true
		} else if trimmed[0] == '"' {
			var s string
			if err := json.Unmarshal(trimmed, &s); err != nil {
				return err
			}
			m.RawText = s
			m.ContentIsBlocks = false
		}
	} else if m.Role == RoleAssistant || m.Role == RoleToolResult {
		m.Content = []ContentBlock{}
		m.ContentIsBlocks = true
	}
	return nil
}

// ModelCostTier defines tiered pricing above an input token threshold.
type ModelCostTier struct {
	InputTokensAbove int     `json:"inputTokensAbove"`
	Input            float64 `json:"input"`
	Output           float64 `json:"output"`
	CacheRead        float64 `json:"cacheRead"`
	CacheWrite       float64 `json:"cacheWrite"`
}

// ModelCost defines per-1M-token USD pricing rates.
type ModelCost struct {
	Input      float64         `json:"input"`
	Output     float64         `json:"output"`
	CacheRead  float64         `json:"cacheRead"`
	CacheWrite float64         `json:"cacheWrite"`
	Tiers      []ModelCostTier `json:"tiers,omitempty"`
}

// Compat configures OpenAI-compatible dialect quirks per provider/model.
type Compat struct {
	SupportsStore                               *bool  `json:"supportsStore,omitempty"`
	SupportsDeveloperRole                       *bool  `json:"supportsDeveloperRole,omitempty"`
	SupportsReasoningEffort                     *bool  `json:"supportsReasoningEffort,omitempty"`
	SupportsUsageInStreaming                    *bool  `json:"supportsUsageInStreaming,omitempty"`
	SupportsFinishReason                        *bool  `json:"supportsFinishReason,omitempty"`
	MaxTokensField                              string `json:"maxTokensField,omitempty"` // "max_tokens" or "max_completion_tokens"
	RequiresToolResultName                      *bool  `json:"requiresToolResultName,omitempty"`
	RequiresAssistantAfterToolResult            *bool  `json:"requiresAssistantAfterToolResult,omitempty"`
	RequiresThinkingAsText                      *bool  `json:"requiresThinkingAsText,omitempty"`
	RequiresReasoningContentOnAssistantMessages *bool  `json:"requiresReasoningContentOnAssistantMessages,omitempty"`
	ThinkingFormat                              string `json:"thinkingFormat,omitempty"` // "deepseek", "openai", "openrouter", "qwen", "zai"
	SupportsStrictMode                          *bool  `json:"supportsStrictMode,omitempty"`
	SupportsMidConvoSystemMessages              *bool  `json:"supportsMidConvoSystemMessages,omitempty"`
	SupportsMidConvoToolAdditions               *bool  `json:"supportsMidConvoToolAdditions,omitempty"`

	// OpenAI Responses API & Custom Gateway compatibility options
	SessionAffinityFormat           string `json:"sessionAffinityFormat,omitempty"` // "openai", "openrouter", "none"
	SupportsLongCacheRetention      *bool  `json:"supportsLongCacheRetention,omitempty"`
	SupportsExplicitPromptCacheMode *bool  `json:"supportsExplicitPromptCacheMode,omitempty"`
	SupportsMaxOutputTokens         *bool  `json:"supportsMaxOutputTokens,omitempty"`
	SupportsOpenAIGrammarTools      *bool  `json:"supportsOpenAIGrammarTools,omitempty"`
	SupportsAdditionalTools         *bool  `json:"supportsAdditionalTools,omitempty"`
	SupportsToolSearch              *bool  `json:"supportsToolSearch,omitempty"`
	AuthHeader                      *bool  `json:"authHeader,omitempty"`
}

// BoolPtr returns a pointer to v.
func BoolPtr(v bool) *bool { return &v }

// ModelType distinguishes chat models from decision ("classifier") and image generation ("image") models (Pi 1.11.0).
type ModelType string

const (
	ModelTypeChat       ModelType = "chat"
	ModelTypeClassifier ModelType = "classifier"
	ModelTypeImage      ModelType = "image"
)

// Model describes a concrete model (chat, classifier, or image) in the catalog.
type Model struct {
	Type             ModelType         `json:"type,omitempty"` // "" or "chat", "classifier", "image"
	ID               string            `json:"id"`
	Name             string            `json:"name"`
	Label            string            `json:"label,omitempty"`
	Rank             int               `json:"rank,omitempty"`
	API              string            `json:"api"`
	Provider         string            `json:"provider"`
	BaseURL          string            `json:"baseUrl"`
	Reasoning        bool              `json:"reasoning"`
	ThinkingLevelMap map[string]any    `json:"thinkingLevelMap,omitempty"` // maps level -> string or nil (unsupported)
	Input            []string          `json:"input"`                      // ["text"], ["text", "image"]
	Cost             ModelCost         `json:"cost"`
	ContextWindow    int               `json:"contextWindow"`
	MaxTokens        int               `json:"maxTokens"`
	Headers          map[string]string `json:"headers,omitempty"`
	Compat           *Compat           `json:"compat,omitempty"`
}

// EffectiveType returns m.Type, defaulting empty to ModelTypeChat.
func (m Model) EffectiveType() ModelType {
	switch m.Type {
	case ModelTypeClassifier, ModelTypeImage:
		return m.Type
	default:
		return ModelTypeChat
	}
}

// SupportsImages reports whether m accepts image blocks.
func (m Model) SupportsImages() bool {
	return slices.Contains(m.Input, "image")
}

// CalculateCost computes USD cost fields on u from m.Cost (rates per 1M tokens),
// applying tiered pricing when total input tokens exceed a configured tier threshold.
func CalculateCost(m Model, u *Usage) {
	inRate := m.Cost.Input
	outRate := m.Cost.Output
	crRate := m.Cost.CacheRead
	cwRate := m.Cost.CacheWrite
	if len(m.Cost.Tiers) > 0 {
		totalInput := u.Input + u.CacheRead + u.CacheWrite
		bestThreshold := -1
		for _, tier := range m.Cost.Tiers {
			if totalInput > tier.InputTokensAbove && tier.InputTokensAbove > bestThreshold {
				bestThreshold = tier.InputTokensAbove
				inRate = tier.Input
				outRate = tier.Output
				crRate = tier.CacheRead
				cwRate = tier.CacheWrite
			}
		}
	}
	u.Cost.Input = (float64(u.Input) / 1_000_000.0) * inRate
	u.Cost.Output = (float64(u.Output) / 1_000_000.0) * outRate
	u.Cost.CacheRead = (float64(u.CacheRead) / 1_000_000.0) * crRate
	u.Cost.CacheWrite = (float64(u.CacheWrite) / 1_000_000.0) * cwRate
	if !u.Cost.TotalFromProvider {
		u.Cost.Total = u.Cost.Input + u.Cost.Output + u.Cost.CacheRead + u.Cost.CacheWrite
	}
}

func isThinkingLevelSupported(m Model, lvl ThinkingLevel) bool {
	if !m.Reasoning {
		return lvl == ThinkingOff
	}
	if lvl == ThinkingOff {
		if m.ThinkingLevelMap != nil {
			if v, exists := m.ThinkingLevelMap["off"]; exists && v == nil {
				return false
			}
		}
		return true
	}
	if len(m.ThinkingLevelMap) == 0 {
		return lvl != ThinkingXHigh && lvl != ThinkingMax
	}
	v, exists := m.ThinkingLevelMap[string(lvl)]
	if exists {
		return v != nil
	}
	// Standard levels (minimal..high) default to identity when omitted; xhigh/max require explicit mapping.
	return lvl != ThinkingXHigh && lvl != ThinkingMax
}

// ClampThinkingLevel maps a requested ThinkingLevel to one supported by m.
func ClampThinkingLevel(m Model, requested ThinkingLevel) ThinkingLevel {
	if !m.Reasoning || requested == "" || requested == ThinkingOff {
		if m.Reasoning && isThinkingLevelSupported(m, ThinkingOff) {
			return ThinkingOff
		}
		if !m.Reasoning {
			return ThinkingOff
		}
	}
	if requested != "" && isThinkingLevelSupported(m, requested) {
		return requested
	}
	// Find closest supported level, preferring lower first then higher.
	idx := slices.Index(AllThinkingLevels, requested)
	if idx < 0 {
		idx = slices.Index(AllThinkingLevels, ThinkingMedium)
	}
	for i := idx - 1; i >= 0; i-- {
		lvl := AllThinkingLevels[i]
		if isThinkingLevelSupported(m, lvl) {
			return lvl
		}
	}
	for i := idx + 1; i < len(AllThinkingLevels); i++ {
		lvl := AllThinkingLevels[i]
		if isThinkingLevelSupported(m, lvl) {
			return lvl
		}
	}
	return ThinkingOff
}

// AvailableThinkingLevels returns the supported thinking levels for m.
func AvailableThinkingLevels(m Model) []ThinkingLevel {
	if !m.Reasoning {
		return []ThinkingLevel{ThinkingOff}
	}
	var levels []ThinkingLevel
	for _, lvl := range AllThinkingLevels {
		if isThinkingLevelSupported(m, lvl) {
			levels = append(levels, lvl)
		}
	}
	if len(levels) == 0 {
		return []ThinkingLevel{ThinkingOff}
	}
	return levels
}

// TranscriptContext holds normalized transcript messages passed into StreamFn.
type TranscriptContext struct {
	Messages []Message `json:"messages"`
}

// StreamOptions configures a single provider stream request.
type StreamOptions struct {
	APIKey         string
	Env            map[string]string
	Headers        map[string]string
	Temperature    *float64
	MaxTokens      int
	Reasoning      ThinkingLevel
	ToolChoice     string
	SessionID      string
	CacheRetention string // "short" (default), "long", or "none"
	ServiceTier    string // "auto", "default", "flex", "priority", "fast"
	Timeout        time.Duration
	MaxRetries     int // transport-level retries (default 2)
	MaxRetryDelay  time.Duration
	HTTPClient     *http.Client
	SamplingParams map[string]any
}

// AssistantEventType names a streaming event from an LLM call.
type AssistantEventType string

const (
	AssistantEventStart         AssistantEventType = "start"
	AssistantEventTextStart     AssistantEventType = "text_start"
	AssistantEventTextDelta     AssistantEventType = "text_delta"
	AssistantEventTextEnd       AssistantEventType = "text_end"
	AssistantEventThinkingStart AssistantEventType = "thinking_start"
	AssistantEventThinkingDelta AssistantEventType = "thinking_delta"
	AssistantEventThinkingEnd   AssistantEventType = "thinking_end"
	AssistantEventToolCallStart AssistantEventType = "toolcall_start"
	AssistantEventToolCallDelta AssistantEventType = "toolcall_delta"
	AssistantEventToolCallEnd   AssistantEventType = "toolcall_end"
	AssistantEventDone          AssistantEventType = "done"
	AssistantEventError         AssistantEventType = "error"
)

// AssistantMessageEvent is emitted incrementally while streaming an assistant turn.
type AssistantMessageEvent struct {
	Type         AssistantEventType `json:"type"`
	ContentIndex int                `json:"contentIndex,omitempty"`
	Delta        string             `json:"delta,omitempty"`
	Content      string             `json:"content,omitempty"`
	ToolCall     *ContentBlock      `json:"toolCall,omitempty"`
	Partial      *Message           `json:"partial,omitempty"`
	Reason       StopReason         `json:"reason,omitempty"`
	Message      *Message           `json:"message,omitempty"`
	Error        *Message           `json:"error,omitempty"`
}

// EventStream delivers AssistantMessageEvents in strict FIFO order without bounding
// the producer (matching JS AssistantMessageEventStream), so callers that only await
// Result() (such as Compaction or SummarizeBranch on long responses) never deadlock
// Push() even when thousands of SSE delta chunks are emitted.
type EventStream struct {
	buf       int
	outOnce   sync.Once
	out       chan AssistantMessageEvent
	done      chan struct{}
	endOnce   sync.Once
	mu        sync.Mutex
	cond      *sync.Cond
	queue     []AssistantMessageEvent
	readIdx   int
	closed    bool
	result    Message
}

// NewEventStream creates an EventStream with unbounded producer queueing.
func NewEventStream(buf int) *EventStream {
	if buf <= 0 {
		buf = 128
	}
	s := &EventStream{
		buf:  buf,
		done: make(chan struct{}),
	}
	s.cond = sync.NewCond(&s.mu)
	return s
}

// Events returns the read-only event channel, closed after all queued events are delivered.
func (s *EventStream) Events() <-chan AssistantMessageEvent {
	s.outOnce.Do(func() {
		s.out = make(chan AssistantMessageEvent, s.buf)
		go func() {
			defer close(s.out)
			for {
				s.mu.Lock()
				for s.readIdx >= len(s.queue) && !s.closed {
					s.cond.Wait()
				}
				if s.readIdx >= len(s.queue) && s.closed {
					s.mu.Unlock()
					return
				}
				ev := s.queue[s.readIdx]
				s.queue[s.readIdx] = AssistantMessageEvent{} // release references promptly
				s.readIdx++
				if s.readIdx > 512 && s.readIdx*2 >= len(s.queue) {
					rem := len(s.queue) - s.readIdx
					copy(s.queue[:rem], s.queue[s.readIdx:])
					s.queue = s.queue[:rem]
					s.readIdx = 0
				}
				s.mu.Unlock()
				s.out <- ev
			}
		}()
	})
	return s.out
}

// Push appends an event to the stream without blocking the producer. Must not be called after End.
func (s *EventStream) Push(ev AssistantMessageEvent) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	switch ev.Type {
	case AssistantEventDone:
		if ev.Message != nil {
			s.result = ev.Message.Clone()
		}
	case AssistantEventError:
		if ev.Error != nil {
			s.result = ev.Error.Clone()
		}
	}
	s.queue = append(s.queue, ev)
	s.cond.Broadcast()
	s.mu.Unlock()
}

// End finalizes the result and marks the stream complete.
func (s *EventStream) End(final *Message) {
	s.endOnce.Do(func() {
		s.mu.Lock()
		if final != nil {
			s.result = final.Clone()
		}
		s.closed = true
		s.cond.Broadcast()
		close(s.done)
		s.mu.Unlock()
	})
}

// Result waits for End() and returns the final AssistantMessage.
func (s *EventStream) Result() Message {
	<-s.done
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.result.Clone()
}

// StreamFn is the uniform streaming contract used by AgentLoop and Compaction.
// Contract: never panics or returns nil; request/model failures are encoded as
// an AssistantEventError event and a final Message with StopReason "error" or "aborted".
type StreamFn func(ctx context.Context, model Model, transcript TranscriptContext, opts StreamOptions) *EventStream

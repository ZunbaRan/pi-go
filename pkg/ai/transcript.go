package ai

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// CreateInitialSystemMessage builds the leading system message for a prompt and tool set.
func CreateInitialSystemMessage(systemPrompt string, tools []ToolDeclaration) *Message {
	if systemPrompt == "" && len(tools) == 0 {
		return nil
	}
	msg := Message{
		Role:      RoleSystem,
		RawText:   systemPrompt,
		Timestamp: 0,
	}
	if len(tools) > 0 {
		msg.ToolsAdded = append([]ToolDeclaration(nil), tools...)
	}
	return &msg
}

// NormalizeContext folds an optional systemPrompt and tools slice in front of messages.
func NormalizeContext(systemPrompt string, tools []ToolDeclaration, messages []Message) TranscriptContext {
	head := CreateInitialSystemMessage(systemPrompt, tools)
	if head == nil {
		return TranscriptContext{Messages: append([]Message(nil), messages...)}
	}
	out := make([]Message, 0, len(messages)+1)
	out = append(out, *head)
	out = append(out, messages...)
	return TranscriptContext{Messages: out}
}

// GetCurrentTools resolves the active tool declarations after applying every system message delta in order.
func GetCurrentTools(messages []Message) []ToolDeclaration {
	order := make([]string, 0)
	byName := make(map[string]ToolDeclaration)
	for _, m := range messages {
		if m.Role != RoleSystem {
			continue
		}
		for _, rem := range m.ToolsRemoved {
			delete(byName, rem.Name)
		}
		for _, add := range m.ToolsAdded {
			if _, exists := byName[add.Name]; !exists {
				order = append(order, add.Name)
			}
			byName[add.Name] = add
		}
	}
	out := make([]ToolDeclaration, 0, len(byName))
	seen := make(map[string]bool, len(byName))
	for _, name := range order {
		if decl, ok := byName[name]; ok && !seen[name] {
			seen[name] = true
			out = append(out, decl)
		}
	}
	return out
}

// sectionOrder defines deterministic rendering order for structured system prompt sections.
var sectionOrder = []string{
	"preamble",
	"tools",
	"rules",
	"docs",
	"addendum",
	"project_context",
	"skills",
	"cwd",
}

// GetSystemMessageText renders a SystemMessage's content and sections into text.
func GetSystemMessageText(msg Message) string {
	var parts []string
	base := msg.TextContent()
	if base != "" {
		parts = append(parts, base)
	}
	if len(msg.Sections) > 0 {
		rendered := make(map[string]bool, len(msg.Sections))
		for _, key := range sectionOrder {
			if val, ok := msg.Sections[key]; ok && val != nil && *val != "" {
				parts = append(parts, *val)
				rendered[key] = true
			}
		}
		var extras []string
		for key, val := range msg.Sections {
			if !rendered[key] && val != nil && *val != "" {
				extras = append(extras, key)
			}
		}
		sort.Strings(extras)
		for _, key := range extras {
			parts = append(parts, *msg.Sections[key])
		}
	}
	return strings.Join(parts, "\n\n")
}

// RenderSystemMessageUpdate renders a mid-conversation system message update.
func RenderSystemMessageUpdate(msg Message) string {
	return GetSystemMessageText(msg)
}

// GetCurrentSystemMessage replays all system messages into one leading system message.
func GetCurrentSystemMessage(messages []Message) *Message {
	var contents []string
	var sectionKeys []string
	sections := make(map[string]string)
	var firstTimestamp *int64

	for _, m := range messages {
		if m.Role != RoleSystem {
			continue
		}
		if firstTimestamp == nil {
			ts := m.Timestamp
			firstTimestamp = &ts
		}
		txt := m.TextContent()
		if txt != "" {
			contents = append(contents, txt)
		}
		for k, v := range m.Sections {
			if v == nil {
				delete(sections, k)
			} else {
				if _, ok := sections[k]; !ok {
					sectionKeys = append(sectionKeys, k)
				}
				sections[k] = *v
			}
		}
	}
	tools := GetCurrentTools(messages)
	if firstTimestamp == nil && len(tools) == 0 {
		return nil
	}
	ts := int64(0)
	if firstTimestamp != nil {
		ts = *firstTimestamp
	}
	out := Message{
		Role:      RoleSystem,
		RawText:   strings.Join(contents, "\n\n"),
		Timestamp: ts,
	}
	if len(sections) > 0 {
		out.Sections = make(map[string]*string, len(sections))
		for _, k := range sectionKeys {
			if v, ok := sections[k]; ok {
				val := v
				out.Sections[k] = &val
			}
		}
	}
	if len(tools) > 0 {
		out.ToolsAdded = tools
	}
	return &out
}

// GetCurrentSystemPrompt renders the current system prompt text after replaying every system message.
func GetCurrentSystemPrompt(messages []Message) string {
	sys := GetCurrentSystemMessage(messages)
	if sys == nil {
		return ""
	}
	return GetSystemMessageText(*sys)
}

// CollapseSystemMessages collapses all system messages into one leading system message.
func CollapseSystemMessages(ctx TranscriptContext) TranscriptContext {
	head := GetCurrentSystemMessage(ctx.Messages)
	out := make([]Message, 0, len(ctx.Messages))
	if head != nil {
		out = append(out, *head)
	}
	for _, m := range ctx.Messages {
		if m.Role != RoleSystem {
			out = append(out, m)
		}
	}
	return TranscriptContext{Messages: out}
}

// ResolveTranscript collapses system messages unless mid-conversation system messages are supported.
func ResolveTranscript(ctx TranscriptContext, supportsMidConvoSystemMessages bool) TranscriptContext {
	if supportsMidConvoSystemMessages {
		return ctx
	}
	return CollapseSystemMessages(ctx)
}

// CanonicalDeclarationJSON serializes a ToolDeclaration deterministically for equality checks.
func CanonicalDeclarationJSON(d ToolDeclaration) string {
	norm := ToolDeclaration{
		Name:                d.Name,
		Description:         d.Description,
		Parameters:          d.Parameters,
		ConstrainedSampling: d.ConstrainedSampling,
	}
	if norm.Parameters == nil {
		norm.Parameters = map[string]any{"type": "object", "properties": map[string]any{}}
	}
	b, err := json.Marshal(norm)
	if err != nil {
		return fmt.Sprintf("%s:%s", d.Name, d.Description)
	}
	return string(b)
}

// DeclarationsEqual reports whether two ToolDeclarations expose the exact same model interface.
func DeclarationsEqual(a, b ToolDeclaration) bool {
	return CanonicalDeclarationJSON(a) == CanonicalDeclarationJSON(b)
}

// ToolStateChanges holds the delta between two tool sets.
type ToolStateChanges struct {
	ToolsAdded   []ToolDeclaration
	ToolsRemoved []RemovedTool
}

// GetToolStateChanges compares previous and current complete tool sets.
func GetToolStateChanges(previous, current []ToolDeclaration) ToolStateChanges {
	prevMap := make(map[string]ToolDeclaration, len(previous))
	for _, t := range previous {
		prevMap[t.Name] = t
	}
	currMap := make(map[string]ToolDeclaration, len(current))
	for _, t := range current {
		currMap[t.Name] = t
	}

	var added []ToolDeclaration
	for _, t := range current {
		prev, ok := prevMap[t.Name]
		if !ok || !DeclarationsEqual(prev, t) {
			added = append(added, t)
		}
	}
	var removed []RemovedTool
	for _, t := range previous {
		curr, ok := currMap[t.Name]
		if !ok || !DeclarationsEqual(t, curr) {
			removed = append(removed, RemovedTool{Name: t.Name})
		}
	}
	return ToolStateChanges{ToolsAdded: added, ToolsRemoved: removed}
}

// TransformMessages normalizes messages across models (dropping foreign thinking blocks,
// downgrading unsupported images, skipping errored/aborted assistant turns, and inserting
// synthetic error results for orphaned tool calls) — matching pi-ai's transformMessages().
func TransformMessages(messages []Message, model Model, normalizeToolCallID func(string) string) []Message {
	const (
		nonVisionUserPlaceholder = "(image omitted: model does not support images)"
		nonVisionToolPlaceholder = "(tool image omitted: model does not support images)"
	)

	replaceImages := func(blocks []ContentBlock, placeholder string) []ContentBlock {
		out := make([]ContentBlock, 0, len(blocks))
		prevWasPlaceholder := false
		for _, b := range blocks {
			if b.Type == ContentImage {
				if !prevWasPlaceholder {
					out = append(out, TextBlock(placeholder))
				}
				prevWasPlaceholder = true
				continue
			}
			out = append(out, b)
			prevWasPlaceholder = b.Type == ContentText && b.Text == placeholder
		}
		return out
	}

	supportsImg := model.SupportsImages()
	toolCallIDMap := make(map[string]string)

	// Pass 1: image downgrade, foreign thinking strip, toolCall ID normalization.
	pass1 := make([]Message, 0, len(messages))
	for _, msg := range messages {
		m := msg.Clone()
		if !supportsImg {
			if m.Role == RoleUser && m.ContentIsBlocks {
				m.Content = replaceImages(m.Content, nonVisionUserPlaceholder)
			} else if m.Role == RoleToolResult {
				m.Content = replaceImages(m.Content, nonVisionToolPlaceholder)
			}
		}

		switch m.Role {
		case RoleToolResult:
			if normID, ok := toolCallIDMap[m.ToolCallID]; ok && normID != m.ToolCallID {
				m.ToolCallID = normID
			}
		case RoleAssistant:
			isSameModel := m.Provider == model.Provider && m.API == model.API && m.Model == model.ID
			filtered := make([]ContentBlock, 0, len(m.Content))
			for _, b := range m.Content {
				switch b.Type {
				case ContentThinking:
					if !isSameModel {
						continue
					}
					if !b.Redacted && b.ThinkingSignature == "" && strings.TrimSpace(b.Thinking) == "" {
						continue
					}
					filtered = append(filtered, b)
				case ContentText:
					if !isSameModel {
						b.TextSignature = ""
					}
					filtered = append(filtered, b)
				case ContentToolCall:
					if !isSameModel {
						b.ThoughtSignature = ""
						if normalizeToolCallID != nil {
							normID := normalizeToolCallID(b.ID)
							if normID != b.ID {
								toolCallIDMap[b.ID] = normID
								b.ID = normID
							}
						}
					}
					filtered = append(filtered, b)
				default:
					filtered = append(filtered, b)
				}
			}
			m.Content = filtered
			m.ContentIsBlocks = true
		}
		pass1 = append(pass1, m)
	}

	// Pass 2: skip errored/aborted assistant messages & synthesize missing tool results.
	result := make([]Message, 0, len(pass1))
	var pendingToolCalls []ContentBlock
	existingToolResults := make(map[string]bool)
	var heldSystem []Message

	closePending := func() {
		if len(pendingToolCalls) > 0 {
			for _, tc := range pendingToolCalls {
				if !existingToolResults[tc.ID] {
					result = append(result, Message{
						Role:            RoleToolResult,
						ToolCallID:      tc.ID,
						ToolName:        tc.Name,
						Content:         []ContentBlock{TextBlock("No result provided")},
						ContentIsBlocks: true,
						IsError:         true,
						Timestamp:       NowMillis(),
					})
				}
			}
			pendingToolCalls = nil
			existingToolResults = make(map[string]bool)
		}
		if len(heldSystem) > 0 {
			result = append(result, heldSystem...)
			heldSystem = nil
		}
	}

	for _, m := range pass1 {
		switch m.Role {
		case RoleAssistant:
			closePending()
			if m.StopReason == StopError || m.StopReason == StopAborted {
				continue
			}
			tcs := m.ToolCalls()
			if len(tcs) > 0 {
				pendingToolCalls = tcs
				existingToolResults = make(map[string]bool)
			}
			result = append(result, m)
		case RoleToolResult:
			existingToolResults[m.ToolCallID] = true
			result = append(result, m)
		case RoleSystem:
			if len(pendingToolCalls) > 0 {
				heldSystem = append(heldSystem, m)
			} else {
				result = append(result, m)
			}
		case RoleUser:
			closePending()
			result = append(result, m)
		default:
			result = append(result, m)
		}
	}
	closePending()
	return result
}

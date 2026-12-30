// Replay budget and transcript -> ACP prompt conversion.
//
// Adapted from Alma (server-go/internal/acpsession/replaybudget.go and
// server-go/ai/acp/convert.go). Copyright (c) 2025-2026 yetone. Licensed
// under the MIT License.
//
// A fresh ACP session gets the part of the thread it has not seen flattened
// into one prompt. agy keeps only the first ~192 KB of any prompt, so the
// replay is held under a byte budget, or the newest question is the part it
// cuts. The latest user prompt is never touched; older oversized parts are
// clipped, and if that is still too much the oldest turns are left out at a
// user boundary. Assistant tool-call summaries, tool results and image
// blocks survive the flattening.

package acp

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"pi-go/pkg/ai"
)

const (
	// ReplayPromptBytes caps the text of one replayed prompt (system prompt
	// included), below agy's ~192 KB cutoff.
	ReplayPromptBytes = 160_000
	// replayMinHistoryBytes is left for history however long the system
	// prompt is.
	replayMinHistoryBytes = 16_000
	// ReplayPartCharCap is the size an older message part is clipped to
	// before whole turns are dropped.
	ReplayPartCharCap = 8_000
	// replayFramingBytes covers the history wrapper and block framing.
	replayFramingBytes = 256

	replayContinueText = "Continue."
)

// replayClipCaps are tried in order until the replay fits.
var replayClipCaps = []int{ReplayPartCharCap, 4_000, 2_000, 1_000, 400}

// ReplayBudgetBytes is the byte budget left for the replayed transcript once
// the system prompt is accounted for.
func ReplayBudgetBytes(systemPrompt string) int {
	return max(replayMinHistoryBytes, ReplayPromptBytes-len(systemPrompt))
}

// ReplayOptions configures BuildReplayPrompt.
type ReplayOptions struct {
	// SystemPrompt is the session's system prompt. It counts against the
	// budget wherever it travels.
	SystemPrompt string
	// InlineSystem puts SystemPrompt into the prompt as a leading text block
	// (for an agent that takes no system prompt of its own).
	InlineSystem bool
	// SupportsImages reports whether the agent advertised image prompts.
	SupportsImages bool
	// MaxBytes overrides the byte budget (0 = ReplayBudgetBytes(SystemPrompt)).
	MaxBytes int
	// PartCharCap overrides ReplayPartCharCap (0 = default).
	PartCharCap int
}

// ReplayPrompt is a transcript flattened into ACP prompt content blocks.
type ReplayPrompt struct {
	Blocks []map[string]any
	// OmittedMessages is how many of the earliest messages were left out.
	OmittedMessages int
	// ClippedParts is how many older parts were shortened.
	ClippedParts int
	// TextBytes is the total size of the text blocks (system prompt block
	// excluded), the figure the budget bounds.
	TextBytes int
}

// ReplayResult is the outcome of BoundReplayMessages; Changed is false when
// Messages is the input itself.
type ReplayResult struct {
	Messages        []ai.Message
	OmittedMessages int
	ClippedParts    int
	Changed         bool
}

func replayJSON(v any) string {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if enc.Encode(v) != nil {
		return "null"
	}
	return strings.TrimSuffix(b.String(), "\n")
}

// clipReplayText keeps 70% of capChars from the head and the rest from the
// tail, counted in runes.
func clipReplayText(text string, capChars int) string {
	r := []rune(text)
	if len(r) <= capChars || capChars <= 0 {
		return text
	}
	head := capChars * 7 / 10
	tail := capChars - head
	return string(r[:head]) + "\n…[" + strconv.Itoa(len(r)-capChars) + " characters left out]…\n" + string(r[len(r)-tail:])
}

func runeLenExceeds(s string, n int) bool {
	if len(s) <= n {
		return false
	}
	count := 0
	for range s {
		count++
		if count > n {
			return true
		}
	}
	return false
}

// renderReplayEntry writes one message the way the flattened history shows
// it. Images are not part of the text; they are counted by replayImages.
func renderReplayEntry(m ai.Message) string {
	var sb strings.Builder
	writeBlocks := func() {
		first := true
		for _, b := range m.ContentBlocks() {
			var piece string
			switch b.Type {
			case ai.ContentText:
				piece = b.Text
			case ai.ContentToolCall:
				piece = "[Tool Call: " + b.Name + "(" + replayJSON(b.Arguments) + ")]"
			case ai.ContentImage:
				mime := b.MimeType
				if mime == "" {
					mime = "image/png"
				}
				piece = "[" + mime + " image attached]"
			default:
				continue // thinking is the agent's own, never replayed
			}
			if strings.TrimSpace(piece) == "" {
				continue
			}
			if !first {
				sb.WriteString("\n")
			}
			sb.WriteString(piece)
			first = false
		}
	}
	switch m.Role {
	case ai.RoleUser:
		sb.WriteString("[User]\n")
		writeBlocks()
	case ai.RoleAssistant:
		sb.WriteString("[Assistant]\n")
		writeBlocks()
	case ai.RoleToolResult:
		name := m.ToolName
		if name == "" {
			name = "tool"
		}
		if m.IsError {
			sb.WriteString("[Tool Result: " + name + " (error)]\n")
		} else {
			sb.WriteString("[Tool Result: " + name + "]\n")
		}
		before := sb.Len()
		writeBlocks()
		if sb.Len() == before {
			sb.WriteString("(no tool output)")
		}
	case ai.RoleCompactionSummary, ai.RoleBranchSummary:
		sb.WriteString("[Summary of earlier conversation]\n")
		sb.WriteString(m.Summary)
	case ai.RoleBashExecution:
		sb.WriteString("[Shell Command]\n$ " + m.Command + "\n" + m.Output)
	default:
		sb.WriteString("[Context]\n")
		writeBlocks()
	}
	return sb.String()
}

func replayEntryBytes(m ai.Message) int {
	return len(renderReplayEntry(m)) + 2
}

// clipReplayMessage shortens the oversized parts of an older message. Images
// of a user or assistant message are replaced by a note; a tool result keeps
// its images.
func clipReplayMessage(m ai.Message, capChars int) (ai.Message, int) {
	clipped := 0
	if runeLenExceeds(m.Summary, capChars) {
		m.Summary = clipReplayText(m.Summary, capChars)
		clipped++
	}
	if runeLenExceeds(m.Output, capChars) {
		m.Output = clipReplayText(m.Output, capChars)
		clipped++
	}
	if !m.ContentIsBlocks {
		if runeLenExceeds(m.RawText, capChars) {
			m.RawText = clipReplayText(m.RawText, capChars)
			clipped++
		}
		return m, clipped
	}
	next := make([]ai.ContentBlock, len(m.Content))
	changed := false
	for i, b := range m.Content {
		switch b.Type {
		case ai.ContentText:
			if runeLenExceeds(b.Text, capChars) {
				b.Text = clipReplayText(b.Text, capChars)
				changed = true
				clipped++
			}
		case ai.ContentToolCall:
			in := replayJSON(b.Arguments)
			if runeLenExceeds(in, capChars) {
				b.Arguments = map[string]any{"truncated": clipReplayText(in, capChars)}
				changed = true
				clipped++
			}
		case ai.ContentImage:
			if m.Role != ai.RoleToolResult {
				mime := b.MimeType
				if mime == "" {
					mime = "image"
				}
				b = ai.TextBlock("[" + mime + " attachment left out of this replay]")
				changed = true
				clipped++
			}
		}
		next[i] = b
	}
	if changed {
		m.Content = next
	}
	return m, clipped
}

func replayOmittedNote(count int) ai.Message {
	return ai.Message{
		Role:    ai.RoleUser,
		RawText: "[The " + strconv.Itoa(count) + " earliest messages of this conversation were left out to fit the context window.]",
	}
}

func lastUserIndex(messages []ai.Message) int {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == ai.RoleUser {
			return i
		}
	}
	return -1
}

// BoundReplayMessages keeps a transcript within maxBytes of flattened text.
// The latest user message is never touched. Older oversized parts are clipped
// first (partCharCap runes, 0 = ReplayPartCharCap); if that is not enough the
// oldest messages are left out at a user boundary and a note says how many.
// maxBytes <= 0 means no limit.
func BoundReplayMessages(messages []ai.Message, maxBytes, partCharCap int) ReplayResult {
	unchanged := ReplayResult{Messages: messages}
	if maxBytes <= 0 || len(messages) == 0 {
		return unchanged
	}
	total := func(list []ai.Message) int {
		n := 0
		for _, m := range list {
			n += replayEntryBytes(m)
		}
		return n
	}
	if total(messages) <= maxBytes {
		return unchanged
	}
	lastUser := lastUserIndex(messages)

	caps := replayClipCaps
	if partCharCap > 0 {
		caps = []int{partCharCap}
		for _, c := range replayClipCaps {
			if c < partCharCap {
				caps = append(caps, c)
			}
		}
	}

	var best ReplayResult
	for _, capChars := range caps {
		clippedParts := 0
		clipped := make([]ai.Message, len(messages))
		for i, m := range messages {
			if i == lastUser {
				clipped[i] = m
				continue
			}
			out, n := clipReplayMessage(m, capChars)
			clippedParts += n
			clipped[i] = out
		}
		if total(clipped) <= maxBytes {
			return ReplayResult{Messages: clipped, ClippedParts: clippedParts, Changed: true}
		}

		// Drop the oldest turns at a user boundary. Everything from the
		// latest user message on is fixed.
		fixedFrom := lastUser
		if fixedFrom < 0 {
			fixedFrom = len(clipped)
		}
		sizes := make([]int, len(clipped))
		fixed := 0
		for i, m := range clipped {
			sizes[i] = replayEntryBytes(m)
			if i >= fixedFrom {
				fixed += sizes[i]
			}
		}
		remaining := maxBytes - fixed - replayEntryBytes(replayOmittedNote(len(messages)))
		start, startAny, used := fixedFrom, fixedFrom, 0
		for i := fixedFrom - 1; i >= 0; i-- {
			used += sizes[i]
			if used > remaining {
				break
			}
			startAny = i
			if clipped[i].Role == ai.RoleUser {
				start = i
			}
		}
		if start == fixedFrom {
			// No user boundary fits: keep the newest messages that do.
			start = startAny
		}
		res := ReplayResult{Messages: clipped, ClippedParts: clippedParts, Changed: true}
		if start > 0 {
			out := make([]ai.Message, 0, len(clipped)-start+1)
			out = append(out, replayOmittedNote(start))
			out = append(out, clipped[start:]...)
			res = ReplayResult{Messages: out, OmittedMessages: start, ClippedParts: clippedParts, Changed: true}
		}
		best = res
		if total(res.Messages) <= maxBytes {
			return res
		}
	}
	// Nothing fits (the latest user prompt alone is over budget): the
	// tightest result still carries that prompt whole.
	return best
}

// trailingUserStart is the index where the trailing run of user messages
// begins, or len(messages) when the transcript does not end with one.
func trailingUserStart(messages []ai.Message) int {
	i := len(messages)
	for i > 0 && messages[i-1].Role == ai.RoleUser {
		i--
	}
	return i
}

func replayImageBlock(b ai.ContentBlock) map[string]any {
	mime := b.MimeType
	if mime == "" {
		mime = "image/png"
	}
	data := b.Data
	// A data: URL's header is not part of the base64 payload.
	if strings.HasPrefix(data, "data:") {
		if i := strings.IndexByte(data, ','); i >= 0 {
			data = data[i+1:]
		}
	}
	return map[string]any{"type": "image", "mimeType": mime, "data": data}
}

// BuildReplayPrompt flattens the messages an ACP session has not seen yet
// into prompt content blocks, within the replay byte budget.
//
// The trailing user message(s) become the prompt proper, with their text and
// image blocks as they are. Everything before them is conversation history:
// one text block that names each role, shows an assistant's tool calls as
// "[Tool Call: name(args)]" and each tool result under its tool's name, with
// image blocks kept beside it. The result is never empty.
func BuildReplayPrompt(messages []ai.Message, opts ReplayOptions) ReplayPrompt {
	maxBytes := opts.MaxBytes
	if maxBytes <= 0 {
		maxBytes = ReplayBudgetBytes(opts.SystemPrompt)
	}
	budget := maxBytes - replayFramingBytes
	if budget < 1 {
		budget = 1
	}
	bounded := BoundReplayMessages(messages, budget, opts.PartCharCap)
	msgs := bounded.Messages

	out := ReplayPrompt{OmittedMessages: bounded.OmittedMessages, ClippedParts: bounded.ClippedParts}
	addText := func(t string, counted bool) {
		if strings.TrimSpace(t) == "" {
			return
		}
		out.Blocks = append(out.Blocks, map[string]any{"type": "text", "text": t})
		if counted {
			out.TextBytes += len(t)
		}
	}
	addImage := func(b ai.ContentBlock) {
		if opts.SupportsImages {
			out.Blocks = append(out.Blocks, replayImageBlock(b))
		}
	}

	if opts.InlineSystem && strings.TrimSpace(opts.SystemPrompt) != "" {
		addText("<system_instructions>\n"+strings.TrimSpace(opts.SystemPrompt)+"\n</system_instructions>", false)
	}

	split := trailingUserStart(msgs)
	history, final := msgs[:split], msgs[split:]

	if len(history) > 0 {
		var hist strings.Builder
		var images []ai.ContentBlock
		hist.WriteString("<conversation_history>\n")
		for _, hm := range history {
			hist.WriteString(renderReplayEntry(hm))
			hist.WriteString("\n\n")
			for _, b := range hm.ContentBlocks() {
				if b.Type == ai.ContentImage {
					images = append(images, b)
				}
			}
		}
		hist.WriteString("</conversation_history>")
		addText(hist.String(), true)
		for _, b := range images {
			addImage(b)
		}
	}

	wroteFinal := false
	for _, fm := range final {
		for _, b := range fm.ContentBlocks() {
			switch b.Type {
			case ai.ContentText:
				if strings.TrimSpace(b.Text) != "" {
					addText(b.Text, true)
					wroteFinal = true
				}
			case ai.ContentImage:
				if opts.SupportsImages {
					addImage(b)
					wroteFinal = true
				} else {
					addText("(image omitted: ACP agent does not advertise image capability)", true)
					wroteFinal = true
				}
			}
		}
	}
	if !wroteFinal {
		// No new user turn (a transcript ending in tool results, or nothing
		// new at all): an empty prompt is never sent.
		addText(replayContinueText, true)
	}
	return out
}

// messageDigest identifies a message by what the agent would have seen of
// it: its role, text, tool-call ids and names, and tool-result linkage.
// Thinking, usage, timestamps and other bookkeeping are left out, so the
// same message hashes the same however the host has annotated it since.
func messageDigest(m ai.Message) string {
	h := sha256.New()
	write := func(tag, s string) {
		fmt.Fprintf(h, "%s:%d:", tag, len(s))
		h.Write([]byte(s))
		h.Write([]byte{0})
	}
	write("role", string(m.Role))
	if m.Role == ai.RoleToolResult {
		write("call", m.ToolCallID)
	}
	for _, b := range m.ContentBlocks() {
		switch b.Type {
		case ai.ContentText:
			write("text", b.Text)
		case ai.ContentToolCall:
			write("tool", b.ID+"\x00"+b.Name)
		case ai.ContentImage:
			head := b.Data
			if len(head) > 256 {
				head = head[:128] + head[len(head)-128:]
			}
			write("image", b.MimeType+"\x00"+strconv.Itoa(len(b.Data))+"\x00"+head)
		}
	}
	if m.Summary != "" {
		write("summary", m.Summary)
	}
	if m.Command != "" || m.Output != "" {
		write("shell", m.Command+"\x00"+m.Output)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func messageDigests(messages []ai.Message) []string {
	out := make([]string, len(messages))
	for i, m := range messages {
		out[i] = messageDigest(m)
	}
	return out
}

// prefixHash is the SHA-256 of a run of message digests ("" for none).
func prefixHash(digests []string) string {
	if len(digests) == 0 {
		return ""
	}
	h := sha256.New()
	for _, d := range digests {
		h.Write([]byte(d))
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// TranscriptPrefixHash is the SHA-256 prefix hash of messages (system
// messages excluded): two transcripts share a branch up to n messages exactly
// when the hashes of their first n messages are equal.
func TranscriptPrefixHash(messages []ai.Message) string {
	return prefixHash(messageDigests(nonSystemMessages(messages)))
}

func nonSystemMessages(messages []ai.Message) []ai.Message {
	out := make([]ai.Message, 0, len(messages))
	for _, m := range messages {
		if m.Role != ai.RoleSystem {
			out = append(out, m)
		}
	}
	return out
}

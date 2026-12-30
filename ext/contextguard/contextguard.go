// Package contextguard implements a standalone, zero-core-coupling Pi extension (`extensions.InlineExtension`)
// that keeps a long session inside its context window without a model call and without churning the
// provider's prompt (KV) cache.
//
// What it does:
//
//	(a) Old tool-output clearing. Between turns, tool results that are neither among the last 3 nor
//	    inside the newest quarter of the target window (at most 40,000 tokens) are replaced by a one-line
//	    note. The raw output is first saved to ArchiveDir/tool-<toolCallId>.txt and the note names that
//	    file and the toolCallId, so the model can read it back. Outputs under 600 characters are left
//	    alone, and nothing happens until one batch saves at least 8,000 tokens.
//	(b) Image offload. Once 16 or more images are inline, the oldest 8 are saved to ArchiveDir and their
//	    blocks replaced by a note naming the saved file.
//	(c) Active-work header. After a compaction, a deterministic 8-field `## Active work` header is
//	    prepended to the compaction summary (once), so the next turn knows what was being done.
//	(d) RunawayDetector, an exported detector for degenerated, endlessly repeating tool input.
//
// Why this is KV-cache safe: every change is recorded as an append-only `context_edit` session entry
// (SessionManager().AppendContextEdit) and applied deterministically to the outgoing context. An entry
// is edited at most once and edits are made in batches, so the prompt prefix changes only at a batch
// boundary and is byte-identical on every request in between. Tool schemas and the system prompt are
// never touched.
package contextguard

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/session"
)

const (
	ExtensionName = "contextguard"

	// KeepLastToolResults is how many of the newest tool results are never cleared.
	KeepLastToolResults = 3
	// ProtectWindowFraction of the target window, counted from the newest message, is never cleared.
	ProtectWindowFraction = 0.25
	// MaxProtectTokens caps the protected tail.
	MaxProtectTokens = 40_000
	// MinOutputChars is the size below which a tool output is not worth clearing.
	MinOutputChars = 600
	// MinBatchSavingsTokens is the least one clearing batch must save; smaller batches wait, so the
	// prompt prefix is not rewritten for little gain.
	MinBatchSavingsTokens = 8_000
	// ImageOffloadThreshold is the number of inline images at which a batch is offloaded.
	ImageOffloadThreshold = 16
	// ImageOffloadBatch is how many of the oldest images one batch offloads.
	ImageOffloadBatch = 8
	// DefaultTargetWindowTokens is used when neither Options.TargetWindowTokens nor the model's context
	// window is known.
	DefaultTargetWindowTokens = 200_000

	// ActiveWorkHeading opens the header prepended to compaction summaries.
	ActiveWorkHeading = "## Active work"
	// ActiveWorkEntryType is the custom session entry that stores the header of a compaction.
	ActiveWorkEntryType = "contextguard-active-work"

	// noteMarker starts every replacement note, and identifies the context edits made by this extension.
	noteMarker = "[contextguard]"

	charsPerToken      = 4
	imageTokenEstimate = 1200
)

// Options configures the `contextguard` extension.
type Options struct {
	// ArchiveDir is where cleared tool outputs and offloaded images are saved (relative paths resolve
	// against the session cwd). Default: "<session file without extension>.archive" next to the
	// session file, or os.TempDir()/pi-contextguard/<sessionId> for sessions that are not persisted.
	ArchiveDir string
	// TargetWindowTokens is the context size the guard works towards (default: the current model's
	// context window, else DefaultTargetWindowTokens).
	TargetWindowTokens int
	// DisableToolClearing, DisableImageOffload and DisableActiveWork switch off (a), (b) and (c).
	DisableToolClearing bool
	DisableImageOffload bool
	DisableActiveWork   bool
	// DescribeActiveWork may refine the header fields extracted from the branch before they are
	// rendered. It must be deterministic. Optional.
	DescribeActiveWork func(branch []session.Entry, extracted ActiveWork) ActiveWork
	// AbortOnRunaway aborts the current run when a RunawayDetector sees a tool call's streamed input
	// degenerate into an endless repetition. Off by default.
	AbortOnRunaway bool
	// OnRunaway is told about every detected runaway tool input (with or without AbortOnRunaway).
	OnRunaway func(hit RunawayHit)
	// OnReport is told what each maintenance pass changed. Optional.
	OnReport func(report Report)
}

// Report summarizes one maintenance pass.
type Report struct {
	ClearedToolResults int      // tool outputs replaced by a note
	SavedTokens        int      // estimated tokens those notes saved
	OffloadedImages    int      // images replaced by a note
	ArchiveDir         string   // where the raw content went
	Errors             []string // archive or session writes that failed (the affected entries were left as they were)
}

// EstimateTextTokens estimates the tokens of s (4 characters per token, rounded up).
func EstimateTextTokens(s string) int {
	return (len(s) + charsPerToken - 1) / charsPerToken
}

func estimateMessageTokens(m ai.Message) int {
	if !m.ContentIsBlocks {
		return EstimateTextTokens(m.RawText) + EstimateTextTokens(m.Summary)
	}
	total := EstimateTextTokens(m.Summary)
	for _, b := range m.Content {
		switch b.Type {
		case ai.ContentText:
			total += EstimateTextTokens(b.Text)
		case ai.ContentThinking:
			total += EstimateTextTokens(b.Thinking)
		case ai.ContentImage:
			total += imageTokenEstimate
		case ai.ContentToolCall:
			total += EstimateTextTokens(b.Name)
			if raw, err := json.Marshal(b.Arguments); err == nil {
				total += EstimateTextTokens(string(raw))
			}
		}
	}
	return total
}

func countImages(blocks []ai.ContentBlock) int {
	n := 0
	for _, b := range blocks {
		if b.Type == ai.ContentImage {
			n++
		}
	}
	return n
}

// safeFileID turns an id into a file name part: letters, digits, '-', '_' and '.' are kept.
func safeFileID(id string) string {
	var b strings.Builder
	for _, r := range id {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_', r == '.':
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	out := strings.Trim(b.String(), ".")
	if out == "" {
		return "unknown"
	}
	if len(out) > 120 {
		out = out[:120]
	}
	return out
}

// ToolArchivePath returns the file a cleared tool output is saved to.
func ToolArchivePath(archiveDir, toolCallID string) string {
	return filepath.Join(archiveDir, "tool-"+safeFileID(toolCallID)+".txt")
}

// ToolClearedNote is the text that replaces a cleared tool output.
func ToolClearedNote(toolName, toolCallID, archivePath string, chars int) string {
	if toolName == "" {
		toolName = "unknown"
	}
	return fmt.Sprintf("%s Old tool output cleared to save context (%d chars, tool %s, toolCallId %s). The full output is saved at %s: read that file if you need it again.",
		noteMarker, chars, toolName, toolCallID, archivePath)
}

// ImageOffloadedNote is the text that replaces an offloaded image block.
func ImageOffloadedNote(mimeType, archivePath string, bytes int) string {
	return fmt.Sprintf("%s Image offloaded to save context (%s, %d bytes). It is saved at %s: read that file if you need to see it again.",
		noteMarker, mimeType, bytes, archivePath)
}

func isGuardNote(blocks []ai.ContentBlock) bool {
	for _, b := range blocks {
		if b.Type == ai.ContentText && strings.HasPrefix(b.Text, noteMarker) {
			return true
		}
	}
	return false
}

var imageExtByMime = map[string]string{
	"image/png":  ".png",
	"image/jpeg": ".jpg",
	"image/gif":  ".gif",
	"image/webp": ".webp",
}

type guard struct {
	opts Options

	mu        sync.Mutex
	detectors map[int]*RunawayDetector // per content index of the streaming assistant message
	aborted   bool
}

// New creates the `contextguard` extension.
func New(opts Options) extensions.InlineExtension {
	g := &guard{opts: opts, detectors: make(map[int]*RunawayDetector)}
	return extensions.NewExtension(ExtensionName, func(pi extensions.API) error {
		pi.OnContext(func(ctx extensions.Context, ev extensions.ContextEvent) ([]ai.Message, error) {
			return ApplyRecordedEdits(ctx.SessionManager(), ev.Messages, !opts.DisableActiveWork), nil
		})
		pi.OnTurnEnd(func(ctx extensions.Context, _ extensions.TurnEndEvent) (*extensions.BoundaryResult, error) {
			g.maintain(ctx)
			return nil, nil
		})
		if !opts.DisableActiveWork {
			pi.OnSessionCompact(func(ctx extensions.Context, ev extensions.SessionCompactEvent) error {
				return g.recordActiveWork(ctx, ev.CompactionEntry)
			})
		}
		if opts.AbortOnRunaway || opts.OnRunaway != nil {
			pi.OnAgentStart(func(_ extensions.Context, _ extensions.AgentStartEvent) error {
				g.mu.Lock()
				g.aborted = false
				g.detectors = make(map[int]*RunawayDetector)
				g.mu.Unlock()
				return nil
			})
			pi.OnMessageUpdate(func(ctx extensions.Context, ev extensions.MessageUpdateEvent) error {
				g.watchToolInput(ctx, ev.AssistantMessageEvent)
				return nil
			})
		}
		return nil
	})
}

// --- applying recorded edits to the outgoing context ---

type userEdit struct {
	original    []ai.ContentBlock // content of the user message before the edit
	replacement []ai.ContentBlock
}

type recordedEdits struct {
	toolResults map[string][]ai.ContentBlock // toolCallId -> replacement content
	userByTime  map[int64][]userEdit         // user message timestamp -> edits of messages sent then
	header      string                       // active-work header of the branch's latest compaction
	summary     string                       // that compaction's summary, as stored
}

type activeWorkRecord struct {
	CompactionID string `json:"compactionId"`
	Header       string `json:"header"`
}

// loadRecordedEdits reads, from the session branch, the context edits this extension made and the
// active-work header of the latest compaction. The session is the only source of truth, so forks,
// tree navigation, reloads and resumed sessions need no extra bookkeeping.
func loadRecordedEdits(sm *session.Manager, withHeader bool) recordedEdits {
	out := recordedEdits{
		toolResults: make(map[string][]ai.ContentBlock),
		userByTime:  make(map[int64][]userEdit),
	}
	if sm == nil {
		return out
	}
	proj := sm.BuildProjection()
	edited := make(map[string]bool)
	for _, pe := range proj.Entries {
		if pe.SourceEntry.Type == session.EntryTypeContextEdit && pe.SourceEntry.Replacement != nil {
			edited[pe.SourceEntry.TargetID] = true
		}
	}
	for _, pe := range proj.Entries {
		src := pe.SourceEntry
		if src.Type != session.EntryTypeMessage || src.Message == nil || !edited[src.ID] || len(pe.Messages) == 0 {
			continue
		}
		blocks := pe.Messages[0].ContentBlocks()
		if !isGuardNote(blocks) {
			continue // an edit made by someone else: not ours to replay
		}
		switch src.Message.Role {
		case ai.RoleToolResult:
			if src.Message.ToolCallID != "" {
				out.toolResults[src.Message.ToolCallID] = blocks
			}
		case ai.RoleUser:
			ts := src.Message.Timestamp
			out.userByTime[ts] = append(out.userByTime[ts], userEdit{original: src.Message.ContentBlocks(), replacement: blocks})
		}
	}

	if withHeader {
		branch := sm.GetBranch("")
		compIdx := -1
		for i, e := range branch {
			if e.Type == session.EntryTypeCompaction {
				compIdx = i
			}
		}
		if compIdx >= 0 {
			comp := branch[compIdx]
			for _, e := range branch[compIdx+1:] {
				if e.Type != session.EntryTypeCustom || e.CustomType != ActiveWorkEntryType || e.Data == nil {
					continue
				}
				raw, err := json.Marshal(e.Data)
				if err != nil {
					continue
				}
				var rec activeWorkRecord
				if json.Unmarshal(raw, &rec) != nil || rec.CompactionID != comp.ID || rec.Header == "" {
					continue
				}
				out.header = rec.Header
				out.summary = comp.Summary
				break
			}
		}
	}
	return out
}

// ApplyRecordedEdits returns messages with the context edits this extension recorded on the current
// branch of sm applied (and, with activeWork, the active-work header prepended to the compaction
// summary), or nil when nothing changes. It is what the extension's `context` hook runs before every
// request: the live transcript of a running agent still holds the original content of entries edited
// during the run, and replaying the edits makes every request match the session projection. The
// result depends only on the session and the messages, so it is the same on every request.
func ApplyRecordedEdits(sm *session.Manager, messages []ai.Message, activeWork bool) []ai.Message {
	rec := loadRecordedEdits(sm, activeWork)
	if len(rec.toolResults) == 0 && len(rec.userByTime) == 0 && rec.header == "" {
		return nil
	}
	var out []ai.Message
	set := func(i int, m ai.Message) {
		if out == nil {
			out = make([]ai.Message, len(messages))
			copy(out, messages)
		}
		out[i] = m
	}
	for i, m := range messages {
		switch m.Role {
		case ai.RoleToolResult:
			repl, ok := rec.toolResults[m.ToolCallID]
			if !ok || m.ToolCallID == "" || blocksEqual(m.ContentBlocks(), repl) {
				continue
			}
			cp := m.Clone()
			cp.Content = cloneBlocks(repl)
			cp.ContentIsBlocks = true
			cp.RawText = ""
			set(i, cp)
		case ai.RoleUser:
			live := m.ContentBlocks()
			if countImages(live) == 0 {
				continue
			}
			for _, ue := range rec.userByTime[m.Timestamp] {
				if !blocksEqual(live, ue.original) {
					continue
				}
				cp := m.Clone()
				cp.Content = cloneBlocks(ue.replacement)
				cp.ContentIsBlocks = true
				cp.RawText = ""
				set(i, cp)
				break
			}
		case ai.RoleCompactionSummary:
			if rec.header == "" || m.Summary != rec.summary {
				continue
			}
			cp := m.Clone()
			cp.Summary = PrependActiveWork(m.Summary, rec.header)
			if cp.Summary != m.Summary {
				set(i, cp)
			}
		}
	}
	return out
}

func cloneBlocks(blocks []ai.ContentBlock) []ai.ContentBlock {
	out := make([]ai.ContentBlock, len(blocks))
	copy(out, blocks)
	return out
}

func blocksEqual(a, b []ai.ContentBlock) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Type != b[i].Type || a[i].Text != b[i].Text || a[i].Data != b[i].Data || a[i].MimeType != b[i].MimeType {
			return false
		}
	}
	return true
}

// --- maintenance between turns ---

func (g *guard) archiveDir(ctx extensions.Context, sm *session.Manager) string {
	if dir := strings.TrimSpace(g.opts.ArchiveDir); dir != "" {
		if !filepath.IsAbs(dir) {
			if cwd := ctx.Cwd(); cwd != "" {
				dir = filepath.Join(cwd, dir)
			}
		}
		return dir
	}
	if file := sm.SessionFile(); file != "" {
		return strings.TrimSuffix(file, filepath.Ext(file)) + ".archive"
	}
	return filepath.Join(os.TempDir(), "pi-contextguard", safeFileID(sm.SessionID()))
}

func (g *guard) targetWindow(ctx extensions.Context) int {
	if g.opts.TargetWindowTokens > 0 {
		return g.opts.TargetWindowTokens
	}
	if m := ctx.Model(); m != nil && m.ContextWindow > 0 {
		return m.ContextWindow
	}
	return DefaultTargetWindowTokens
}

func (g *guard) maintain(ctx extensions.Context) {
	sm := ctx.SessionManager()
	if sm == nil {
		return
	}
	dir := g.archiveDir(ctx, sm)
	report := Report{ArchiveDir: dir}
	if !g.opts.DisableToolClearing {
		ClearOldToolOutputs(sm, dir, g.targetWindow(ctx), &report)
	}
	if !g.opts.DisableImageOffload {
		OffloadOldImages(sm, dir, &report)
	}
	if g.opts.OnReport != nil && (report.ClearedToolResults > 0 || report.OffloadedImages > 0 || len(report.Errors) > 0) {
		g.opts.OnReport(report)
	}
}

// ProtectedTailTokens returns how many of the newest tokens are never cleared for a target window.
func ProtectedTailTokens(targetWindowTokens int) int {
	if targetWindowTokens <= 0 {
		targetWindowTokens = DefaultTargetWindowTokens
	}
	protect := int(float64(targetWindowTokens) * ProtectWindowFraction)
	if protect > MaxProtectTokens {
		protect = MaxProtectTokens
	}
	return protect
}

func writeArchiveFile(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o600)
}

func editedTargets(proj session.Projection) map[string]bool {
	edited := make(map[string]bool)
	for _, pe := range proj.Entries {
		if pe.SourceEntry.Type == session.EntryTypeContextEdit {
			edited[pe.SourceEntry.TargetID] = true
		}
	}
	return edited
}

// ClearOldToolOutputs runs one clearing pass over the current branch of sm and adds what it did to
// report (which may be nil).
//
// A tool result is a candidate when it is not among the KeepLastToolResults newest, lies outside the
// protected tail (ProtectedTailTokens of targetWindowTokens, counted from the newest message), holds
// at least MinOutputChars characters of text and no image, and has no context edit yet. Entries that
// were already edited are never touched again, so everything before the newest edit stays
// byte-identical. The pass does nothing unless the candidates together save MinBatchSavingsTokens.
// For each candidate the raw output is written to ToolArchivePath first; only when that succeeded is
// the entry replaced, through AppendContextEdit, by ToolClearedNote.
func ClearOldToolOutputs(sm *session.Manager, archiveDir string, targetWindowTokens int, report *Report) {
	if report == nil {
		report = &Report{}
	}
	proj := sm.BuildProjection()
	edited := editedTargets(proj)
	protect := ProtectedTailTokens(targetWindowTokens)

	type candidate struct {
		entryID    string
		toolCallID string
		note       string
		path       string
		text       string
		savings    int
	}
	var candidates []candidate
	tailTokens := 0
	toolResultsSeen := 0
	total := 0
	for i := len(proj.Entries) - 1; i >= 0; i-- {
		pe := proj.Entries[i]
		entryTokens := 0
		for _, m := range pe.Messages {
			entryTokens += estimateMessageTokens(m)
		}
		inTail := tailTokens < protect
		tailTokens += entryTokens

		src := pe.SourceEntry
		if src.Type != session.EntryTypeMessage || src.Message == nil || src.Message.Role != ai.RoleToolResult {
			continue
		}
		toolResultsSeen++
		if toolResultsSeen <= KeepLastToolResults || inTail || edited[src.ID] || len(pe.Messages) == 0 {
			continue
		}
		msg := pe.Messages[0]
		if countImages(msg.ContentBlocks()) > 0 {
			continue
		}
		text := msg.TextContent()
		chars := utf8.RuneCountInString(text)
		if chars < MinOutputChars {
			continue
		}
		id := src.Message.ToolCallID
		if id == "" {
			id = src.ID
		}
		path := ToolArchivePath(archiveDir, id)
		note := ToolClearedNote(src.Message.ToolName, id, path, chars)
		savings := EstimateTextTokens(text) - EstimateTextTokens(note)
		if savings <= 0 {
			continue
		}
		candidates = append(candidates, candidate{entryID: src.ID, toolCallID: id, note: note, path: path, text: text, savings: savings})
		total += savings
	}
	if total < MinBatchSavingsTokens {
		return
	}

	// Oldest first, so the session records the edits in transcript order.
	for i := len(candidates) - 1; i >= 0; i-- {
		c := candidates[i]
		if err := writeArchiveFile(c.path, []byte(c.text)); err != nil {
			report.Errors = append(report.Errors, fmt.Sprintf("archive %s: %v", c.path, err))
			continue
		}
		raw, err := json.Marshal(c.note)
		if err != nil {
			continue
		}
		if _, err := sm.AppendContextEdit(c.entryID, &session.ContextReplacement{Content: raw}); err != nil {
			report.Errors = append(report.Errors, fmt.Sprintf("context edit for %s: %v", c.toolCallID, err))
			return
		}
		report.ClearedToolResults++
		report.SavedTokens += c.savings
	}
}

// OffloadOldImages runs one image offload pass over the current branch of sm and adds what it did to
// report (which may be nil).
//
// When ImageOffloadThreshold or more images are inline in the projected context, the oldest user
// messages and tool results that hold images are rewritten, oldest first, until ImageOffloadBatch
// images are offloaded: each image is saved to archiveDir and its block replaced by
// ImageOffloadedNote. All images of a touched entry go together, so an entry is edited only once;
// entries that already carry a context edit are skipped.
func OffloadOldImages(sm *session.Manager, archiveDir string, report *Report) {
	if report == nil {
		report = &Report{}
	}
	proj := sm.BuildProjection()
	inline := 0
	for _, m := range proj.Messages {
		inline += countImages(m.ContentBlocks())
	}
	if inline < ImageOffloadThreshold {
		return
	}
	edited := editedTargets(proj)
	offloaded := 0
	for _, pe := range proj.Entries {
		if offloaded >= ImageOffloadBatch {
			break
		}
		src := pe.SourceEntry
		if src.Type != session.EntryTypeMessage || src.Message == nil || edited[src.ID] || len(pe.Messages) == 0 {
			continue
		}
		if src.Message.Role != ai.RoleUser && src.Message.Role != ai.RoleToolResult {
			continue
		}
		blocks := pe.Messages[0].ContentBlocks()
		if countImages(blocks) == 0 {
			continue
		}
		replaced := make([]ai.ContentBlock, 0, len(blocks))
		moved := 0
		imageNo := 0
		for _, b := range blocks {
			if b.Type != ai.ContentImage {
				replaced = append(replaced, b)
				continue
			}
			imageNo++
			data, err := base64.StdEncoding.DecodeString(b.Data)
			if err != nil {
				replaced = append(replaced, b) // not decodable: keep it inline rather than lose it
				continue
			}
			ext := imageExtByMime[b.MimeType]
			if ext == "" {
				ext = ".bin"
			}
			path := filepath.Join(archiveDir, fmt.Sprintf("image-%s-%d%s", safeFileID(src.ID), imageNo, ext))
			if err := writeArchiveFile(path, data); err != nil {
				report.Errors = append(report.Errors, fmt.Sprintf("archive %s: %v", path, err))
				replaced = append(replaced, b)
				continue
			}
			replaced = append(replaced, ai.TextBlock(ImageOffloadedNote(b.MimeType, path, len(data))))
			moved++
		}
		if moved == 0 {
			continue
		}
		raw, err := json.Marshal(replaced)
		if err != nil {
			continue
		}
		if _, err := sm.AppendContextEdit(src.ID, &session.ContextReplacement{Content: raw}); err != nil {
			report.Errors = append(report.Errors, fmt.Sprintf("context edit for %s: %v", src.ID, err))
			return
		}
		offloaded += moved
		report.OffloadedImages += moved
	}
}

// --- active-work header ---

// ActiveWork holds the eight fields of the `## Active work` header.
type ActiveWork struct {
	OriginalRequest string // what the user first asked for
	Done            string // what has been completed
	InProgress      string // what is being worked on now
	NotDone         string // what failed or is still open
	Promised        string // what the assistant said it would do and has not done yet
	WaitingOn       string // what the work is blocked on
	FirstNextAction string // the first thing to do when work resumes
	HardFacts       string // facts that must survive: cwd, files touched
}

const (
	activeWorkNone     = "(none)"
	activeWorkMaxRunes = 320
)

// oneLine collapses whitespace and truncates s, so every header field is one bounded line.
func oneLine(s string, maxRunes int) string {
	s = strings.Join(strings.Fields(s), " ")
	if maxRunes > 0 && utf8.RuneCountInString(s) > maxRunes {
		r := []rune(s)
		s = string(r[:maxRunes-1]) + "…"
	}
	return s
}

// Render formats the header. archivePath, when set, is added as a ninth line.
func (a ActiveWork) Render(archivePath string) string {
	field := func(v string) string {
		if v = oneLine(v, activeWorkMaxRunes); v == "" {
			return activeWorkNone
		}
		return v
	}
	lines := []string{
		ActiveWorkHeading,
		"- Original request: " + field(a.OriginalRequest),
		"- Done: " + field(a.Done),
		"- In progress: " + field(a.InProgress),
		"- Not done: " + field(a.NotDone),
		"- Promised not yet delivered: " + field(a.Promised),
		"- Waiting on: " + field(a.WaitingOn),
		"- First next action: " + field(a.FirstNextAction),
		"- Hard facts: " + field(a.HardFacts),
	}
	if archivePath = strings.TrimSpace(archivePath); archivePath != "" {
		lines = append(lines, "- Archive path: "+archivePath)
	}
	return strings.Join(lines, "\n")
}

// PrependActiveWork puts header in front of a compaction summary. It is idempotent: a summary that
// already starts with ActiveWorkHeading is returned unchanged.
func PrependActiveWork(summary, header string) string {
	if header == "" || strings.HasPrefix(strings.TrimLeft(summary, " \t\r\n"), ActiveWorkHeading) {
		return summary
	}
	return header + "\n\n" + summary
}

var promiseMarkers = []string{"i will ", "i'll ", "i\u2019ll ", "next, ", "next i ", "todo", "i am going to ", "i'm going to ", "我会", "我将", "接下来", "稍后"}

func splitSentences(s string) []string {
	var out []string
	var cur strings.Builder
	flush := func() {
		if t := strings.TrimSpace(cur.String()); t != "" {
			out = append(out, t)
		}
		cur.Reset()
	}
	for _, r := range s {
		if r == '\n' {
			flush()
			continue
		}
		cur.WriteRune(r)
		switch r {
		case '.', '!', '?', '。', '！', '？':
			flush()
		}
	}
	flush()
	return out
}

func pathArg(args map[string]any) string {
	for _, key := range []string{"path", "file_path", "filePath", "file"} {
		if p, ok := args[key].(string); ok && strings.TrimSpace(p) != "" {
			return strings.TrimSpace(p)
		}
	}
	return ""
}

func appendUnique(list []string, v string) []string {
	for _, have := range list {
		if have == v {
			return list
		}
	}
	return append(list, v)
}

func joinLimited(items []string, limit int) string {
	if len(items) <= limit {
		return strings.Join(items, ", ")
	}
	return strings.Join(items[:limit], ", ") + fmt.Sprintf(" (+%d more)", len(items)-limit)
}

func describeCall(call ai.ContentBlock) string {
	desc := call.Name
	if p := pathArg(call.Arguments); p != "" {
		return desc + " " + p
	}
	if cmd, ok := call.Arguments["command"].(string); ok && cmd != "" {
		return desc + " `" + oneLine(cmd, 80) + "`"
	}
	return desc
}

var writingTools = map[string]bool{"edit": true, "write": true, "hashline_edit": true}

// ExtractActiveWork derives the header fields from a session branch (root to leaf) without a model
// call: the same branch always yields the same fields. cwd, when set, is recorded as a hard fact.
func ExtractActiveWork(branch []session.Entry, cwd string) ActiveWork {
	var (
		firstUser, lastUser string
		lastUserIdx         = -1
		msgs                []ai.Message
	)
	for _, e := range branch {
		if e.Type != session.EntryTypeMessage || e.Message == nil {
			continue
		}
		m := *e.Message
		if m.Role == ai.RoleUser {
			if text := strings.TrimSpace(m.TextContent()); text != "" {
				if firstUser == "" {
					firstUser = text
				}
				lastUser = text
				lastUserIdx = len(msgs)
			}
		}
		msgs = append(msgs, m)
	}

	calls := make(map[string]ai.ContentBlock) // toolCallId -> call
	callAt := make(map[string]int)            // toolCallId -> index of the assistant message that made it
	var callOrder []string
	results := make(map[string]ai.Message) // toolCallId -> result
	var modified, read []string
	okByTool := make(map[string]int)
	okTotal := 0
	for i, m := range msgs {
		switch m.Role {
		case ai.RoleAssistant:
			for _, c := range m.ToolCalls() {
				if _, dup := calls[c.ID]; !dup {
					callOrder = append(callOrder, c.ID)
				}
				calls[c.ID] = c
				callAt[c.ID] = i
			}
		case ai.RoleToolResult:
			results[m.ToolCallID] = m
			if m.IsError {
				continue
			}
			okTotal++
			okByTool[m.ToolName]++
			if c, ok := calls[m.ToolCallID]; ok {
				if p := pathArg(c.Arguments); p != "" {
					if writingTools[c.Name] {
						modified = appendUnique(modified, p)
					} else if c.Name == "read" || c.Name == "hashline_read" {
						read = appendUnique(read, p)
					}
				}
			}
		}
	}

	var aw ActiveWork
	aw.OriginalRequest = firstUser

	if okTotal > 0 {
		names := make([]string, 0, len(okByTool))
		for name := range okByTool {
			names = append(names, name)
		}
		sort.Slice(names, func(i, j int) bool {
			if okByTool[names[i]] != okByTool[names[j]] {
				return okByTool[names[i]] > okByTool[names[j]]
			}
			return names[i] < names[j]
		})
		parts := make([]string, 0, len(names))
		for _, name := range names {
			label := name
			if label == "" {
				label = "tool"
			}
			parts = append(parts, fmt.Sprintf("%s×%d", label, okByTool[name]))
		}
		aw.Done = fmt.Sprintf("%d tool calls succeeded (%s)", okTotal, joinLimited(parts, 6))
		if len(modified) > 0 {
			aw.Done += "; files modified: " + joinLimited(modified, 8)
		}
	}

	if lastUser != "" && lastUser != firstUser {
		aw.InProgress = "latest user request: " + lastUser
	} else if firstUser != "" {
		aw.InProgress = "the original request"
	}

	// Everything below looks at the work since the latest user message.
	var failures, pending []string
	lastAssistant := -1
	for i := lastUserIdx + 1; i < len(msgs); i++ {
		if msgs[i].Role == ai.RoleAssistant {
			lastAssistant = i
		}
	}
	failedLatest := make(map[string]string) // call description -> latest outcome ("" when it later succeeded)
	var failedOrder []string
	for _, id := range callOrder {
		if callAt[id] <= lastUserIdx {
			continue // an earlier request's call: not part of the current work
		}
		c := calls[id]
		res, done := results[id]
		desc := describeCall(c)
		if !done {
			pending = appendUnique(pending, desc)
			continue
		}
		if _, seen := failedLatest[desc]; !seen {
			failedOrder = append(failedOrder, desc)
		}
		if res.IsError {
			failedLatest[desc] = oneLine(firstLine(res.TextContent()), 100)
			if failedLatest[desc] == "" {
				failedLatest[desc] = "failed"
			}
		} else {
			failedLatest[desc] = ""
		}
	}
	for _, desc := range failedOrder {
		if why := failedLatest[desc]; why != "" {
			failures = append(failures, desc+": "+why)
		}
	}
	if len(failures) > 3 {
		failures = failures[len(failures)-3:]
	}
	aw.NotDone = strings.Join(failures, "; ")

	lastText := ""
	lastHasCalls := false
	if lastAssistant >= 0 {
		lastText = strings.TrimSpace(msgs[lastAssistant].TextContent())
		lastHasCalls = len(msgs[lastAssistant].ToolCalls()) > 0
	}
	var promised []string
	for _, sentence := range splitSentences(lastText) {
		lower := strings.ToLower(sentence) + " "
		for _, marker := range promiseMarkers {
			if strings.Contains(lower, marker) {
				promised = append(promised, sentence)
				break
			}
		}
		if len(promised) == 2 {
			break
		}
	}
	aw.Promised = strings.Join(promised, " ")

	question := ""
	if !lastHasCalls {
		if sentences := splitSentences(lastText); len(sentences) > 0 {
			last := sentences[len(sentences)-1]
			if strings.HasSuffix(last, "?") || strings.HasSuffix(last, "？") {
				question = last
			}
		}
	}
	switch {
	case len(pending) > 0:
		aw.WaitingOn = "results of unfinished tool calls: " + joinLimited(pending, 4)
	case question != "":
		aw.WaitingOn = "the user's answer to: " + question
	}

	switch {
	case len(pending) > 0:
		aw.FirstNextAction = "re-issue " + pending[0] + " (it has no result)"
	case len(failures) > 0:
		aw.FirstNextAction = "fix or retry " + failures[len(failures)-1]
	case question != "":
		aw.FirstNextAction = "wait for the user's answer, then continue"
	case lastUser != "":
		aw.FirstNextAction = "continue with: " + oneLine(lastUser, 160)
	}

	var facts []string
	if cwd != "" {
		facts = append(facts, "cwd "+cwd)
	}
	if len(modified) > 0 {
		facts = append(facts, "files modified: "+joinLimited(modified, 8))
	}
	if len(read) > 0 {
		facts = append(facts, "files read: "+joinLimited(read, 8))
	}
	aw.HardFacts = strings.Join(facts, "; ")
	return aw
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if nl := strings.IndexByte(s, '\n'); nl >= 0 {
		return s[:nl]
	}
	return s
}

// recordActiveWork stores the header of a new compaction as a custom session entry. The compaction
// entry itself is append-only and stays as the model wrote it; ApplyRecordedEdits prepends the header to
// the summary on the way out, once.
func (g *guard) recordActiveWork(ctx extensions.Context, comp session.Entry) error {
	sm := ctx.SessionManager()
	if sm == nil || comp.ID == "" {
		return nil
	}
	if strings.HasPrefix(strings.TrimLeft(comp.Summary, " \t\r\n"), ActiveWorkHeading) {
		return nil
	}
	branch := sm.GetBranch(comp.ID)
	if n := len(branch); n > 0 && branch[n-1].ID == comp.ID {
		branch = branch[:n-1]
	}
	aw := ExtractActiveWork(branch, ctx.Cwd())
	if g.opts.DescribeActiveWork != nil {
		aw = g.opts.DescribeActiveWork(branch, aw)
	}
	archive := ""
	if strings.TrimSpace(g.opts.ArchiveDir) != "" {
		archive = g.archiveDir(ctx, sm)
	}
	_, err := sm.AppendCustomEntry(ActiveWorkEntryType, activeWorkRecord{CompactionID: comp.ID, Header: aw.Render(archive)})
	return err
}

// --- runaway tool-input detection ---

const (
	// RunawayWindowBytes is how much of the newest input a RunawayDetector keeps (16 KB).
	RunawayWindowBytes = 16 * 1024
	// RunawayMaxPeriod is the longest repeating unit, in runes, that is looked for.
	RunawayMaxPeriod = 256
	// RunawayCheckInterval is how many runes are fed between two checks.
	RunawayCheckInterval = 1024
	// RunawayMinRepeats and RunawayMinSpan are what the tail of the window must reach to count as a
	// runaway: the unit repeated at least RunawayMinRepeats times over at least RunawayMinSpan runes.
	RunawayMinRepeats = 16
	RunawayMinSpan    = 4096
)

// RunawayHit describes a detected repetition.
type RunawayHit struct {
	Period  int    // length of the repeating unit in runes (1..RunawayMaxPeriod)
	Repeats int    // how many times the unit repeats at the end of the input
	Unit    string // the repeating unit
}

// String describes the hit for a log line or an error message.
func (h RunawayHit) String() string {
	return fmt.Sprintf("input repeats %s %d times (period %d)", ReadableUnit(h.Unit), h.Repeats, h.Period)
}

// ReadableUnit renders a repeating unit for people: quoted, with whitespace and control characters
// escaped, and cut to 60 runes.
func ReadableUnit(unit string) string {
	const maxRunes = 60
	var b strings.Builder
	n := 0
	truncated := false
	for _, r := range unit {
		if n >= maxRunes {
			truncated = true
			break
		}
		n++
		switch {
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case r == '"':
			b.WriteString(`\"`)
		case r == '\\':
			b.WriteString(`\\`)
		case unicode.IsControl(r) || r == utf8.RuneError:
			fmt.Fprintf(&b, `\u%04x`, r)
		default:
			b.WriteRune(r)
		}
	}
	if truncated {
		b.WriteString("…")
	}
	return `"` + b.String() + `"`
}

// RunawayDetector watches a stream of text (the arguments of a tool call as they are generated) for
// degeneration into an endless loop. It keeps the newest RunawayWindowBytes of input and, every
// RunawayCheckInterval runes, looks for the shortest unit of 1 to RunawayMaxPeriod runes that the tail
// of the window repeats. A zero RunawayDetector is ready to use; it is not safe for concurrent use.
type RunawayDetector struct {
	window  []rune
	size    int // bytes held in window
	pending int // runes fed since the last check
	hit     *RunawayHit
}

// NewRunawayDetector returns an empty detector.
func NewRunawayDetector() *RunawayDetector { return &RunawayDetector{} }

// Reset forgets all input and any hit.
func (d *RunawayDetector) Reset() { *d = RunawayDetector{} }

// Hit returns the detected repetition, or nil.
func (d *RunawayDetector) Hit() *RunawayHit { return d.hit }

// Feed adds delta to the stream and returns a hit once a runaway repetition is detected. After a
// hit, the same hit is returned until Reset.
func (d *RunawayDetector) Feed(delta string) *RunawayHit {
	if d.hit != nil {
		return d.hit
	}
	for _, r := range delta {
		d.window = append(d.window, r)
		d.size += utf8.RuneLen(r)
		d.pending++
		if d.pending >= RunawayCheckInterval {
			d.pending = 0
			d.trim()
			if hit := d.Check(); hit != nil {
				return hit
			}
		}
	}
	d.trim()
	return nil
}

// trim drops the oldest runes until the window fits RunawayWindowBytes.
func (d *RunawayDetector) trim() {
	drop := 0
	for d.size > RunawayWindowBytes && drop < len(d.window) {
		d.size -= utf8.RuneLen(d.window[drop])
		drop++
	}
	if drop > 0 {
		d.window = append(d.window[:0], d.window[drop:]...)
	}
}

// Check looks for a repetition now, without waiting for the next check interval.
func (d *RunawayDetector) Check() *RunawayHit {
	if d.hit != nil {
		return d.hit
	}
	w := d.window
	n := len(w)
	if n < RunawayMinSpan {
		return nil
	}
	for period := 1; period <= RunawayMaxPeriod && period < n; period++ {
		// span counts the trailing runes that repeat with this period, the first unit included.
		span := period
		for i := n - 1; i >= period && w[i] == w[i-period]; i-- {
			span++
		}
		if span >= RunawayMinSpan && span/period >= RunawayMinRepeats {
			d.hit = &RunawayHit{Period: period, Repeats: span / period, Unit: string(w[n-period:])}
			return d.hit
		}
	}
	return nil
}

func (g *guard) watchToolInput(ctx extensions.Context, ev *ai.AssistantMessageEvent) {
	if ev == nil {
		return
	}
	var hit *RunawayHit
	g.mu.Lock()
	switch ev.Type {
	case ai.AssistantEventStart:
		g.detectors = make(map[int]*RunawayDetector)
	case ai.AssistantEventToolCallStart:
		g.detectors[ev.ContentIndex] = NewRunawayDetector()
	case ai.AssistantEventToolCallDelta:
		det := g.detectors[ev.ContentIndex]
		if det == nil {
			det = NewRunawayDetector()
			g.detectors[ev.ContentIndex] = det
		}
		if det.Hit() == nil && !g.aborted {
			if hit = det.Feed(ev.Delta); hit != nil && g.opts.AbortOnRunaway {
				g.aborted = true
			}
		}
	case ai.AssistantEventToolCallEnd:
		delete(g.detectors, ev.ContentIndex)
	}
	g.mu.Unlock()
	if hit == nil {
		return
	}
	if g.opts.OnRunaway != nil {
		g.opts.OnRunaway(*hit)
	}
	if g.opts.AbortOnRunaway {
		if ctx.HasUI() {
			ctx.UI().Notify("contextguard: aborted a runaway tool call, its "+hit.String(), "warning")
		}
		ctx.Abort()
	}
}

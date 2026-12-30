package contextguard_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"pi-go/ext/contextguard"
	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
)

// transcript builds a session branch and keeps the messages as a running agent would hold them.
type transcript struct {
	t    *testing.T
	sm   *session.Manager
	live []ai.Message
	ts   int64
}

func newTranscript(t *testing.T) *transcript {
	return &transcript{t: t, sm: session.InMemory(t.TempDir(), nil), ts: 1_700_000_000_000}
}

func (tr *transcript) add(m ai.Message) {
	tr.t.Helper()
	tr.ts++
	m.Timestamp = tr.ts
	if _, err := tr.sm.AppendMessage(m); err != nil {
		tr.t.Fatal(err)
	}
	tr.live = append(tr.live, m)
}

func (tr *transcript) user(text string) {
	tr.add(ai.Message{Role: ai.RoleUser, RawText: text})
}

func (tr *transcript) assistantText(text string) {
	tr.add(ai.Message{Role: ai.RoleAssistant, Content: []ai.ContentBlock{ai.TextBlock(text)}, ContentIsBlocks: true, StopReason: ai.StopComplete})
}

// toolRound appends an assistant tool call and its result.
func (tr *transcript) toolRound(id, tool string, args map[string]any, output string, isError bool) {
	tr.add(ai.Message{Role: ai.RoleAssistant, Content: []ai.ContentBlock{ai.ToolCallBlock(id, tool, args)}, ContentIsBlocks: true, StopReason: ai.StopToolUse})
	tr.add(ai.Message{Role: ai.RoleToolResult, ToolCallID: id, ToolName: tool, Content: []ai.ContentBlock{ai.TextBlock(output)}, ContentIsBlocks: true, IsError: isError})
}

func (tr *transcript) contextEdits() int {
	n := 0
	for _, e := range tr.sm.Entries() {
		if e.Type == session.EntryTypeContextEdit {
			n++
		}
	}
	return n
}

// projected returns the text of the projected tool result of a tool call.
func (tr *transcript) projected(toolCallID string) string {
	tr.t.Helper()
	for _, m := range tr.sm.BuildProjection().Messages {
		if m.Role == ai.RoleToolResult && m.ToolCallID == toolCallID {
			return m.TextContent()
		}
	}
	tr.t.Fatalf("no projected tool result for %s", toolCallID)
	return ""
}

func bigOutput(n int) string {
	return fmt.Sprintf("output %d\n", n) + strings.Repeat("x", 8000)
}

func TestClearOldToolOutputsBatchesArchivesAndKeepsThePrefixStable(t *testing.T) {
	tr := newTranscript(t)
	archive := filepath.Join(t.TempDir(), "archive")
	const window = 20_000 // protects the newest 5,000 tokens: with 2,000-token outputs, the last 3

	tr.user("run the suite")
	tr.toolRound("call_small", "bash", map[string]any{"command": "true"}, "tiny output", false)
	for i := 1; i <= 7; i++ {
		tr.toolRound(fmt.Sprintf("call_%d", i), "bash", map[string]any{"command": "make"}, bigOutput(i), false)
	}

	// 4 clearable outputs save about 7,700 tokens: under the 8,000-token batch minimum, nothing happens.
	var report contextguard.Report
	contextguard.ClearOldToolOutputs(tr.sm, archive, window, &report)
	if report.ClearedToolResults != 0 || tr.contextEdits() != 0 {
		t.Fatalf("a batch below the minimum savings must not be applied: %+v", report)
	}
	if out := contextguard.ApplyRecordedEdits(tr.sm, tr.live, true); out != nil {
		t.Fatalf("nothing recorded, yet the context was changed")
	}

	// One more output makes 5 clearable ones (about 9,600 tokens): the batch is applied.
	tr.toolRound("call_8", "bash", map[string]any{"command": "make"}, bigOutput(8), false)
	contextguard.ClearOldToolOutputs(tr.sm, archive, window, &report)
	if report.ClearedToolResults != 5 || report.SavedTokens < contextguard.MinBatchSavingsTokens || len(report.Errors) != 0 {
		t.Fatalf("expected 5 cleared outputs saving at least %d tokens: %+v", contextguard.MinBatchSavingsTokens, report)
	}
	for i := 1; i <= 8; i++ {
		id := fmt.Sprintf("call_%d", i)
		got := tr.projected(id)
		path := contextguard.ToolArchivePath(archive, id)
		if i > 5 {
			if got != bigOutput(i) {
				t.Errorf("%s is among the last %d tool results and must be kept", id, contextguard.KeepLastToolResults)
			}
			if _, err := os.Stat(path); err == nil {
				t.Errorf("%s was archived although it was kept", id)
			}
			continue
		}
		raw, err := os.ReadFile(path)
		if err != nil || string(raw) != bigOutput(i) {
			t.Errorf("%s: raw output not archived at %s (err=%v)", id, path, err)
		}
		if !strings.HasPrefix(got, "[contextguard]") || !strings.Contains(got, path) || !strings.Contains(got, "toolCallId "+id) {
			t.Errorf("%s: recovery note must name the archive file and the toolCallId, got %q", id, got)
		}
		if filepath.Base(path) != "tool-"+id+".txt" {
			t.Errorf("archive file name = %q", filepath.Base(path))
		}
	}
	if got := tr.projected("call_small"); got != "tiny output" {
		t.Errorf("an output under %d chars must be left alone, got %q", contextguard.MinOutputChars, got)
	}

	// The live messages of a running agent still hold the raw outputs: replaying the edits makes
	// them equal to the session projection, and replaying again changes nothing.
	replayed := contextguard.ApplyRecordedEdits(tr.sm, tr.live, true)
	if replayed == nil {
		t.Fatal("recorded edits were not applied to the live context")
	}
	proj := tr.sm.BuildProjection().Messages
	if len(proj) != len(replayed) {
		t.Fatalf("projection has %d messages, live context %d", len(proj), len(replayed))
	}
	for i := range proj {
		if proj[i].Role != replayed[i].Role || proj[i].TextContent() != replayed[i].TextContent() {
			t.Errorf("message %d differs between the projection and the replayed live context", i)
		}
	}
	if tr.live[4].TextContent() != bigOutput(1) {
		t.Errorf("ApplyRecordedEdits must not modify its input")
	}
	if again := contextguard.ApplyRecordedEdits(tr.sm, replayed, true); again != nil {
		t.Errorf("replaying the edits twice must change nothing")
	}

	// A second pass finds nothing new, and later passes skip the edited entries: the notes that are
	// already in the prefix stay byte-identical while new outputs wait for the next full batch.
	before := prefixJSON(t, tr.sm, 5)
	edits := tr.contextEdits()
	report = contextguard.Report{}
	contextguard.ClearOldToolOutputs(tr.sm, archive, window, &report)
	tr.toolRound("call_9", "bash", map[string]any{"command": "make"}, bigOutput(9), false)
	tr.toolRound("call_10", "bash", map[string]any{"command": "make"}, bigOutput(10), false)
	contextguard.ClearOldToolOutputs(tr.sm, archive, window, &report)
	if report.ClearedToolResults != 0 || tr.contextEdits() != edits {
		t.Errorf("2 clearable outputs are below the batch minimum and edited entries must be skipped: %+v", report)
	}
	if after := prefixJSON(t, tr.sm, 5); after != before {
		t.Errorf("the cleared prefix changed between passes")
	}

	// Once enough new outputs piled up, the next batch goes, again leaving earlier notes alone.
	for i := 11; i <= 13; i++ {
		tr.toolRound(fmt.Sprintf("call_%d", i), "bash", map[string]any{"command": "make"}, bigOutput(i), false)
	}
	contextguard.ClearOldToolOutputs(tr.sm, archive, window, &report)
	if report.ClearedToolResults != 5 {
		t.Errorf("expected call_6..call_10 to be cleared in the next batch: %+v", report)
	}
	if after := prefixJSON(t, tr.sm, 5); after != before {
		t.Errorf("the earlier notes changed when a later batch was applied")
	}
	if got := tr.projected("call_11"); got != bigOutput(11) {
		t.Errorf("call_11 is among the last 3 and must be kept")
	}
}

// prefixJSON serializes the projected tool results of call_1..call_n.
func prefixJSON(t *testing.T, sm *session.Manager, n int) string {
	t.Helper()
	want := make(map[string]bool, n)
	for i := 1; i <= n; i++ {
		want[fmt.Sprintf("call_%d", i)] = true
	}
	var picked []ai.Message
	for _, m := range sm.BuildProjection().Messages {
		if m.Role == ai.RoleToolResult && want[m.ToolCallID] {
			picked = append(picked, m)
		}
	}
	if len(picked) != n {
		t.Fatalf("expected %d projected tool results, found %d", n, len(picked))
	}
	raw, err := json.Marshal(picked)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func TestClearOldToolOutputsNeverClearsWithoutAnArchive(t *testing.T) {
	tr := newTranscript(t)
	tr.user("go")
	for i := 1; i <= 9; i++ {
		tr.toolRound(fmt.Sprintf("call_%d", i), "bash", nil, bigOutput(i), false)
	}
	// The archive "directory" is a file, so nothing can be saved below it.
	blocker := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(blocker, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	var report contextguard.Report
	contextguard.ClearOldToolOutputs(tr.sm, filepath.Join(blocker, "archive"), 20_000, &report)
	if report.ClearedToolResults != 0 || tr.contextEdits() != 0 || len(report.Errors) == 0 {
		t.Errorf("outputs must stay in context when they cannot be archived: %+v", report)
	}
}

func imageData(n int) (string, []byte) {
	raw := []byte(fmt.Sprintf("\x89PNG\r\n\x1a\nimage-%d", n))
	return base64.StdEncoding.EncodeToString(raw), raw
}

func TestOffloadOldImagesInBatchesOfEight(t *testing.T) {
	tr := newTranscript(t)
	archive := filepath.Join(t.TempDir(), "archive")
	addImage := func(n int) {
		data, _ := imageData(n)
		if n%2 == 0 {
			tr.add(ai.Message{Role: ai.RoleUser, ContentIsBlocks: true, Content: []ai.ContentBlock{
				ai.TextBlock(fmt.Sprintf("screenshot %d", n)), ai.ImageBlock(data, "image/png"),
			}})
			tr.assistantText("seen")
			return
		}
		id := fmt.Sprintf("img_%d", n)
		tr.add(ai.Message{Role: ai.RoleAssistant, Content: []ai.ContentBlock{ai.ToolCallBlock(id, "read", map[string]any{"path": "a.png"})}, ContentIsBlocks: true, StopReason: ai.StopToolUse})
		tr.add(ai.Message{Role: ai.RoleToolResult, ToolCallID: id, ToolName: "read", ContentIsBlocks: true, Content: []ai.ContentBlock{
			ai.TextBlock("Read image file a.png [image/png]"), ai.ImageBlock(data, "image/png"),
		}})
	}
	inline := func() (count int, numbers []string) {
		for _, m := range tr.sm.BuildProjection().Messages {
			for _, b := range m.ContentBlocks() {
				if b.Type == ai.ContentImage {
					count++
					raw, _ := base64.StdEncoding.DecodeString(b.Data)
					numbers = append(numbers, strings.TrimPrefix(string(raw), "\x89PNG\r\n\x1a\nimage-"))
				}
			}
		}
		return count, numbers
	}

	tr.user("look at these")
	for n := 1; n <= 15; n++ {
		addImage(n)
	}
	var report contextguard.Report
	contextguard.OffloadOldImages(tr.sm, archive, &report)
	if report.OffloadedImages != 0 || tr.contextEdits() != 0 {
		t.Fatalf("15 inline images are below the threshold of %d: %+v", contextguard.ImageOffloadThreshold, report)
	}

	addImage(16)
	contextguard.OffloadOldImages(tr.sm, archive, &report)
	if report.OffloadedImages != contextguard.ImageOffloadBatch || len(report.Errors) != 0 {
		t.Fatalf("expected the oldest %d images to be offloaded: %+v", contextguard.ImageOffloadBatch, report)
	}
	count, numbers := inline()
	if count != 8 || strings.Join(numbers, ",") != "9,10,11,12,13,14,15,16" {
		t.Errorf("inline images after the first batch: %d (%v), want the newest 8", count, numbers)
	}
	// Every offloaded image is on disk, and its note names the file.
	files, err := os.ReadDir(archive)
	if err != nil || len(files) != 8 {
		t.Fatalf("archive holds %d files (err=%v), want 8", len(files), err)
	}
	notes := 0
	for _, m := range tr.sm.BuildProjection().Messages {
		for _, b := range m.ContentBlocks() {
			if b.Type != ai.ContentText || !strings.HasPrefix(b.Text, "[contextguard] Image offloaded") {
				continue
			}
			notes++
			named := false
			for _, f := range files {
				path := filepath.Join(archive, f.Name())
				if !strings.Contains(b.Text, path) {
					continue
				}
				named = true
				saved, err := os.ReadFile(path)
				if err != nil || !strings.HasPrefix(string(saved), "\x89PNG\r\n\x1a\nimage-") {
					t.Errorf("saved image %s is not the original bytes (err=%v)", path, err)
				}
			}
			if !named {
				t.Errorf("recovery note does not name a saved file: %q", b.Text)
			}
		}
	}
	if notes != 8 {
		t.Errorf("%d recovery notes, want 8", notes)
	}
	// The text next to an offloaded image stays.
	replayed := contextguard.ApplyRecordedEdits(tr.sm, tr.live, false)
	if replayed == nil {
		t.Fatal("image edits were not applied to the live context")
	}
	liveImages := 0
	sawCaption := false
	for _, m := range replayed {
		for _, b := range m.ContentBlocks() {
			if b.Type == ai.ContentImage {
				liveImages++
			}
			if b.Type == ai.ContentText && b.Text == "screenshot 2" {
				sawCaption = true
			}
		}
	}
	if liveImages != 8 || !sawCaption {
		t.Errorf("replayed live context: %d images (want 8), caption kept=%v", liveImages, sawCaption)
	}

	// Between batches nothing moves; the next 8 go when 16 are inline again.
	edits := tr.contextEdits()
	contextguard.OffloadOldImages(tr.sm, archive, &report)
	if tr.contextEdits() != edits {
		t.Errorf("an offload pass below the threshold changed the session")
	}
	for n := 17; n <= 24; n++ {
		addImage(n)
	}
	contextguard.OffloadOldImages(tr.sm, archive, &report)
	if report.OffloadedImages != 16 {
		t.Errorf("expected a second batch of 8, total offloaded = %d", report.OffloadedImages)
	}
	if count, numbers := inline(); count != 8 || numbers[0] != "17" {
		t.Errorf("inline images after the second batch: %d (%v)", count, numbers)
	}
}

func TestActiveWorkHeaderIsDeterministicAndPrependedOnce(t *testing.T) {
	tr := newTranscript(t)
	tr.user("Port the parser to Go and add tests.")
	tr.toolRound("c1", "read", map[string]any{"path": "parser.ts"}, "export function parse() {}", false)
	tr.toolRound("c2", "write", map[string]any{"path": "parser.go", "content": "package parser"}, "Successfully wrote to parser.go", false)
	tr.user("Also handle CRLF input.")
	tr.add(ai.Message{Role: ai.RoleAssistant, ContentIsBlocks: true, StopReason: ai.StopToolUse, Content: []ai.ContentBlock{
		ai.TextBlock("I'll add a CRLF test next."),
		ai.ToolCallBlock("c3", "bash", map[string]any{"command": "go test ./..."}),
	}})
	tr.add(ai.Message{Role: ai.RoleToolResult, ToolCallID: "c3", ToolName: "bash", ContentIsBlocks: true, IsError: true, Content: []ai.ContentBlock{
		ai.TextBlock("FAIL: TestCRLF\nexit status 1"),
	}})
	tr.assistantText("The CRLF test fails. I will fix the scanner. Should I also normalize lone CR?")

	branch := tr.sm.GetBranch("")
	aw := contextguard.ExtractActiveWork(branch, "/work")
	header := aw.Render("/arch")
	want := strings.Join([]string{
		"## Active work",
		"- Original request: Port the parser to Go and add tests.",
		"- Done: 2 tool calls succeeded (read×1, write×1); files modified: parser.go",
		"- In progress: latest user request: Also handle CRLF input.",
		"- Not done: bash `go test ./...`: FAIL: TestCRLF",
		"- Promised not yet delivered: I will fix the scanner.",
		"- Waiting on: the user's answer to: Should I also normalize lone CR?",
		"- First next action: fix or retry bash `go test ./...`: FAIL: TestCRLF",
		"- Hard facts: cwd /work; files modified: parser.go; files read: parser.ts",
		"- Archive path: /arch",
	}, "\n")
	if header != want {
		t.Fatalf("header:\n%s\nwant:\n%s", header, want)
	}
	if again := contextguard.ExtractActiveWork(tr.sm.GetBranch(""), "/work").Render("/arch"); again != header {
		t.Errorf("the same branch must always give the same header")
	}
	// Without an archive the header has exactly its heading and 8 fields; empty fields say so.
	empty := contextguard.ActiveWork{OriginalRequest: "multi\nline   request"}.Render("")
	if lines := strings.Split(empty, "\n"); len(lines) != 9 || lines[1] != "- Original request: multi line request" || lines[2] != "- Done: (none)" {
		t.Errorf("empty header: %q", empty)
	}

	summary := "## Goal\nPort the parser."
	once := contextguard.PrependActiveWork(summary, header)
	if once != header+"\n\n"+summary {
		t.Errorf("PrependActiveWork = %q", once)
	}
	if twice := contextguard.PrependActiveWork(once, header); twice != once {
		t.Errorf("PrependActiveWork is not idempotent")
	}
}

func TestRunawayDetector(t *testing.T) {
	feedChunks := func(d *contextguard.RunawayDetector, s string, chunk int) *contextguard.RunawayHit {
		var hit *contextguard.RunawayHit
		for len(s) > 0 {
			n := chunk
			if n > len(s) {
				n = len(s)
			}
			hit = d.Feed(s[:n])
			s = s[n:]
		}
		return hit
	}

	// Ordinary, varied tool input of any length is not a runaway.
	var varied strings.Builder
	for i := 0; i < 4000; i++ {
		fmt.Fprintf(&varied, "line %d: value=%d\n", i, i*i)
	}
	d := contextguard.NewRunawayDetector()
	if hit := feedChunks(d, varied.String(), 37); hit != nil {
		t.Fatalf("varied input flagged as runaway: %v", hit)
	}

	// The same input degenerating into a short loop is caught, and the period is the shortest one.
	// (Chunks are cut on rune boundaries, as streamed deltas are.)
	hit := feedChunks(d, strings.Repeat("abc\n", 2000), 37)
	if hit == nil || hit.Period != 4 || hit.Repeats < contextguard.RunawayMinRepeats || !strings.Contains("abc\nabc\n", hit.Unit) {
		t.Fatalf("short loop: hit=%+v", hit)
	}
	if d.Hit() == nil || d.Feed("more") != hit {
		t.Errorf("a hit must stay until Reset")
	}
	d.Reset()
	if d.Hit() != nil || d.Feed("fresh start") != nil {
		t.Errorf("Reset must clear the detector")
	}

	// A single repeated character, a 200-rune unit, and multi-byte runes.
	if hit := contextguard.NewRunawayDetector().Feed(strings.Repeat(" ", 6000)); hit == nil || hit.Period != 1 {
		t.Errorf("run of one character: hit=%+v", hit)
	}
	var unit strings.Builder
	for i := 0; i < 40; i++ {
		fmt.Fprintf(&unit, "%04d ", i)
	}
	if hit := feedChunks(contextguard.NewRunawayDetector(), `{"content":"`+strings.Repeat(unit.String(), 30), 100); hit == nil || hit.Period != 200 {
		t.Errorf("200-rune unit: hit=%+v", hit)
	}
	if hit := feedChunks(contextguard.NewRunawayDetector(), strings.Repeat("你好", 3000), 300); hit == nil || hit.Period != 2 {
		t.Errorf("multi-byte unit: hit=%+v", hit)
	}
	// A unit longer than the maximum period, or too few repeats, is not flagged.
	var longUnit strings.Builder
	for i := 0; i < 60; i++ {
		fmt.Fprintf(&longUnit, "%04d ", i)
	}
	if hit := feedChunks(contextguard.NewRunawayDetector(), strings.Repeat(longUnit.String(), 40), 100); hit != nil {
		t.Errorf("a 300-rune unit exceeds RunawayMaxPeriod and must not be flagged: %+v", hit)
	}
	if hit := feedChunks(contextguard.NewRunawayDetector(), varied.String()+strings.Repeat(unit.String(), 10), 100); hit != nil {
		t.Errorf("10 repeats are below the minimum: %+v", hit)
	}

	if got := contextguard.ReadableUnit("a\tb\n\""); got != `"a\tb\n\""` {
		t.Errorf("ReadableUnit = %s", got)
	}
	if got := contextguard.ReadableUnit(strings.Repeat("z", 100)); got != `"`+strings.Repeat("z", 60)+`…"` {
		t.Errorf("ReadableUnit of a long unit = %s", got)
	}
}

// End to end: a model that keeps calling a tool with large output. The requests it receives must
// carry the recovery notes once a batch was cleared, and must not change again until the next batch.
func TestExtensionClearsOldToolOutputsBetweenTurns(t *testing.T) {
	ctx := context.Background()
	ws := t.TempDir()
	archive := filepath.Join(t.TempDir(), "archive")
	const rounds = 9

	var mu sync.Mutex
	var requests [][]ai.Message
	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		mu.Lock()
		requests = append(requests, append([]ai.Message(nil), tx.Messages...))
		results := 0
		for _, m := range tx.Messages {
			if m.Role == ai.RoleToolResult {
				results++
			}
		}
		mu.Unlock()

		s := ai.NewEventStream(4)
		go func() {
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				Timestamp:       ai.NowMillis(),
			}
			if results < rounds {
				msg.Content = []ai.ContentBlock{ai.ToolCallBlock(fmt.Sprintf("call_%d", results+1), "dump", map[string]any{"n": float64(results + 1)})}
				msg.StopReason = ai.StopToolUse
			} else {
				msg.Content = []ai.ContentBlock{ai.TextBlock("done")}
				msg.StopReason = ai.StopComplete
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: msg.StopReason, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	dump := agent.Tool{
		Name:        "dump",
		Label:       "dump",
		Description: "Returns a large output.",
		Parameters: map[string]any{
			"type":       "object",
			"properties": map[string]any{"n": map[string]any{"type": "number"}},
		},
		Execute: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			n, _ := params["n"].(int)
			if f, ok := params["n"].(float64); ok {
				n = int(f)
			}
			return agent.TextToolResult(bigOutput(n)), nil
		},
	}

	var reports []contextguard.Report
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            ws,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-chat",
		NoMCP:          true,
		NoSkills:       true,
		NoBuiltinTools: true,
		NoContextFiles: true,
		StreamFn:       streamFn,
		CustomTools:    []agent.Tool{dump},
		Extensions: []extensions.InlineExtension{contextguard.New(contextguard.Options{
			ArchiveDir:         archive,
			TargetWindowTokens: 20_000,
			OnReport: func(r contextguard.Report) {
				mu.Lock()
				reports = append(reports, r)
				mu.Unlock()
			},
		})},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()

	if _, err := rt.Prompt(ctx, "dump everything", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Prompt: %v", err)
	}
	if err := rt.WaitForIdle(ctx); err != nil {
		t.Fatal(err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(requests) != rounds+1 {
		t.Fatalf("model was called %d times, want %d", len(requests), rounds+1)
	}
	toolText := func(req []ai.Message, id string) (string, bool) {
		for _, m := range req {
			if m.Role == ai.RoleToolResult && m.ToolCallID == id {
				return m.TextContent(), true
			}
		}
		return "", false
	}
	// After the 8th result, call_1..call_5 form the first batch (the last 3 results are kept).
	if len(reports) != 1 || reports[0].ClearedToolResults != 5 {
		t.Fatalf("expected exactly one batch of 5 cleared outputs, got %+v", reports)
	}
	// Request 8 (7 results in context) was sent before the batch: everything is still raw.
	if got, ok := toolText(requests[7], "call_1"); !ok || got != bigOutput(1) {
		t.Errorf("request 8 must still carry the raw output of call_1")
	}
	// Requests 9 and 10 carry the notes, byte-identical in both: the prefix moved once.
	for _, id := range []string{"call_1", "call_2", "call_3", "call_4", "call_5"} {
		note9, ok9 := toolText(requests[8], id)
		note10, ok10 := toolText(requests[9], id)
		if !ok9 || !ok10 || !strings.HasPrefix(note9, "[contextguard]") || note9 != note10 {
			t.Errorf("%s: request 9 = %q, request 10 = %q", id, note9, note10)
		}
		if !strings.Contains(note9, contextguard.ToolArchivePath(archive, id)) {
			t.Errorf("%s: note does not name its archive file: %q", id, note9)
		}
		raw, err := os.ReadFile(contextguard.ToolArchivePath(archive, id))
		if err != nil || !strings.HasPrefix(string(raw), "output ") {
			t.Errorf("%s: raw output missing from the archive (err=%v)", id, err)
		}
	}
	if got, ok := toolText(requests[9], "call_9"); !ok || !strings.HasPrefix(got, "output 9\n") {
		t.Errorf("the newest tool result must be untouched, got %.40q", got)
	}
}

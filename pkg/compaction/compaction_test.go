package compaction_test

import (
	"context"
	"strings"
	"testing"

	"pi-go/pkg/ai"
	"pi-go/pkg/compaction"
	"pi-go/pkg/session"
)

func TestCompactionCutPointFileOpsAndSessionReplay(t *testing.T) {
	mgr := session.InMemory("/workspace/proj", nil)
	_, _ = mgr.AppendMessage(ai.NewSystemMessage("You are pi-go."))

	// Populate several turns with read/edit tool calls so older turns exceed KeepRecentTokens.
	for i := 0; i < 6; i++ {
		_, _ = mgr.AppendMessage(ai.NewUserTextMessage(strings.Repeat("Please inspect and update module. ", 30)))
		_, _ = mgr.AppendMessage(ai.Message{
			Role:            ai.RoleAssistant,
			Provider:        "deepseek",
			Model:           "deepseek-flash",
			StopReason:      ai.StopToolUse,
			ContentIsBlocks: true,
			Content: []ai.ContentBlock{
				ai.ToolCallBlock("r1", "read", map[string]any{"path": "pkg/foo.go"}),
				ai.ToolCallBlock("e1", "edit", map[string]any{"path": "pkg/bar.go"}),
			},
			Timestamp: ai.NowMillis(),
		})
		// ToolResult must NEVER be chosen as firstKeptEntry!
		_, _ = mgr.AppendMessage(ai.Message{
			Role:            ai.RoleToolResult,
			ToolCallID:      "r1",
			ToolName:        "read",
			ContentIsBlocks: true,
			Content:         []ai.ContentBlock{ai.TextBlock(strings.Repeat("file line\n", 40))},
			Timestamp:       ai.NowMillis(),
		})
		_, _ = mgr.AppendMessage(ai.Message{
			Role:            ai.RoleToolResult,
			ToolCallID:      "e1",
			ToolName:        "edit",
			ContentIsBlocks: true,
			Content:         []ai.ContentBlock{ai.TextBlock("edited bar.go")},
			Timestamp:       ai.NowMillis(),
		})
		_, _ = mgr.AppendMessage(ai.Message{
			Role:            ai.RoleAssistant,
			Provider:        "deepseek",
			Model:           "deepseek-flash",
			StopReason:      ai.StopComplete,
			ContentIsBlocks: true,
			Content:         []ai.ContentBlock{ai.TextBlock("Turn completed.")},
			Timestamp:       ai.NowMillis(),
		})
	}

	settings := compaction.Settings{
		Enabled:          true,
		ReserveTokens:    500,
		KeepRecentTokens: 400, // Keep only the recent tail
	}

	branch := mgr.GetBranch("")
	prep := compaction.PrepareCompaction(branch, settings)
	if prep == nil {
		t.Fatal("expected non-nil CompactionPreparation")
	}
	keptEntry, ok := mgr.GetEntry(prep.FirstKeptEntryID)
	if !ok {
		t.Fatalf("firstKeptEntry %q not found", prep.FirstKeptEntryID)
	}
	if keptEntry.Message != nil && keptEntry.Message.Role == ai.RoleToolResult {
		t.Fatalf("FindCutPoint illegally cut on a toolResult entry!")
	}

	fakeStream := func(ctx context.Context, model ai.Model, tx ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		reply := ai.Message{
			Role:            ai.RoleAssistant,
			StopReason:      ai.StopComplete,
			ContentIsBlocks: true,
			Content:         []ai.ContentBlock{ai.TextBlock("## Goal\nUpdate module\n\n## Progress\n### Done\n- [x] Edited bar.go")},
			Usage:           &ai.Usage{Input: 200, Output: 40, TotalTokens: 240},
			Timestamp:       ai.NowMillis(),
		}
		s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &reply})
		s.End(&reply)
		return s
	}

	res, err := compaction.Compact(context.Background(), prep, compaction.Options{
		Model:    ai.Model{ID: "deepseek-flash", MaxTokens: 8192},
		StreamFn: fakeStream,
	})
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	if !strings.Contains(res.Summary, "<read-files>\npkg/foo.go\n</read-files>") ||
		!strings.Contains(res.Summary, "<modified-files>\npkg/bar.go\n</modified-files>") {
		t.Errorf("summary missing file tracking tags:\n%s", res.Summary)
	}

	// Persist compaction into SessionManager and verify BuildContext omits older turns and replays SystemMessage + CompactionSummary!
	if _, err := mgr.AppendCompaction(res.Summary, res.FirstKeptEntryID, res.TokensBefore, res.Details, false, res.Usage); err != nil {
		t.Fatal(err)
	}
	postCtx := mgr.BuildContext()
	if len(postCtx.Messages) >= len(branch) {
		t.Errorf("expected compacted context (%d msgs) to be much smaller than raw branch (%d entries)", len(postCtx.Messages), len(branch))
	}
	if postCtx.Messages[0].Role != ai.RoleSystem || postCtx.Messages[0].TextContent() != "You are pi-go." {
		t.Errorf("system prompt lost after compaction: %+v", postCtx.Messages[0])
	}
	if postCtx.Messages[1].Role != ai.RoleCompactionSummary {
		t.Errorf("expected second message to be compactionSummary, got %q", postCtx.Messages[1].Role)
	}
}

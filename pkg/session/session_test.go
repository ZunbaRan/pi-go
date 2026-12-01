package session_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"pi-go/pkg/ai"
	"pi-go/pkg/session"
)

func TestSessionTreePersistenceBranchingAndContextEdit(t *testing.T) {
	dir := t.TempDir()
	mgr, err := session.Create("/workspace/demo", dir, nil)
	if err != nil {
		t.Fatal(err)
	}

	// Setup entries alone should NOT create the JSONL file on disk yet.
	if _, err := mgr.AppendMessage(ai.NewSystemMessage("Base prompt")); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.AppendModelChange("deepseek", "deepseek-v4-flash"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(mgr.SessionFile()); !os.IsNotExist(err) {
		t.Fatalf("session file should not exist before user/assistant message, got err=%v", err)
	}

	// First user message triggers atomic flush of header + buffered entries!
	u1, err := mgr.AppendMessage(ai.NewUserTextMessage("Hello branch A"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(mgr.SessionFile()); err != nil {
		t.Fatalf("session file should exist after user message: %v", err)
	}
	a1, err := mgr.AppendMessage(ai.Message{
		Role:            ai.RoleAssistant,
		Provider:        "deepseek",
		Model:           "deepseek-v4-flash",
		StopReason:      ai.StopComplete,
		ContentIsBlocks: true,
		Content:         []ai.ContentBlock{ai.TextBlock("Reply A")},
		Timestamp:       ai.NowMillis(),
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = a1

	// Branch back to u1 and create an alternate reply B + context edit!
	if err := mgr.Branch(u1.ID); err != nil {
		t.Fatal(err)
	}
	a2, err := mgr.AppendMessage(ai.Message{
		Role:            ai.RoleAssistant,
		Provider:        "deepseek",
		Model:           "deepseek-v4-pro",
		StopReason:      ai.StopComplete,
		ContentIsBlocks: true,
		Content:         []ai.ContentBlock{ai.TextBlock("Reply B")},
		Timestamp:       ai.NowMillis(),
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = mgr.AppendLabelChange(a2.ID, "best-reply")
	_, _ = mgr.AppendSessionInfo("Demo Session")

	// Reload from disk via ContinueRecent and verify tree + active branch projection!
	reloaded, err := session.ContinueRecent("/workspace/demo", dir)
	if err != nil {
		t.Fatal(err)
	}
	if reloaded.SessionName() != "Demo Session" {
		t.Errorf("SessionName = %q, want Demo Session", reloaded.SessionName())
	}
	ctx := reloaded.BuildContext()
	if ctx.Model == nil || ctx.Model.ModelID != "deepseek-v4-pro" {
		t.Errorf("context model = %+v, want deepseek-v4-pro", ctx.Model)
	}
	if len(ctx.Messages) != 3 { // system, u1, a2 (a1 is on the other branch!)
		t.Fatalf("projected messages len = %d, want 3: %+v", len(ctx.Messages), ctx.Messages)
	}
	if ctx.Messages[2].TextContent() != "Reply B" {
		t.Errorf("leaf message = %q, want Reply B", ctx.Messages[2].TextContent())
	}

	tree := reloaded.GetTree()
	if len(tree) != 1 {
		t.Fatalf("expected 1 root in tree, got %d", len(tree))
	}

	// Test context_edit replacement
	rawEdited, _ := json.Marshal("Hello branch A (edited)")
	if _, err := reloaded.AppendContextEdit(u1.ID, &session.ContextReplacement{Content: rawEdited}); err != nil {
		t.Fatal(err)
	}
	ctx2 := reloaded.BuildContext()
	if ctx2.Messages[1].TextContent() != "Hello branch A (edited)" {
		t.Errorf("edited user message = %q", ctx2.Messages[1].TextContent())
	}

	// Test v1 -> v3 migration
	v1Path := filepath.Join(dir, "legacy_v1.jsonl")
	v1Content := `{"type":"session","id":"legacy-1","timestamp":"2026-01-01T00:00:00Z","cwd":"/workspace/demo"}
{"type":"message","timestamp":"2026-01-01T00:00:01Z","message":{"role":"hookMessage","content":"legacy hook","timestamp":1}}
{"type":"message","timestamp":"2026-01-01T00:00:02Z","message":{"role":"user","content":"hi","timestamp":2}}
`
	if err := os.WriteFile(v1Path, []byte(v1Content), 0o600); err != nil {
		t.Fatal(err)
	}
	mig, err := session.Open(v1Path, dir, "")
	if err != nil {
		t.Fatalf("Open v1 session: %v", err)
	}
	if mig.Header().Version != 3 {
		t.Errorf("migrated version = %d, want 3", mig.Header().Version)
	}
	entries := mig.Entries()
	if len(entries) != 2 || entries[0].ID == "" || entries[1].ParentID == nil || *entries[1].ParentID != entries[0].ID {
		t.Errorf("migrated entries missing parent links: %+v", entries)
	}
	if entries[0].Message.Role != ai.RoleCustom {
		t.Errorf("hookMessage not migrated to custom: %q", entries[0].Message.Role)
	}
}

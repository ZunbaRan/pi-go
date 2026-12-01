package runtime_test

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"pi-go/pkg/ai"
	"pi-go/pkg/compaction"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
)

func TestOverflowAutoCompactionRecoveryAndSystemPromptLoading(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	_ = os.WriteFile(filepath.Join(agentDir, "SYSTEM.md"), []byte("Base system prompt from SYSTEM.md."), 0o600)
	_ = os.WriteFile(filepath.Join(work, "AGENTS.md"), []byte("Follow repo rules in AGENTS.md."), 0o600)

	var callCount atomic.Int32
	var sawSummaryInRetry atomic.Bool
	var sawSystemPrompt atomic.Bool

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			n := callCount.Add(1)
			sysTxt := ai.GetCurrentSystemPrompt(tx.Messages)
			if strings.Contains(sysTxt, "Base system prompt from SYSTEM.md.") &&
				strings.Contains(sysTxt, "Follow repo rules in AGENTS.md.") {
				sawSystemPrompt.Store(true)
			}

			switch n {
			case 1:
				// Turn 1: normal reply so session has history to compact
				msg := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("First turn response with plenty of context.")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)

			case 2:
				// Turn 2 initial attempt: simulate context_length_exceeded!
				errMsg := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopError,
					ErrorMessage:    "400 context_length_exceeded: maximum context length is 32000 tokens",
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventError, Reason: ai.StopError, Error: &errMsg})
				s.End(&errMsg)

			case 3:
				// Summarizer LLM call during overflow compaction!
				sumMsg := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("## Goal\nContinue user session after overflow.")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &sumMsg})
				s.End(&sumMsg)

			default:
				// Turn 2 post-compaction retry: verify <summary> is in transcript!
				for _, m := range tx.Messages {
					if strings.Contains(m.TextContent(), "<summary>") {
						sawSummaryInRetry.Store(true)
					}
				}
				okMsg := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("Recovered seamlessly after compaction!")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &okMsg})
				s.End(&okMsg)
			}
		}()
		return s
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoMCP:          true,
		StreamFn:       streamFn,
		CompactionSettings: &compaction.Settings{
			Enabled:          true,
			ReserveTokens:    1000,
			KeepRecentTokens: 5, // Keep only latest turn so earlier turn is summarized
		},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	if _, err := rt.Prompt(ctx, "First user message", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Prompt 1 failed: %v", err)
	}
	if _, err := rt.Prompt(ctx, "Second user message triggering overflow", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Prompt 2 failed: %v", err)
	}

	if !sawSystemPrompt.Load() {
		t.Errorf("expected SYSTEM.md and AGENTS.md to be present in replayed system prompt")
	}
	if !sawSummaryInRetry.Load() {
		t.Errorf("expected compacted <summary> in retry transcript")
	}
	lastTxt := rt.GetLastAssistantText()
	if lastTxt == nil || *lastTxt != "Recovered seamlessly after compaction!" {
		t.Errorf("unexpected final assistant text: %v", lastTxt)
	}

	// Verify compaction entry was persisted to v3 JSONL session file
	hasCompaction := false
	for _, e := range rt.SessionManager().Entries() {
		if e.Type == session.EntryTypeCompaction {
			hasCompaction = true
		}
	}
	if !hasCompaction {
		t.Errorf("expected EntryTypeCompaction in persisted session entries")
	}
}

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

func TestSettingsJSONSlashModelIDAndSystemEntryParity(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	_ = os.WriteFile(filepath.Join(agentDir, "models.json"), []byte(`{
  "providers": {
    "tokenhub": {
      "baseUrl": "http://127.0.0.1:9999/v1",
      "api": "openai-completions",
      "apiKey": "test-key",
      "models": [
        {
          "id": "deepseek/deepseek-flash",
          "reasoning": true,
          "thinkingLevelMap": {"off": "none", "low": "low", "high": "high", "xhigh": "xhigh"}
        }
      ]
    }
  }
}`), 0o600)

	_ = os.WriteFile(filepath.Join(agentDir, "settings.json"), []byte(`{
  // Verify settings.json defaults and JSONC comments
  "defaultProvider": "tokenhub",
  "defaultModel": "deepseek/deepseek-flash",
  "defaultThinkingLevel": "xhigh"
}`), 0o600)

	streamFn := func(_ context.Context, model ai.Model, _ ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(4)
		go func() {
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("Parity OK")},
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	// No Provider/Model/ThinkingLevel passed in Options -> must load from settings.json!
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		NoBuiltinTools: true,
		NoMCP:          true,
		StreamFn:       streamFn,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	st := rt.GetState()
	if st.Model == nil || st.Model.Provider != "tokenhub" || st.Model.ID != "deepseek/deepseek-flash" {
		t.Fatalf("unexpected model from settings.json: %+v", st.Model)
	}
	if st.ThinkingLevel != ai.ThinkingXHigh {
		t.Fatalf("ThinkingLevel = %q, want xhigh", st.ThinkingLevel)
	}

	if _, err := rt.Prompt(ctx, "hello parity", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Prompt failed: %v", err)
	}

	// Verify exact Pi v3 JSONL entry sequence:
	// model_change -> thinking_level_change -> message(system) -> message(user) -> message(assistant)
	entries := rt.SessionManager().Entries()
	if len(entries) != 5 {
		t.Fatalf("expected 5 session entries, got %d: %+v", len(entries), entries)
	}
	wantRoles := []string{"", "", "system", "user", "assistant"}
	wantTypes := []session.EntryType{
		session.EntryTypeModelChange,
		session.EntryTypeThinkingLevelChange,
		session.EntryTypeMessage,
		session.EntryTypeMessage,
		session.EntryTypeMessage,
	}
	for i := range entries {
		if entries[i].Type != wantTypes[i] {
			t.Errorf("entry[%d].Type = %q, want %q", i, entries[i].Type, wantTypes[i])
		}
		if wantRoles[i] != "" && (entries[i].Message == nil || string(entries[i].Message.Role) != wantRoles[i]) {
			t.Errorf("entry[%d] role = %+v, want %q", i, entries[i].Message, wantRoles[i])
		}
	}
}

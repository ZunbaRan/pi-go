package runtime_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/compaction"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
)

func TestPromptAndToolOrderDeterminism50Runs(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	_ = os.MkdirAll(agentDir, 0o700)

	var baselineTools string
	var baselinePrompt string

	for i := 0; i < 50; i++ {
		var gotTools, gotPrompt string
		streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
			s := ai.NewEventStream(4)
			var declared []ai.ToolDeclaration
			for _, m := range tx.Messages {
				if m.Role == ai.RoleSystem && len(m.ToolsAdded) > 0 {
					declared = append(declared, m.ToolsAdded...)
				}
			}
			b, _ := json.Marshal(declared)
			gotTools = string(b)
			gotPrompt = ai.GetCurrentSystemPrompt(tx.Messages)
			go func() {
				msg := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("ok")},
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

		rt, err := runtime.New(ctx, runtime.Options{
			Cwd:       work,
			AgentDir:  agentDir,
			NoSession: true,
			NoMCP:     true,
			Provider:  "deepseek",
			Model:     "deepseek-flash",
			StreamFn:  streamFn,
		})
		if err != nil {
			t.Fatalf("run %d runtime.New: %v", i, err)
		}
		if _, err := rt.Prompt(ctx, "ping", runtime.PromptOptions{}); err != nil {
			_ = rt.Close()
			t.Fatalf("run %d Prompt: %v", i, err)
		}
		_ = rt.Close()

		if i == 0 {
			baselineTools = gotTools
			baselinePrompt = gotPrompt
		} else {
			if gotTools != baselineTools {
				t.Fatalf("non-deterministic tool declaration order at iteration %d:\nwant: %s\ngot:  %s", i, baselineTools, gotTools)
			}
			if gotPrompt != baselinePrompt {
				t.Fatalf("non-deterministic system prompt bytes at iteration %d", i)
			}
		}
	}
}

func TestAuthEnvNotLeakedIntoBashAndConcurrentSetEnvRaceSafe(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	_ = os.MkdirAll(agentDir, 0o700)

	// Store an API key in auth.json — it must authenticate LLM calls without leaking into bash env!
	_ = os.WriteFile(filepath.Join(agentDir, "auth.json"), []byte(`{
  "deepseek": {"type": "api_key", "key": "sk-top-secret-provider-key"}
}`), 0o600)

	var turn atomic.Int32
	var bashOutput string
	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			if turn.Add(1) == 1 {
				tc := ai.ContentBlock{
					Type:      ai.ContentToolCall,
					ID:        "tc-bash-1",
					Name:      "bash",
					Arguments: map[string]any{"command": "env"},
				}
				msg := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{tc},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopToolUse,
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)
				return
			}
			for _, m := range tx.Messages {
				if m.Role == ai.RoleToolResult {
					bashOutput = m.TextContent()
				}
			}
			done := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("checked")},
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &done})
			s.End(&done)
		}()
		return s
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:       work,
		AgentDir:  agentDir,
		NoSession: true,
		NoMCP:     true,
		Provider:  "deepseek",
		Model:     "deepseek-flash",
		Env:       map[string]string{"SAFE_WORK_VAR": "visible-1"},
		StreamFn:  streamFn,
	})
	if err != nil {
		t.Fatalf("runtime.New: %v", err)
	}
	defer rt.Close()

	// Hammer SetEnv concurrently while Prompt executes bash under -race!
	stopHammer := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; ; i++ {
			select {
			case <-stopHammer:
				return
			default:
				rt.SetEnv("DYNAMIC_VAR", "val")
			}
		}
	}()

	_, promptErr := rt.Prompt(ctx, "inspect env", runtime.PromptOptions{})
	close(stopHammer)
	wg.Wait()
	if promptErr != nil {
		t.Fatalf("Prompt failed: %v", promptErr)
	}

	if strings.Contains(bashOutput, "sk-top-secret-provider-key") || strings.Contains(bashOutput, "DEEPSEEK_API_KEY") {
		t.Fatalf("SECURITY LEAK: auth.json secret leaked into bash subprocess env!\n%s", bashOutput)
	}
	if !strings.Contains(bashOutput, "SAFE_WORK_VAR=visible-1") {
		t.Fatalf("expected explicit Options.Env SAFE_WORK_VAR in bash output, got:\n%s", bashOutput)
	}
}

func TestParallelToolPanicRecoveryIncrementalPersistenceAndMaxTurns(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	slowDone := make(chan struct{})
	var sawEarlyPersist atomic.Bool
	var rtRef *runtime.SessionRuntime

	fastTool := agent.Tool{
		Name:        "fast_ok",
		Label:       "fast_ok",
		Description: "Finishes quickly while sibling is still running",
		Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		Execute: func(_ context.Context, _ string, _ map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			return agent.ToolResult{Content: []ai.ContentBlock{ai.TextBlock("fast-settled")}}, nil
		},
	}
	panicTool := agent.Tool{
		Name:        "boom_panic",
		Label:       "boom_panic",
		Description: "Panics during parallel execution",
		Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		Execute: func(_ context.Context, _ string, _ map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			// Give fast_ok a moment to finish and persist first!
			time.Sleep(40 * time.Millisecond)
			for _, e := range rtRef.SessionManager().Entries() {
				if e.Type == session.EntryTypeMessage && e.Message != nil && e.Message.Role == ai.RoleToolResult && e.Message.ToolName == "fast_ok" {
					sawEarlyPersist.Store(true)
				}
			}
			close(slowDone)
			panic("simulated nil pointer dereference inside tool")
		},
	}

	var calls atomic.Int32
	streamFn := func(_ context.Context, model ai.Model, _ ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			n := calls.Add(1)
			// Keep calling tools forever so MaxTurns=2 stops the loop cleanly after turn 2!
			var blocks []ai.ContentBlock
			if n == 1 {
				blocks = []ai.ContentBlock{
					{Type: ai.ContentToolCall, ID: "tc-fast", Name: "fast_ok", Arguments: map[string]any{}},
					{Type: ai.ContentToolCall, ID: "tc-boom", Name: "boom_panic", Arguments: map[string]any{}},
				}
			} else {
				blocks = []ai.ContentBlock{
					{Type: ai.ContentToolCall, ID: "tc-loop", Name: "fast_ok", Arguments: map[string]any{}},
				}
			}
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         blocks,
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      ai.StopToolUse,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		NoBuiltinTools: true,
		NoMCP:          true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		MaxTurns:       2,
		CustomTools:    []agent.Tool{fastTool, panicTool},
		StreamFn:       streamFn,
	})
	if err != nil {
		t.Fatalf("runtime.New: %v", err)
	}
	defer rt.Close()
	rtRef = rt

	if _, err := rt.Prompt(ctx, "run parallel tools", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Prompt should recover from tool panic and stop at MaxTurns without error, got: %v", err)
	}
	<-slowDone

	if !sawEarlyPersist.Load() {
		t.Errorf("expected fast_ok toolResult to be persisted incrementally before sibling finished")
	}
	if calls.Load() != 2 {
		t.Errorf("expected MaxTurns=2 to cap LLM turns at 2, got %d", calls.Load())
	}

	// Verify no duplicate toolResult entries and panic converted to error toolResult.
	fastCount := 0
	sawPanicErr := false
	for _, e := range rt.SessionManager().Entries() {
		if e.Type != session.EntryTypeMessage || e.Message == nil || e.Message.Role != ai.RoleToolResult {
			continue
		}
		if e.Message.ToolCallID == "tc-fast" {
			fastCount++
		}
		if e.Message.ToolCallID == "tc-boom" && e.Message.IsError && strings.Contains(e.Message.TextContent(), "panic") {
			sawPanicErr = true
		}
	}
	if fastCount != 1 {
		t.Errorf("expected exactly 1 persisted toolResult for tc-fast (no duplicate), got %d", fastCount)
	}
	if !sawPanicErr {
		t.Errorf("expected recovered panic toolResult for tc-boom")
	}
}

func TestSessionTailInspectionAndInterruptedToolRepair(t *testing.T) {
	dir := t.TempDir()
	sm, err := session.Create(dir, dir, nil)
	if err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	_, _ = sm.AppendMessage(ai.NewUserTextMessage(" refactor module "))
	_, _ = sm.AppendMessage(ai.Message{
		Role: ai.RoleAssistant,
		Content: []ai.ContentBlock{
			{Type: ai.ContentToolCall, ID: "call-1", Name: "read", Arguments: map[string]any{"path": "a.go"}},
			{Type: ai.ContentToolCall, ID: "call-2", Name: "write", Arguments: map[string]any{"path": "b.go"}},
		},
		ContentIsBlocks: true,
		StopReason:      ai.StopToolUse,
		Timestamp:       ai.NowMillis(),
	})
	// Simulate crash after call-1 settled but before call-2 finished!
	_, _ = sm.AppendMessage(ai.Message{
		Role:            ai.RoleToolResult,
		ToolCallID:      "call-1",
		ToolName:        "read",
		Content:         []ai.ContentBlock{ai.TextBlock("package a")},
		ContentIsBlocks: true,
		Timestamp:       ai.NowMillis(),
	})

	reopened, err := session.Open(sm.SessionFile(), dir, dir)
	if err != nil {
		t.Fatalf("session.Open: %v", err)
	}
	tail := reopened.InspectUnfinishedTail()
	if !tail.Interrupted() || len(tail.MissingToolCalls) != 1 || tail.MissingToolCalls[0].ID != "call-2" {
		t.Fatalf("expected missing tool call call-2, got %+v", tail)
	}

	repaired, err := reopened.RepairInterruptedToolCalls("")
	if err != nil || len(repaired) != 1 {
		t.Fatalf("RepairInterruptedToolCalls failed: len=%d err=%v", len(repaired), err)
	}
	if reopened.InspectUnfinishedTail().Interrupted() {
		t.Fatalf("expected tail to be clean after RepairInterruptedToolCalls")
	}
}

func TestCompactionSummarizationUncappedMaxTokensAtHighThinking(t *testing.T) {
	ctx := context.Background()
	sm := session.InMemory("/tmp/compact", nil)
	for i := 0; i < 6; i++ {
		_, _ = sm.AppendMessage(ai.NewUserTextMessage(strings.Repeat("User history block ", 120)))
		_, _ = sm.AppendMessage(ai.Message{
			Role:            ai.RoleAssistant,
			Content:         []ai.ContentBlock{ai.TextBlock(strings.Repeat("Assistant detailed reply ", 120))},
			ContentIsBlocks: true,
			StopReason:      ai.StopComplete,
			Timestamp:       ai.NowMillis(),
		})
	}

	var observedMaxTokens int
	streamFn := func(_ context.Context, m ai.Model, _ ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
		observedMaxTokens = opts.MaxTokens
		s := ai.NewEventStream(4)
		go func() {
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("## Goal\nCompacted summary.")},
				ContentIsBlocks: true,
				Provider:        m.Provider,
				Model:           m.ID,
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	model := ai.Model{
		ID:            "claude-opus-4-6",
		Provider:      "anthropic",
		ContextWindow: 200000,
		MaxTokens:     64000,
		Reasoning:     true,
	}
	prep := compaction.PrepareCompaction(sm.GetBranch(""), compaction.Settings{
		Enabled:          true,
		ReserveTokens:    16384,
		KeepRecentTokens: 500,
	})
	if prep == nil {
		t.Fatal("expected non-nil compaction preparation")
	}
	_, err := compaction.Compact(ctx, prep, compaction.Options{
		Model:    model,
		APIKey:   "sk-test",
		Thinking: ai.ThinkingHigh,
		StreamFn: streamFn,
	})
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	if observedMaxTokens != 0 {
		t.Fatalf("expected uncapped MaxTokens (0 -> provider/model full ceiling) instead of 16384 starvation cap, got %d", observedMaxTokens)
	}
}

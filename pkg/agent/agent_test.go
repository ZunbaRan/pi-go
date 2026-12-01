package agent_test

import (
	"context"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
)

func testModel() ai.Model {
	return ai.Model{
		ID:            "fake-model",
		Name:          "Fake",
		API:           "openai-completions",
		Provider:      "fake",
		ContextWindow: 32000,
		MaxTokens:     4096,
	}
}

func makeStreamReply(msg ai.Message) *ai.EventStream {
	s := ai.NewEventStream(16)
	go func() {
		start := msg.Clone()
		start.Content = nil
		s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventStart, Partial: &start})
		for i, b := range msg.Content {
			if b.Type == ai.ContentText {
				p := msg.Clone()
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventTextDelta, ContentIndex: i, Delta: b.Text, Partial: &p})
			}
		}
		final := msg.Clone()
		s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: msg.StopReason, Message: &final})
		s.End(&final)
	}()
	return s
}

func TestAgentParallelToolsHooksAndFollowUp(t *testing.T) {
	var turn atomic.Int32
	var activeConcurrent atomic.Int32
	var maxConcurrent atomic.Int32

	echoTool := agent.Tool{
		Name:        "echo",
		Label:       "echo",
		Description: "Echoes a label",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"label": map[string]any{"type": "string"},
			},
			"required": []any{"label"},
		},
		Execute: func(ctx context.Context, toolCallID string, params map[string]any, onUpdate agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			cur := activeConcurrent.Add(1)
			for {
				prev := maxConcurrent.Load()
				if cur <= prev || maxConcurrent.CompareAndSwap(prev, cur) {
					break
				}
			}
			time.Sleep(25 * time.Millisecond)
			activeConcurrent.Add(-1)
			lbl, _ := params["label"].(string)
			return agent.TextToolResult("echo:" + lbl), nil
		},
	}

	var ag *agent.Agent
	streamFn := func(ctx context.Context, model ai.Model, tx ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
		n := turn.Add(1)
		switch n {
		case 1:
			// Queue a follow-up while turn 1 is streaming!
			ag.FollowUp(ai.NewUserTextMessage("and one more thing"))
			return makeStreamReply(ai.Message{
				Role:            ai.RoleAssistant,
				Provider:        model.Provider,
				API:             model.API,
				Model:           model.ID,
				StopReason:      ai.StopToolUse,
				ContentIsBlocks: true,
				Content: []ai.ContentBlock{
					ai.ToolCallBlock("c1", "echo", map[string]any{"label": "A"}),
					ai.ToolCallBlock("c2", "echo", map[string]any{"label": "B"}),
					ai.ToolCallBlock("c3", "echo", map[string]any{"label": "BLOCKED"}),
				},
			})
		case 2:
			return makeStreamReply(ai.Message{
				Role:            ai.RoleAssistant,
				Provider:        model.Provider,
				API:             model.API,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				ContentIsBlocks: true,
				Content:         []ai.ContentBlock{ai.TextBlock("First done.")},
			})
		default:
			return makeStreamReply(ai.Message{
				Role:            ai.RoleAssistant,
				Provider:        model.Provider,
				API:             model.API,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				ContentIsBlocks: true,
				Content:         []ai.ContentBlock{ai.TextBlock("Follow-up done.")},
			})
		}
	}

	ag = agent.New(agent.Options{
		InitialSystemPrompt: "System prompt",
		InitialModel:        testModel(),
		InitialTools:        []agent.Tool{echoTool},
		StreamFn:            streamFn,
		BeforeToolCall: func(ctx context.Context, bctx agent.BeforeToolCallContext) *agent.BeforeToolCallResult {
			if bctx.Args["label"] == "BLOCKED" {
				return &agent.BeforeToolCallResult{Block: true, Reason: "policy denied"}
			}
			return nil
		},
		AfterToolCall: func(ctx context.Context, actx agent.AfterToolCallContext) *agent.AfterToolCallResult {
			if actx.Args["label"] == "B" {
				return &agent.AfterToolCallResult{
					HasContent: true,
					Content:    []ai.ContentBlock{ai.TextBlock("overridden:B")},
				}
			}
			return nil
		},
	})

	var toolEnds []string
	ag.Subscribe(func(ev agent.Event) {
		if ev.Type == agent.EventToolExecutionEnd && ev.Result != nil {
			var parts []string
			for _, b := range ev.Result.Content {
				parts = append(parts, b.Text)
			}
			toolEnds = append(toolEnds, strings.Join(parts, ""))
		}
	})

	msgs, err := ag.PromptText(context.Background(), "start")
	if err != nil {
		t.Fatalf("PromptText: %v", err)
	}
	if maxConcurrent.Load() < 2 {
		t.Errorf("expected parallel tool execution, maxConcurrent = %d", maxConcurrent.Load())
	}
	if turn.Load() != 3 {
		t.Errorf("turns = %d, want 3 (tool turn + completion + follow-up)", turn.Load())
	}
	joinedEnds := strings.Join(toolEnds, " | ")
	if !strings.Contains(joinedEnds, "echo:A") || !strings.Contains(joinedEnds, "overridden:B") || !strings.Contains(joinedEnds, "policy denied") {
		t.Errorf("unexpected tool ends: %s", joinedEnds)
	}
	last := msgs[len(msgs)-1]
	if last.TextContent() != "Follow-up done." {
		t.Errorf("last message = %q, want Follow-up done.", last.TextContent())
	}
}

func TestTruncatedLengthStopRejectsToolCalls(t *testing.T) {
	executed := false
	dangerTool := agent.Tool{
		Name:        "danger",
		Label:       "danger",
		Description: "Should not run on length stop",
		Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		Execute: func(ctx context.Context, _ string, _ map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			executed = true
			return agent.TextToolResult("ran"), nil
		},
	}

	var calls int
	ag := agent.New(agent.Options{
		InitialModel: testModel(),
		InitialTools: []agent.Tool{dangerTool},
		StreamFn: func(ctx context.Context, model ai.Model, tx ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
			calls++
			if calls == 1 {
				return makeStreamReply(ai.Message{
					Role:            ai.RoleAssistant,
					StopReason:      ai.StopLength,
					ContentIsBlocks: true,
					Content:         []ai.ContentBlock{ai.ToolCallBlock("t1", "danger", map[string]any{})},
				})
			}
			// Verify model received truncation error in toolResult
			last := tx.Messages[len(tx.Messages)-1]
			if last.Role != ai.RoleToolResult || !last.IsError || !strings.Contains(last.TextContent(), "output token limit") {
				t.Errorf("expected length-stop error toolResult, got %+v", last)
			}
			return makeStreamReply(ai.Message{
				Role:            ai.RoleAssistant,
				StopReason:      ai.StopComplete,
				ContentIsBlocks: true,
				Content:         []ai.ContentBlock{ai.TextBlock("Recovered.")},
			})
		},
	})

	if _, err := ag.PromptText(context.Background(), "go"); err != nil {
		t.Fatal(err)
	}
	if executed {
		t.Fatal("tool from length-truncated message should NOT have executed")
	}
}

func TestAbortCancelsBlockingToolImmediately(t *testing.T) {
	started := make(chan struct{})
	slowTool := agent.Tool{
		Name:        "wait_confirm",
		Label:       "wait_confirm",
		Description: "Blocks until context ends",
		Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		Execute: func(ctx context.Context, _ string, _ map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			close(started)
			<-ctx.Done()
			return agent.ToolResult{}, ctx.Err()
		},
	}

	var calls int
	ag := agent.New(agent.Options{
		InitialModel: testModel(),
		InitialTools: []agent.Tool{slowTool},
		StreamFn: func(ctx context.Context, model ai.Model, tx ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
			calls++
			if calls == 1 {
				return makeStreamReply(ai.Message{
					Role:            ai.RoleAssistant,
					StopReason:      ai.StopToolUse,
					ContentIsBlocks: true,
					Content:         []ai.ContentBlock{ai.ToolCallBlock("c1", "wait_confirm", map[string]any{})},
				})
			}
			s := ai.NewEventStream(4)
			aborted := ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopAborted, ErrorMessage: "Request was aborted", ContentIsBlocks: true}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventError, Reason: ai.StopAborted, Error: &aborted})
			s.End(&aborted)
			return s
		},
	})

	done := make(chan error, 1)
	go func() {
		_, err := ag.PromptText(context.Background(), "delete items")
		done <- err
	}()

	<-started
	t0 := time.Now()
	ag.Abort()
	if err := <-done; err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if elapsed := time.Since(t0); elapsed > 500*time.Millisecond {
		t.Errorf("Abort took %v, expected < 500ms", elapsed)
	}
}

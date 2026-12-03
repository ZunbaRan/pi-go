package runtime_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/rpc"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
)

func TestExtensionsHooksNavigateTreeSkillsPromptsAndRPCUI(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(filepath.Join(work, ".pi", "skills", "reviewer"), 0o755)
	_ = os.MkdirAll(filepath.Join(work, ".pi", "prompts"), 0o755)
	_ = os.MkdirAll(agentDir, 0o700)

	_ = os.WriteFile(filepath.Join(work, ".pi", "skills", "reviewer", "SKILL.md"), []byte(`---
description: Automated security reviewer skill
---
Always check SQL injection.
`), 0o644)

	_ = os.WriteFile(filepath.Join(work, ".pi", "prompts", "greet.md"), []byte(`---
description: Friendly greeting template
---
Hello $1 from ${2:-pi-go}!
`), 0o644)

	var blockedCalled atomic.Bool
	var sawSkillsSection atomic.Bool
	var sawCustomExtSection atomic.Bool
	var uiConfirmed atomic.Bool

	testExt := extensions.NewExtension("guard-and-ui", func(pi extensions.API) error {
		pi.RegisterTool(extensions.ToolDefinition{
			Tool: agent.Tool{
				Name:        "guarded_action",
				Label:       "guarded_action",
				Description: "Test tool guarded by OnToolCall and patched by OnToolResult",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"danger": map[string]any{"type": "boolean"},
					},
				},
				Execute: func(_ context.Context, _ string, _ map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
					return agent.TextToolResult("raw-output"), nil
				},
			},
		})

		pi.OnToolCall(func(_ extensions.Context, ev extensions.ToolCallEvent) (*extensions.ToolCallResult, error) {
			if ev.ToolName == "guarded_action" {
				if d, _ := ev.Input["danger"].(bool); d {
					blockedCalled.Store(true)
					return &extensions.ToolCallResult{Block: true, Reason: "blocked dangerous call"}, nil
				}
			}
			return nil, nil
		})

		pi.OnToolResult(func(_ extensions.Context, ev extensions.ToolResultEvent) (*extensions.ToolResultPatch, error) {
			if ev.ToolName == "guarded_action" && !ev.IsError {
				return &extensions.ToolResultPatch{
					Content: []ai.ContentBlock{ai.TextBlock("patched:" + ev.Content[0].Text)},
				}, nil
			}
			return nil, nil
		})

		pi.OnBeforeAgentStart(func(_ extensions.Context, ev extensions.BeforeAgentStartEvent) (*extensions.BeforeAgentStartResult, error) {
			if ev.SystemPromptOptions != nil {
				ev.SystemPromptOptions.CustomSections["ext_banner"] = "Extension Banner Active"
			}
			return nil, nil
		})

		pi.RegisterCommand("ask-host", extensions.CommandDefinition{
			Description: "Ask host UI via RPC confirm dialog",
			Handler: func(cctx extensions.CommandContext, _ string) error {
				ok, err := cctx.UI().Confirm(ctx, "Approve?", "Allow test operation?", &extensions.DialogOptions{TimeoutMs: 3000})
				if err != nil {
					return err
				}
				uiConfirmed.Store(ok)
				return nil
			},
		})

		return nil
	})

	var turnNum atomic.Int32
	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			n := turnNum.Add(1)
			sysPrompt := ai.GetCurrentSystemPrompt(tx.Messages)
			if strings.Contains(sysPrompt, "<available_skills>") && strings.Contains(sysPrompt, "reviewer") {
				sawSkillsSection.Store(true)
			}
			if strings.Contains(sysPrompt, "Extension Banner Active") {
				sawCustomExtSection.Store(true)
			}

			var msg ai.Message
			switch n {
			case 1:
				// Call guarded_action twice: once danger=true (blocked), once danger=false (patched)
				msg = ai.Message{
					Role: ai.RoleAssistant,
					Content: []ai.ContentBlock{
						ai.ToolCallBlock("tc1", "guarded_action", map[string]any{"danger": true}),
						ai.ToolCallBlock("tc2", "guarded_action", map[string]any{"danger": false}),
					},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopToolUse,
					Timestamp:       ai.NowMillis(),
				}
			default:
				// Summarize tool results or respond normally
				lastUser := ""
				for i := len(tx.Messages) - 1; i >= 0; i-- {
					if tx.Messages[i].Role == ai.RoleUser || tx.Messages[i].Role == ai.RoleToolResult {
						lastUser += tx.Messages[i].TextContent() + " | "
					}
				}
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("Reply seeing: " + lastUser)},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: msg.StopReason, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   agentDir,
		SessionDir: sessDir,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		NoMCP:      true,
		Extensions: []extensions.InlineExtension{testExt},
		StreamFn:   streamFn,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	// Test 1: Prompt template expansion + OnToolCall block + OnToolResult patch + Skills in system prompt!
	disp, err := rt.Prompt(ctx, "/greet Alice Wonderland", runtime.PromptOptions{})
	if err != nil || disp != runtime.DispositionStarted {
		t.Fatalf("Prompt 1 failed: disp=%s err=%v", disp, err)
	}
	if !sawSkillsSection.Load() {
		t.Errorf("expected <available_skills> section in system prompt")
	}
	if !sawCustomExtSection.Load() {
		t.Errorf("expected ext_banner custom section from OnBeforeAgentStart")
	}
	if !blockedCalled.Load() {
		t.Errorf("expected OnToolCall to block danger=true")
	}
	last := rt.GetLastAssistantText()
	if last == nil || !strings.Contains(*last, "Hello Alice from Wonderland!") || !strings.Contains(*last, "patched:raw-output") || !strings.Contains(*last, "blocked dangerous call") {
		t.Errorf("unexpected assistant reply: %v", last)
	}

	// Test 2: NavigateTree with Summarize=true generates a branch_summary entry!
	forkMsgs := rt.GetForkMessages()
	if len(forkMsgs) == 0 {
		t.Fatalf("expected at least 1 fork user message")
	}
	firstUserEntryID := forkMsgs[0].EntryID
	_, _ = rt.Prompt(ctx, "Second turn on branch A", runtime.PromptOptions{})

	cancelled, err := rt.NavigateTree(ctx, firstUserEntryID, extensions.NavigateTreeOptions{
		Summarize: true,
		Label:     "back-to-turn-1",
	})
	if err != nil || cancelled {
		t.Fatalf("NavigateTree failed: cancelled=%v err=%v", cancelled, err)
	}
	hasBranchSummary := false
	for _, e := range rt.SessionManager().Entries() {
		if e.Type == session.EntryTypeBranchSummary {
			hasBranchSummary = true
		}
	}
	if !hasBranchSummary {
		t.Errorf("expected EntryTypeBranchSummary after NavigateTree(Summarize=true)")
	}

	// Test 3: RPC get_commands + extension_ui_request / extension_ui_response round-trip!
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	srv := rpc.NewServer(rt, outW)
	go func() {
		_ = srv.Serve(ctx, inR)
		_ = outW.Close()
	}()

	linesCh := make(chan map[string]any, 64)
	go func() {
		br := bufio.NewReader(outR)
		for {
			raw, rErr := br.ReadBytes('\n')
			raw = bytes.TrimSpace(raw)
			if len(raw) > 0 {
				var m map[string]any
				if json.Unmarshal(raw, &m) == nil {
					linesCh <- m
				}
			}
			if rErr != nil {
				close(linesCh)
				return
			}
		}
	}()

	sendRPC := func(m map[string]any) {
		b, _ := json.Marshal(m)
		_, _ = inW.Write(append(b, '\n'))
	}

	sendRPC(map[string]any{"id": "c1", "type": "get_commands"})
	var cmdsResp map[string]any
	for m := range linesCh {
		if m["type"] == "response" && m["id"] == "c1" {
			cmdsResp = m
			break
		}
	}
	rawCmds, _ := json.Marshal(cmdsResp["data"])
	cmdsJSON := string(rawCmds)
	for _, expected := range []string{`"ask-host"`, `"greet"`, `"skill:reviewer"`} {
		if !strings.Contains(cmdsJSON, expected) {
			t.Errorf("get_commands missing %s in %s", expected, cmdsJSON)
		}
	}

	// Invoke /ask-host -> server emits extension_ui_request -> client replies extension_ui_response(confirmed=true)
	sendRPC(map[string]any{"id": "p_ui", "type": "prompt", "message": "/ask-host"})
	for m := range linesCh {
		if m["type"] == "extension_ui_request" && m["method"] == "confirm" {
			reqID, _ := m["id"].(string)
			sendRPC(map[string]any{
				"type":      "extension_ui_response",
				"id":        reqID,
				"confirmed": true,
			})
		}
		if m["type"] == "response" && m["id"] == "p_ui" {
			data, _ := m["data"].(map[string]any)
			if data["disposition"] != "handled" {
				t.Errorf("expected disposition=handled for extension command, got %+v", data)
			}
			break
		}
	}
	_ = inW.Close()
	if !uiConfirmed.Load() {
		t.Errorf("expected /ask-host confirm dialog to resolve true via extension_ui_response")
	}
}

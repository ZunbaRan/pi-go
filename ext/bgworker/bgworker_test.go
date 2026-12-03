package bgworker_test

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/ext/bgworker"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/runtime"
	"pi-go/pkg/sdk"
)

func TestBgWorkerIdleReactiveWakeupAndForkContext(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	var sawSecretProjectCodeInFork atomic.Bool
	reportPath := filepath.Join(work, "reports", "audit.md")

	workerStream := func(wCtx context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			for _, m := range tx.Messages {
				if strings.Contains(m.TextContent(), "PROJECT_CODENAME_ORION_99") {
					sawSecretProjectCodeInFork.Store(true)
				}
			}
			// Simulate 120ms background work so main thread returns to Idle first!
			select {
			case <-time.After(120 * time.Millisecond):
			case <-wCtx.Done():
				return
			}
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("# Orion Security Audit\nAll 12 endpoints passed verification.")},
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				Usage:           &ai.Usage{Input: 50, Output: 25, TotalTokens: 75},
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	var mainTurn atomic.Int32
	wakeupDone := make(chan string, 2)

	mainStream := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			n := mainTurn.Add(1)
			var msg ai.Message
			switch n {
			case 1:
				// Turn 1: User tells main agent the secret project codename
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("Got it, noted PROJECT_CODENAME_ORION_99.")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
			case 2:
				// Turn 2: Dispatch forked background task!
				msg = ai.Message{
					Role: ai.RoleAssistant,
					Content: []ai.ContentBlock{
						ai.ToolCallBlock("call_bg_1", "bg_task_dispatch", map[string]any{
							"title":       "Audit Orion endpoints",
							"prompt":      "Run the full endpoint audit for our project codename.",
							"mode":        "fork",
							"output_file": "reports/audit.md",
						}),
					},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopToolUse,
					Timestamp:       ai.NowMillis(),
				}
			case 3:
				// Turn 2 post-tool: Main receptionist immediately replies to user (< 10ms) while worker is still running!
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("I've started the Orion audit in the background! Feel free to keep chatting.")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
			default:
				// Turn 3 (AUTONOMOUS REACTIVE WAKEUP!): Triggered by bgworker's pi.SendMessage(TriggerTurn: true)!
				allTxt := ""
				for _, m := range tx.Messages {
					allTxt += m.TextContent() + "\n"
				}
				reply := "Background audit finished! Summary confirmed."
				if strings.Contains(allTxt, "All 12 endpoints passed verification") {
					reply = "WAKEUP_CONFIRMED: All 12 endpoints passed verification!"
				}
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock(reply)},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventTextDelta, ContentIndex: 0, Delta: reply, Message: &msg})
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)
				wakeupDone <- reply
				return
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: msg.StopReason, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	bgExt, ctrl := bgworker.NewWithController(bgworker.Options{
		MaxConcurrency:     2,
		EnableBuiltinTools: extensions.BoolPtr(false),
		StreamFn:           workerStream,
	})

	backend := sdk.New(sdk.Config{
		Cwd:        work,
		AgentDir:   agentDir,
		SessionDir: sessDir,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		Extensions: []extensions.InlineExtension{bgExt},
		StreamFn:   mainStream,
	})
	if err := backend.Start(ctx); err != nil {
		t.Fatalf("backend.Start failed: %v", err)
	}
	defer backend.Close()

	waitTurnDone := func() string {
		var sb strings.Builder
		for ev := range backend.Events() {
			if ev.Kind == sdk.TextDelta {
				sb.WriteString(ev.Text)
			}
			if ev.Kind == sdk.TurnDone {
				return sb.String()
			}
		}
		t.Fatal("events closed unexpectedly")
		return ""
	}

	if err := backend.Prompt("Remember PROJECT_CODENAME_ORION_99"); err != nil {
		t.Fatal(err)
	}
	waitTurnDone()

	start := time.Now()
	if err := backend.Prompt("Please run the security audit in the background"); err != nil {
		t.Fatal(err)
	}
	waitTurnDone()
	// Main receptionist MUST finish its turn BEFORE the 120ms background worker finishes!
	if elapsed := time.Since(start); elapsed >= 100*time.Millisecond {
		t.Errorf("expected non-blocking receptionist turn (<100ms), took %v", elapsed)
	}

	// Now wait for the autonomous reactive wakeup turn!
	select {
	case wakeTxt := <-wakeupDone:
		if !strings.Contains(wakeTxt, "WAKEUP_CONFIRMED") {
			t.Errorf("unexpected wakeup reply: %q", wakeTxt)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for autonomous reactive wakeup from bgworker")
	}
	waitTurnDone()

	if !sawSecretProjectCodeInFork.Load() {
		t.Errorf("expected forked background worker to inherit PROJECT_CODENAME_ORION_99 from main session")
	}
	diskBytes, err := os.ReadFile(reportPath)
	if err != nil || !strings.Contains(string(diskBytes), "All 12 endpoints passed verification") {
		t.Errorf("expected explicit file contract at %s, got err=%v content=%q", reportPath, err, string(diskBytes))
	}
	snaps := ctrl.Snapshots()
	if len(snaps) != 1 || snaps[0].Status != bgworker.StatusCompleted {
		t.Errorf("unexpected controller snapshots: %+v", snaps)
	}
}

func TestBgWorkerBusyFollowUpQueueSteerAndCancelRace(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	workerStarted := make(chan string, 4)
	var steeredSeen sync.Map

	workerStream := func(wCtx context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			allTxt := ""
			for _, m := range tx.Messages {
				allTxt += m.TextContent() + "\n"
			}
			if strings.Contains(allTxt, "STEER_NOTE_42") {
				steeredSeen.Store("seen", true)
			}
			isSlowCancelTarget := strings.Contains(allTxt, "SLOW_CANCEL_TASK")
			select {
			case workerStarted <- "ok":
			default:
			}
			delay := 80 * time.Millisecond
			if isSlowCancelTarget {
				delay = 10 * time.Second
			}
			select {
			case <-time.After(delay):
			case <-wCtx.Done():
				errMsg := ai.Message{
					Role:       ai.RoleAssistant,
					StopReason: ai.StopAborted,
					Timestamp:  ai.NowMillis(),
				}
				s.End(&errMsg)
				return
			}
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("FAST_BG_DONE_PAYLOAD")},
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

	var mainCall atomic.Int32
	var sawFollowUpWhileBusy atomic.Bool

	mainStream := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			n := mainCall.Add(1)
			var msg ai.Message
			switch n {
			case 1:
				// Dispatch two tasks: bg-1 (fast, finishes while main is busy in chat!) and bg-2 (slow, to be steered & cancelled)
				msg = ai.Message{
					Role: ai.RoleAssistant,
					Content: []ai.ContentBlock{
						ai.ToolCallBlock("c1", "bg_task_dispatch", map[string]any{
							"title":  "Fast task",
							"prompt": "Run fast task",
						}),
						ai.ToolCallBlock("c2", "bg_task_dispatch", map[string]any{
							"title":  "Slow task",
							"prompt": "SLOW_CANCEL_TASK",
						}),
					},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopToolUse,
					Timestamp:       ai.NowMillis(),
				}
			case 2:
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("Both tasks launched.")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
			case 3:
				// User sends a casual chat message while bg-1 is running; main takes 180ms so bg-1 finishes MID-STREAM!
				time.Sleep(180 * time.Millisecond)
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("Casual chat answer without interruption.")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
			default:
				// FollowUp turn automatically drained right after case 3 before settling!
				for _, m := range tx.Messages {
					if strings.Contains(m.TextContent(), "FAST_BG_DONE_PAYLOAD") {
						sawFollowUpWhileBusy.Store(true)
					}
				}
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("And bg-1 just finished too!")},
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

	bgExt, ctrl := bgworker.NewWithController(bgworker.Options{
		MaxConcurrency:     4,
		EnableBuiltinTools: extensions.BoolPtr(false),
		StreamFn:           workerStream,
	})

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   agentDir,
		SessionDir: sessDir,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		NoMCP:      true,
		Extensions: []extensions.InlineExtension{bgExt},
		StreamFn:   mainStream,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()

	if _, err := rt.Prompt(ctx, "Start background tasks", runtime.PromptOptions{}); err != nil {
		t.Fatal(err)
	}

	// Wait for workers to enter running state
	<-workerStarted
	<-workerStarted

	// Chat on main thread while bg-1 finishes mid-stream!
	if _, err := rt.Prompt(ctx, "What should I eat for dinner?", runtime.PromptOptions{}); err != nil {
		t.Fatal(err)
	}

	if !sawFollowUpWhileBusy.Load() {
		t.Errorf("expected bg-1 completion notification to queue as FollowUp during busy chat turn and be processed seamlessly")
	}

	// Find the slow task ID dynamically (since parallel tool calls c1 & c2 execute concurrently!)
	slowID := ""
	for _, s := range ctrl.Snapshots() {
		if s.Title == "Slow task" {
			slowID = s.ID
			break
		}
	}
	if slowID == "" {
		t.Fatalf("Slow task not found in snapshots: %+v", ctrl.Snapshots())
	}

	// Steer and then cancel the slow task cleanly
	_ = ctrl.SteerTask(slowID, "STEER_NOTE_42", "steer")
	cancelled := ctrl.Cancel(slowID, false, false)
	if len(cancelled) != 1 || cancelled[0] != slowID {
		t.Errorf("expected %s to be cancelled, got %v", slowID, cancelled)
	}
	if err := ctrl.WaitAll(ctx); err != nil {
		t.Fatalf("WaitAll failed: %v", err)
	}
	snapSlow, ok := ctrl.Snapshot(slowID)
	if !ok || snapSlow.Status != bgworker.StatusCancelled {
		t.Errorf("expected %s status=cancelled, got %+v", slowID, snapSlow)
	}
}

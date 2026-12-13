package subagent_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"pi-go/ext/subagent"
	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/codemode"
	"pi-go/pkg/extensions"
	"pi-go/pkg/runtime"
)

func findTool(rt *runtime.SessionRuntime, name string) agent.Tool {
	for _, tl := range rt.Agent().Tools() {
		if tl.Name == name {
			return tl
		}
	}
	panic("tool not found: " + name)
}

// 1. Batch parallel fan-out (12 tasks over MaxConcurrency=3), Codemode Promise.all (6 concurrent subagents),
// concurrent status polling under -race, and MaxSpawnsPerSession atomic rollback boundary.
func TestStressBatchFanOutCodemodePromiseAllAndSpawnBudgetRollback(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	var activeStreams atomic.Int32
	var peakStreams atomic.Int32
	var parentTurn atomic.Int32

	streamFn := func(sCtx context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			sys := ai.GetCurrentSystemPrompt(tx.Messages)
			isChild := strings.Contains(sys, "Subagent execution contract:")
			if !isChild {
				turn := parentTurn.Add(1)
				if turn == 1 {
					script := `
const jobs = [1, 2, 3, 4, 5, 6].map((n) =>
  tools.subagent({
    agent: "scout",
    label: "cm-batch-" + n,
    task: "CODEMODE_BATCH_ITEM_" + n
  })
);
const results = await Promise.all(jobs);
return { count: results.length, snippets: results.map(r => typeof r === "string" ? r : JSON.stringify(r)) };
`
					msg := makeAssistantToolCalls(model, ai.ToolCallBlock("cm_1", codemode.ToolName, map[string]any{
						"code": script,
					}))
					s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
					s.End(&msg)
					return
				}
				msg := makeAssistantText(model, "Codemode Promise.all batch completed.", nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)
				return
			}

			cur := activeStreams.Add(1)
			for {
				prev := peakStreams.Load()
				if cur <= prev || peakStreams.CompareAndSwap(prev, cur) {
					break
				}
			}
			select {
			case <-time.After(30 * time.Millisecond):
			case <-sCtx.Done():
			}
			activeStreams.Add(-1)

			lastUser := tx.Messages[len(tx.Messages)-1].TextContent()
			msg := makeAssistantText(model, "Processed: "+lastUser, nil)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	enableCM := true
	subExt, ctrl := subagent.NewWithController(subagent.Options{
		MaxConcurrency:      3,
		MaxParallelTasks:    16,
		MaxSpawnsPerSession: 20, // 12 (batch) + 6 (codemode) = 18 -> leaves exactly 2!
		StreamFn:            streamFn,
	})
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:                work,
		AgentDir:           filepath.Join(work, "agent"),
		NoSession:          true,
		Provider:           "deepseek",
		Model:              "deepseek-flash",
		NoMCP:              true,
		NoSkills:           true,
		AutoEnableCodemode: &enableCM,
		StreamFn:           streamFn,
		Extensions:         []extensions.InlineExtension{subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	subTool := findTool(rt, "subagent")

	// Hammer Controller.ListRuns() and action="status" concurrently from background poller to catch any data race!
	stopPoll := make(chan struct{})
	var pollWG sync.WaitGroup
	pollWG.Add(1)
	go func() {
		defer pollWG.Done()
		for {
			select {
			case <-stopPoll:
				return
			default:
				runs := ctrl.ListRuns()
				for _, r := range runs {
					_, _ = ctrl.GetRun(r.ID)
				}
				_, _ = subTool.Execute(ctx, "poll_status", map[string]any{"action": "status"}, nil, nil)
				time.Sleep(5 * time.Millisecond)
			}
		}
	}()

	// A. 12-item parallel fan-out over MaxConcurrency=3
	tasks12 := make([]any, 12)
	for i := 0; i < 12; i++ {
		tasks12[i] = map[string]any{
			"agent": "scout",
			"label": fmt.Sprintf("fanout-%02d", i+1),
			"task":  fmt.Sprintf("PARALLEL_ITEM_%02d", i+1),
		}
	}
	res12, err := subTool.Execute(ctx, "batch_12", map[string]any{"tasks": tasks12}, nil, nil)
	if err != nil || res12.IsError {
		t.Fatalf("12-task batch failed (err=%v, isErr=%v): %v", err, res12.IsError, res12.Content)
	}
	if !strings.Contains(res12.Content[0].Text, "12/12 completed") {
		t.Fatalf("expected 12/12 completed, got:\n%s", res12.Content[0].Text)
	}
	if peak := peakStreams.Load(); peak > 3 || peak < 2 {
		t.Errorf("expected peak concurrency bounded to [2..3], got %d", peak)
	}

	// B. Codemode Promise.all launching 6 concurrent subagents from JS!
	if _, err := rt.Prompt(ctx, "Run codemode 6-way Promise.all batch.", runtime.PromptOptions{}); err != nil {
		t.Fatalf("codemode prompt failed: %v", err)
	}
	close(stopPoll)
	pollWG.Wait()

	if peak := peakStreams.Load(); peak > 3 {
		t.Errorf("MaxConcurrency=3 violated under codemode Promise.all! peak=%d", peak)
	}
	if gotRuns := len(ctrl.ListRuns()); gotRuns != 7 { // 1 parallel run (12 children) + 6 codemode single runs = 7 runs (18 spawns)
		t.Fatalf("expected 7 total runs (18 spawns), got %d", gotRuns)
	}

	// C. Spawn budget boundary rollback: 18/20 spawns used.
	// Requesting 4 parallel tasks (18+4=22 > 20) MUST fail AND roll back counter so requesting 2 (18+2=20) succeeds!
	overRes, _ := subTool.Execute(ctx, "over_budget", map[string]any{
		"tasks": []any{
			map[string]any{"agent": "scout", "task": "B1"},
			map[string]any{"agent": "scout", "task": "B2"},
			map[string]any{"agent": "scout", "task": "B3"},
			map[string]any{"agent": "scout", "task": "B4"},
		},
	}, nil, nil)
	if !overRes.IsError || !strings.Contains(overRes.Content[0].Text, "spawn budget exceeded") {
		t.Fatalf("expected spawn budget exceeded error, got isErr=%v: %v", overRes.IsError, overRes.Content)
	}

	exactRes, _ := subTool.Execute(ctx, "exact_budget", map[string]any{
		"tasks": []any{
			map[string]any{"agent": "scout", "task": "EXACT_19"},
			map[string]any{"agent": "scout", "task": "EXACT_20"},
		},
	}, nil, nil)
	if exactRes.IsError || !strings.Contains(exactRes.Content[0].Text, "2/2 completed") {
		t.Fatalf("expected rolled-back spawn budget to allow final 2 spawns, got isErr=%v: %v", exactRes.IsError, exactRes.Content)
	}
}

// 2. Long-task MaxTurns budget: graceful soft wrap-up (preserving synthesis as StatusCompleted + Resumable)
// vs runaway infinite tool-call loop hard stop (StatusFailed + Resumable + "exceeded maxTurns").
func TestMaxTurnsSoftWrapUpAndRunawayLoopHardStop(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	_ = os.WriteFile(filepath.Join(work, "a.txt"), []byte("ALPHA_DATA"), 0o644)
	_ = os.WriteFile(filepath.Join(work, "b.txt"), []byte("BETA_DATA"), 0o644)

	var adaptiveSawBudgetNote atomic.Bool

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			fullPrompt := ""
			for _, m := range tx.Messages {
				fullPrompt += "\n" + m.TextContent()
			}
			isRunaway := strings.Contains(fullPrompt, "RUNAWAY_INFINITE_LOOP")

			if isRunaway {
				// Broken model: blindly calls `ls` on EVERY turn forever, ignoring system notes and blocked errors!
				tcID := fmt.Sprintf("loop_tc_%d", len(tx.Messages))
				msg := makeAssistantToolCalls(model, ai.ToolCallBlock(tcID, "ls", map[string]any{}))
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)
				return
			}

			// Adaptive model: checks last message for the turn-budget system note
			lastMsg := tx.Messages[len(tx.Messages)-1]
			if lastMsg.Role == ai.RoleToolResult && strings.Contains(lastMsg.TextContent(), "Maximum turn budget (2/2) reached") {
				adaptiveSawBudgetNote.Store(true)
				msg := makeAssistantText(model, "FINAL_SYNTHESIS: combined ALPHA_DATA and BETA_DATA cleanly within budget.", nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)
				return
			}

			// Count tool results seen so far
			toolResults := 0
			for _, m := range tx.Messages {
				if m.Role == ai.RoleToolResult {
					toolResults++
				}
			}
			target := "a.txt"
			if toolResults >= 1 {
				target = "b.txt"
			}
			msg := makeAssistantToolCalls(model, ai.ToolCallBlock(fmt.Sprintf("read_%d", toolResults+1), "read", map[string]any{"path": target}))
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	subExt, _ := subagent.NewWithController(subagent.Options{StreamFn: streamFn})
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   filepath.Join(work, "agent"),
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		NoMCP:      true,
		NoSkills:   true,
		StreamFn:   streamFn,
		Extensions: []extensions.InlineExtension{subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()
	subTool := findTool(rt, "subagent")

	// Part A: Adaptive multi-turn task hitting maxTurns=2 wraps up cleanly on grace turn!
	okRes, err := subTool.Execute(ctx, "mt_ok", map[string]any{
		"agent":    "scout",
		"task":     "ADAPTIVE_MULTI_STEP_TRACE",
		"maxTurns": 2,
	}, nil, nil)
	if err != nil || okRes.IsError {
		t.Fatalf("expected graceful maxTurns wrap-up to succeed, got err=%v isErr=%v: %s", err, okRes.IsError, okRes.Content[0].Text)
	}
	if !adaptiveSawBudgetNote.Load() || !strings.Contains(okRes.Content[0].Text, "FINAL_SYNTHESIS") {
		t.Fatalf("expected budget note + FINAL_SYNTHESIS, sawNote=%v, out:\n%s", adaptiveSawBudgetNote.Load(), okRes.Content[0].Text)
	}
	okSnap := okRes.Details.(subagent.RunSnapshot)
	if okSnap.Status != subagent.StatusCompleted || !okSnap.Children[0].Resumable {
		t.Errorf("expected StatusCompleted & Resumable=true, got status=%s resumable=%v", okSnap.Status, okSnap.Children[0].Resumable)
	}

	// Part B: Runaway infinite tool-loop model gets hard-stopped cleanly with "exceeded maxTurns (2)" and stays Resumable!
	badRes, err := subTool.Execute(ctx, "mt_bad", map[string]any{
		"agent":    "scout",
		"task":     "RUNAWAY_INFINITE_LOOP",
		"maxTurns": 2,
	}, nil, nil)
	if err != nil || !badRes.IsError {
		t.Fatalf("expected runaway loop to return IsError=true, got err=%v isErr=%v", err, badRes.IsError)
	}
	badSnap := badRes.Details.(subagent.RunSnapshot)
	if badSnap.Status != subagent.StatusFailed || !strings.Contains(badSnap.Error, "exceeded maxTurns (2)") {
		t.Fatalf("expected StatusFailed with 'exceeded maxTurns (2)', got status=%s err=%q", badSnap.Status, badSnap.Error)
	}
	if !badSnap.Children[0].Resumable {
		t.Errorf("expected hard-capped maxTurns child to remain Resumable=true for inspection/recovery")
	}
}

// 3. Watchdog stall detection + auto-recovery & error-streak anomaly detection.
func TestWatchdogStallRecoveryAndErrorStreakAnomalies(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			firstUser := ""
			for _, m := range tx.Messages {
				if m.Role == ai.RoleUser {
					firstUser = m.TextContent()
					break
				}
			}
			if strings.Contains(firstUser, "STALL_THEN_RECOVER") {
				time.Sleep(240 * time.Millisecond) // exceeds StallTimeout=80ms
				msg := makeAssistantText(model, "Recovered after stall!", nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)
				return
			}

			// ERROR_STREAK_TEST: emit 3 consecutive failing `read` calls on missing files, then finish
			toolResults := 0
			for _, m := range tx.Messages {
				if m.Role == ai.RoleToolResult {
					toolResults++
				}
			}
			if toolResults < 3 {
				msg := makeAssistantToolCalls(model, ai.ToolCallBlock(
					fmt.Sprintf("err_tc_%d", toolResults+1),
					"read",
					map[string]any{"path": fmt.Sprintf("nonexistent_%d.txt", toolResults+1)},
				))
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)
				return
			}
			msg := makeAssistantText(model, "Handled missing files.", nil)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	noWake := false
	subExt, ctrl := subagent.NewWithController(subagent.Options{
		StallTimeout:   80 * time.Millisecond,
		MaxErrorStreak: 3,
		AutoWakeup:     &noWake,
		StreamFn:       streamFn,
	})

	var mu sync.Mutex
	var anomalyReasons []string
	unsub := ctrl.Subscribe(func(ev subagent.Event) {
		if ev.Type == subagent.EventAnomaly {
			mu.Lock()
			anomalyReasons = append(anomalyReasons, ev.Reason)
			mu.Unlock()
		}
	})
	defer unsub()

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   filepath.Join(work, "agent"),
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		NoMCP:      true,
		NoSkills:   true,
		StreamFn:   streamFn,
		Extensions: []extensions.InlineExtension{subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()
	subTool := findTool(rt, "subagent")

	// A. Stall -> anomaly emitted -> recovery clears anomaly on completion
	r1, _ := subTool.Execute(ctx, "wd_stall", map[string]any{
		"agent": "scout",
		"task":  "STALL_THEN_RECOVER",
	}, nil, nil)
	if r1.IsError {
		t.Fatalf("stall recovery run failed: %s", r1.Content[0].Text)
	}
	s1 := r1.Details.(subagent.RunSnapshot)
	if s1.Children[0].Anomaly != "" {
		t.Errorf("expected completed run to clear transient stall anomaly, got %q", s1.Children[0].Anomaly)
	}

	// B. 3 consecutive tool errors -> error_streak anomaly emitted once
	r2, _ := subTool.Execute(ctx, "wd_err", map[string]any{
		"agent": "scout",
		"task":  "ERROR_STREAK_TEST",
	}, nil, nil)
	if r2.IsError {
		t.Fatalf("error streak run failed unexpectedly: %s", r2.Content[0].Text)
	}

	mu.Lock()
	reasons := strings.Join(anomalyReasons, ",")
	mu.Unlock()
	if !strings.Contains(reasons, "stall") || !strings.Contains(reasons, "error_streak") {
		t.Fatalf("expected both 'stall' and 'error_streak' anomaly events, got %v", anomalyReasons)
	}
}

// 4. Timeout mid-run, hanging verification gate kill, orphan pipe-holding grandchild inside gate,
// and selective single-child stop inside a multi-child parallel run.
func TestTimeoutHangingGateOrphanPipeAndSelectiveChildStop(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	blockSlow := make(chan struct{})
	defer close(blockSlow)

	streamFn := func(sCtx context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(4)
		go func() {
			lastText := tx.Messages[len(tx.Messages)-1].TextContent()
			if strings.Contains(lastText, "HANG_FOREVER") {
				<-sCtx.Done()
				return
			}
			if strings.Contains(lastText, "SLOW_LANE_TO_STOP") {
				select {
				case <-blockSlow:
				case <-sCtx.Done():
					return
				}
			}
			if strings.Contains(lastText, "FAST_LANE_KEEP") {
				time.Sleep(40 * time.Millisecond)
			}
			msg := makeAssistantText(model, "Completed lane: "+lastText, nil)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	noWake := false
	subExt, _ := subagent.NewWithController(subagent.Options{
		GateTimeout: 350 * time.Millisecond,
		AutoWakeup:  &noWake,
		StreamFn:    streamFn,
	})
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   filepath.Join(work, "agent"),
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		NoMCP:      true,
		NoSkills:   true,
		StreamFn:   streamFn,
		Extensions: []extensions.InlineExtension{subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()
	subTool := findTool(rt, "subagent")

	// A. Run timeout (120ms)
	t0 := time.Now()
	toRes, _ := subTool.Execute(ctx, "to_1", map[string]any{
		"agent":     "scout",
		"task":      "HANG_FOREVER",
		"timeoutMs": 120,
	}, nil, nil)
	if !toRes.IsError || !strings.Contains(toRes.Content[0].Text, "timed out") {
		t.Fatalf("expected timeout failure, got isErr=%v: %s", toRes.IsError, toRes.Content[0].Text)
	}
	if elapsed := time.Since(t0); elapsed > 2*time.Second {
		t.Errorf("timeout took too long: %v", elapsed)
	}

	// B. Gate spawning a background grandchild that inherits stdout/stderr (`sleep 30 &`) + exits 1:
	// MUST NOT deadlock for 30s waiting on stdout EOF!
	t1 := time.Now()
	orphanGateRes, _ := subTool.Execute(ctx, "gate_orphan", map[string]any{
		"agent": "worker",
		"task":  "Quick worker before orphan gate",
		"gate":  "(sleep 30 &) && echo ORPHAN_GATE_FAIL && exit 1",
	}, nil, nil)
	if !orphanGateRes.IsError || !strings.Contains(orphanGateRes.Content[0].Text, "ORPHAN_GATE_FAIL") {
		t.Fatalf("expected orphan gate failure with ORPHAN_GATE_FAIL, got isErr=%v: %s", orphanGateRes.IsError, orphanGateRes.Content[0].Text)
	}
	if elapsed := time.Since(t1); elapsed > 5*time.Second {
		t.Fatalf("orphan pipe in gate hung for %v (expected ~2s drain grace)!", elapsed)
	}

	// C. Hanging gate command (`sleep 30`) killed cleanly by GateTimeout=350ms
	t2 := time.Now()
	hangGateRes, _ := subTool.Execute(ctx, "gate_hang", map[string]any{
		"agent": "worker",
		"task":  "Quick worker before hanging gate",
		"gate":  "echo STARTING_GATE && sleep 30",
	}, nil, nil)
	if !hangGateRes.IsError || !strings.Contains(hangGateRes.Content[0].Text, "timed out") {
		t.Fatalf("expected gate timeout failure, got isErr=%v: %s", hangGateRes.IsError, hangGateRes.Content[0].Text)
	}
	if elapsed := time.Since(t2); elapsed > 4*time.Second {
		t.Fatalf("hanging gate kill took %v (expected <4s)", elapsed)
	}

	// D. Selective single-child stop (`sa_X.2`) in an async parallel run while `sa_X.1` finishes!
	parAsync, _ := subTool.Execute(ctx, "par_stop", map[string]any{
		"async": true,
		"tasks": []any{
			map[string]any{"agent": "scout", "label": "fast", "task": "FAST_LANE_KEEP"},
			map[string]any{"agent": "scout", "label": "slow", "task": "SLOW_LANE_TO_STOP"},
		},
	}, nil, nil)
	parSnap := parAsync.Details.(subagent.RunSnapshot)
	slowChildID := parSnap.Children[1].ID

	time.Sleep(90 * time.Millisecond) // let fast child finish while slow child is still blocked
	stopChildRes, _ := subTool.Execute(ctx, "stop_child", map[string]any{
		"action": "stop",
		"id":     slowChildID,
	}, nil, nil)
	if stopChildRes.IsError {
		t.Fatalf("selective child stop failed: %s", stopChildRes.Content[0].Text)
	}
	waitPar, _ := subTool.Execute(ctx, "wait_par", map[string]any{
		"action":    "wait",
		"id":        parSnap.ID,
		"timeoutMs": 3000,
	}, nil, nil)
	finalPar := waitPar.Details.(subagent.RunSnapshot)
	if finalPar.Children[0].Status != subagent.StatusCompleted || !finalPar.Children[0].Resumable {
		t.Errorf("expected child 1 completed & resumable, got %+v", finalPar.Children[0])
	}
	if finalPar.Children[1].Status != subagent.StatusStopped || finalPar.Children[1].Resumable {
		t.Errorf("expected stopped child 2 to be StatusStopped & Resumable=false, got %+v", finalPar.Children[1])
	}
}

// 5. Concurrent duplicate `action: "resume"` race protection + lease release after completion.
func TestConcurrentDuplicateResumeLeaseAndSequentialReResume(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(4)
		go func() {
			last := tx.Messages[len(tx.Messages)-1].TextContent()
			if strings.Contains(last, "RACE_RESUME") {
				time.Sleep(100 * time.Millisecond)
			}
			msg := makeAssistantText(model, "Reply: "+last, nil)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	subExt, _ := subagent.NewWithController(subagent.Options{StreamFn: streamFn})
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   filepath.Join(work, "agent"),
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		NoMCP:      true,
		NoSkills:   true,
		StreamFn:   streamFn,
		Extensions: []extensions.InlineExtension{subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()
	subTool := findTool(rt, "subagent")

	baseRes, _ := subTool.Execute(ctx, "init_1", map[string]any{
		"agent": "scout",
		"task":  "INITIAL_SEED",
	}, nil, nil)
	baseID := baseRes.Details.(subagent.RunSnapshot).ID

	// Fire 5 concurrent `resume` calls against `baseID` simultaneously!
	var wg sync.WaitGroup
	var wins atomic.Int32
	var leaseRejects atomic.Int32
	for i := 0; i < 5; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			r, _ := subTool.Execute(ctx, fmt.Sprintf("race_res_%d", idx), map[string]any{
				"action":  "resume",
				"id":      baseID,
				"message": fmt.Sprintf("RACE_RESUME_%d", idx),
			}, nil, nil)
			if !r.IsError {
				wins.Add(1)
			} else if strings.Contains(r.Content[0].Text, "already has an active resumed run") {
				leaseRejects.Add(1)
			} else {
				t.Errorf("unexpected error during resume race: %s", r.Content[0].Text)
			}
		}(i)
	}
	wg.Wait()

	if wins.Load() != 1 || leaseRejects.Load() != 4 {
		t.Fatalf("expected exactly 1 winning resume and 4 lease rejections, got wins=%d rejects=%d", wins.Load(), leaseRejects.Load())
	}

	// Verify lease was released after completion so a subsequent resume succeeds!
	afterRes, _ := subTool.Execute(ctx, "after_res", map[string]any{
		"action":  "resume",
		"id":      baseID,
		"message": "SEQUENTIAL_AFTER_LEASE_RELEASE",
	}, nil, nil)
	if afterRes.IsError {
		t.Fatalf("expected sequential resume after lease release to succeed, got: %s", afterRes.Content[0].Text)
	}
}

// 6. Stale output file overwrite for read-only subagent + multi-byte UTF-8 / 50KB large-output truncation safety.
func TestStaleOutputFileOverwriteAndUTF8LargeOutputBoundary(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	outPath := filepath.Join(work, "reports", "review.md")
	_ = os.MkdirAll(filepath.Dir(outPath), 0o755)
	_ = os.WriteFile(outPath, []byte("STALE_OLD_REVIEW\n"), 0o644)
	past := time.Now().Add(-10 * time.Second)
	_ = os.Chtimes(outPath, past, past)

	// Build a >70KB multi-byte Chinese + Emoji report (2400 lines)
	var hugeBuilder strings.Builder
	for i := 1; i <= 2400; i++ {
		fmt.Fprintf(&hugeBuilder, "第 %04d 行 🚀 深度并发压测与前缀缓存一致性校验通过 —— UTF-8 多字节边界无截断损坏！\n", i)
	}
	hugeReport := hugeBuilder.String()

	var reviewerSysPrompt string
	var mu sync.Mutex

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			mu.Lock()
			reviewerSysPrompt = ai.GetCurrentSystemPrompt(tx.Messages)
			mu.Unlock()

			msg := makeAssistantText(model, hugeReport, nil)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	subExt, _ := subagent.NewWithController(subagent.Options{StreamFn: streamFn})
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   filepath.Join(work, "agent"),
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		NoMCP:      true,
		NoSkills:   true,
		StreamFn:   streamFn,
		Extensions: []extensions.InlineExtension{subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()
	subTool := findTool(rt, "subagent")

	// A. file-only mode overwriting stale existing report.md for read-only `reviewer`
	fileOnlyRes, _ := subTool.Execute(ctx, "ro_file", map[string]any{
		"agent":      "reviewer",
		"label":      "超长中文与Emoji标题测试🚀🔥💡🔍✨超长中文与Emoji标题测试🚀🔥💡🔍✨超长中文与Emoji标题测试🚀🔥💡🔍✨超长中文与Emoji标题测试🚀🔥💡🔍✨末尾",
		"task":       "审查全仓库并发安全性与边界条件处理逻辑",
		"output":     outPath,
		"outputMode": "file-only",
	}, nil, nil)
	if fileOnlyRes.IsError {
		t.Fatalf("reviewer file-only failed: %s", fileOnlyRes.Content[0].Text)
	}

	mu.Lock()
	sysP := reviewerSysPrompt
	mu.Unlock()
	if !strings.Contains(sysP, "do not attempt to write files directly") {
		t.Errorf("expected read-only reviewer system prompt to forbid direct file writes, got:\n%s", sysP)
	}

	diskBytes, err := os.ReadFile(outPath)
	if err != nil || strings.Contains(string(diskBytes), "STALE_OLD_REVIEW") || !strings.Contains(string(diskBytes), "第 2400 行") {
		t.Fatalf("expected stale output file to be overwritten with full 2400-line report, err=%v len=%d", err, len(diskBytes))
	}
	if !strings.Contains(fileOnlyRes.Content[0].Text, "Output saved to:") {
		t.Errorf("expected compact file-only receipt, got:\n%s", fileOnlyRes.Content[0].Text)
	}

	// B. inline mode with >70KB UTF-8 output -> truncated cleanly & 100% valid UTF-8 in every snapshot field!
	inlineRes, _ := subTool.Execute(ctx, "ro_inline", map[string]any{
		"agent":      "reviewer",
		"label":      "内联截断压测🚀🔥",
		"task":       "无空格超长中文任务描述用于测试标签自动裁剪是否会在UTF8三字节中间劈开导致乱码或者非法字节序列",
		"outputMode": "inline",
	}, nil, nil)
	if inlineRes.IsError || !strings.Contains(inlineRes.Content[0].Text, "[Truncated to last") {
		t.Fatalf("expected inline truncation notice, got isErr=%v:\n%.300s", inlineRes.IsError, inlineRes.Content[0].Text)
	}
	snap := inlineRes.Details.(subagent.RunSnapshot)
	cs := snap.Children[0]
	for fieldName, val := range map[string]string{
		"RunSnapshot.Output": snap.Output,
		"RunSnapshot.Label":  snap.Label,
		"Child.Output":       cs.Output,
		"Child.Label":        cs.Label,
		"Child.LastNote":     cs.LastNote,
	} {
		if !utf8.ValidString(val) {
			t.Errorf("%s contains invalid UTF-8 after truncation!", fieldName)
		}
	}
}

// 7. Multi-ID batch wait (waitMode: "any" vs "all"), MaxDepth=2 nested subagent delegation,
// chain mid-step failure skip, and malformed parameter validation.
func TestMultiIDBatchWaitNestedDepth2ChainFailureAndMalformedInputs(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	slowGate := make(chan struct{})

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			lastMsg := tx.Messages[len(tx.Messages)-1]
			lastText := lastMsg.TextContent()

			// Nested depth-1 delegate spawns depth-2 scout
			if strings.Contains(lastText, "NESTED_DEPTH1_TASK") && lastMsg.Role == ai.RoleUser {
				msg := makeAssistantToolCalls(model, ai.ToolCallBlock("d1_sub", "subagent", map[string]any{
					"agent": "scout",
					"task":  "NESTED_DEPTH2_LEAF",
				}))
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)
				return
			}
			if strings.Contains(lastText, "NESTED_DEPTH2_LEAF") {
				// Depth-2 child must NOT see `subagent` tool when MaxDepth=2!
				hasSubTool := false
				for _, td := range ai.GetCurrentTools(tx.Messages) {
					if td.Name == "subagent" {
						hasSubTool = true
					}
				}
				msg := makeAssistantText(model, fmt.Sprintf("DEPTH2_OK(hasSubTool=%v)", hasSubTool), nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)
				return
			}
			if lastMsg.Role == ai.RoleToolResult && strings.Contains(lastText, "DEPTH2_OK") {
				msg := makeAssistantText(model, "DEPTH1_AGGREGATED: "+lastText, nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)
				return
			}

			if strings.Contains(lastText, "CHAIN_FAIL_STEP2") {
				errMsg := ai.Message{
					Role:         ai.RoleAssistant,
					Provider:     model.Provider,
					Model:        model.ID,
					StopReason:   ai.StopError,
					ErrorMessage: "synthetic model failure at step 2",
					Timestamp:    ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventError, Reason: ai.StopError, Message: &errMsg})
				s.End(&errMsg)
				return
			}

			if strings.Contains(lastText, "ASYNC_SLOW_WAIT") {
				<-slowGate
			} else if strings.Contains(lastText, "ASYNC_FAST_WAIT") {
				time.Sleep(35 * time.Millisecond)
			}
			msg := makeAssistantText(model, "Done: "+lastText, nil)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	noWake := false
	subExt, _ := subagent.NewWithController(subagent.Options{
		MaxDepth:   2,
		AutoWakeup: &noWake,
		StreamFn:   streamFn,
	})
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   filepath.Join(work, "agent"),
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		NoMCP:      true,
		NoSkills:   true,
		StreamFn:   streamFn,
		Extensions: []extensions.InlineExtension{subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()
	subTool := findTool(rt, "subagent")

	// A. Malformed inputs validation
	badCases := []struct {
		name string
		args map[string]any
		want string
	}{
		{"empty_tasks", map[string]any{"tasks": []any{}}, "non-empty array"},
		{"empty_chain", map[string]any{"chain": []any{}}, "non-empty array"},
		{"bad_task_item", map[string]any{"tasks": []any{"not-an-object"}}, "tasks[0] must be an object"},
		{"non_array_tasks", map[string]any{"tasks": "oops"}, "expected an array"},
		{"bad_wait_mode", map[string]any{"action": "wait", "waitMode": "invalid"}, "Invalid waitMode"},
		{"unknown_action", map[string]any{"action": "teleport"}, "Unknown action"},
		{"fork_empty_parent", map[string]any{"agent": "oracle", "context": "fork", "task": "audit"}, "no conversation history"},
	}
	for _, tc := range badCases {
		res, _ := subTool.Execute(ctx, tc.name, tc.args, nil, nil)
		if !res.IsError || !strings.Contains(res.Content[0].Text, tc.want) {
			t.Errorf("case %s: expected IsError with %q, got isErr=%v text=%q", tc.name, tc.want, res.IsError, res.Content[0].Text)
		}
	}

	// B. Chain mid-step failure skips step 3 cleanly
	chainFail, _ := subTool.Execute(ctx, "chain_fail", map[string]any{
		"chain": []any{
			map[string]any{"agent": "scout", "task": "CHAIN_OK_STEP1"},
			map[string]any{"agent": "planner", "task": "CHAIN_FAIL_STEP2 {previous}"},
			map[string]any{"agent": "reviewer", "task": "CHAIN_SKIP_STEP3 {previous}"},
		},
	}, nil, nil)
	if !chainFail.IsError {
		t.Fatalf("expected 3-step chain with step 2 failure to fail")
	}
	cfSnap := chainFail.Details.(subagent.RunSnapshot)
	if cfSnap.Children[0].Status != subagent.StatusCompleted ||
		cfSnap.Children[1].Status != subagent.StatusFailed ||
		cfSnap.Children[2].Status != subagent.StatusStopped ||
		!strings.Contains(cfSnap.Children[2].Error, "skipped after step 2") {
		t.Fatalf("unexpected chain failure child states: %+v", cfSnap.Children)
	}

	// C. Nested MaxDepth=2: parent -> delegate (depth 1) -> scout (depth 2, subagent tool stripped!)
	nestedRes, _ := subTool.Execute(ctx, "nested_d2", map[string]any{
		"agent": "delegate",
		"task":  "NESTED_DEPTH1_TASK",
	}, nil, nil)
	if nestedRes.IsError || !strings.Contains(nestedRes.Content[0].Text, "DEPTH2_OK(hasSubTool=false)") {
		t.Fatalf("nested MaxDepth=2 failed (isErr=%v):\n%s", nestedRes.IsError, nestedRes.Content[0].Text)
	}

	// D. Multi-ID batch wait: launch 1 fast async + 2 slow async runs
	f1, _ := subTool.Execute(ctx, "af1", map[string]any{"agent": "scout", "task": "ASYNC_FAST_WAIT", "async": true}, nil, nil)
	s1, _ := subTool.Execute(ctx, "as1", map[string]any{"agent": "scout", "task": "ASYNC_SLOW_WAIT_1", "async": true}, nil, nil)
	s2, _ := subTool.Execute(ctx, "as2", map[string]any{"agent": "scout", "task": "ASYNC_SLOW_WAIT_2", "async": true}, nil, nil)
	idFast := f1.Details.(subagent.RunSnapshot).ID
	idSlow1 := s1.Details.(subagent.RunSnapshot).ID
	idSlow2 := s2.Details.(subagent.RunSnapshot).ID

	// waitMode="any" returns as soon as idFast completes while slowGate is still closed!
	anyRes, _ := subTool.Execute(ctx, "wait_any", map[string]any{
		"action":    "wait",
		"ids":       []any{idFast, idSlow1, idSlow2},
		"waitMode":  "any",
		"timeoutMs": 3000,
	}, nil, nil)
	if anyRes.IsError {
		t.Fatalf("waitMode=any failed: %s", anyRes.Content[0].Text)
	}
	anySnaps := anyRes.Details.(map[string]any)["runs"].([]subagent.RunSnapshot)
	if anySnaps[0].Status != subagent.StatusCompleted {
		t.Errorf("expected fast run completed on waitMode=any, got %s", anySnaps[0].Status)
	}

	// Now release slowGate after 60ms and wait with waitMode="all" across all 3 IDs!
	go func() {
		time.Sleep(60 * time.Millisecond)
		close(slowGate)
	}()
	allRes, _ := subTool.Execute(ctx, "wait_all", map[string]any{
		"action":    "wait",
		"ids":       []any{idFast, idSlow1, idSlow2},
		"waitMode":  "all",
		"timeoutMs": 3000,
	}, nil, nil)
	if allRes.IsError {
		t.Fatalf("waitMode=all failed: %s", allRes.Content[0].Text)
	}
	allSnaps := allRes.Details.(map[string]any)["runs"].([]subagent.RunSnapshot)
	for i, rs := range allSnaps {
		if rs.Status != subagent.StatusCompleted {
			t.Errorf("expected run[%d] (%s) completed after waitMode=all, got %s", i, rs.ID, rs.Status)
		}
	}
}

// 8. Transient 429 / TPM (tokens per minute) admission backoff recovery during multi-turn long tasks.
func TestRateLimit429TPMAutoBackoffRecovery(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	var attempts atomic.Int32
	streamFn := func(_ context.Context, model ai.Model, _ ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(4)
		go func() {
			n := attempts.Add(1)
			if n <= 2 {
				errMsg := ai.Message{
					Role:         ai.RoleAssistant,
					Provider:     model.Provider,
					Model:        model.ID,
					StopReason:   ai.StopError,
					ErrorMessage: "tokenhub API error (429) [429003]: Token usage exceeds the current model TPM (tokens per minute) limit 1000000.",
					Timestamp:    ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventError, Reason: ai.StopError, Error: &errMsg})
				s.End(&errMsg)
				return
			}
			msg := makeAssistantText(model, "TPM_RECOVERED_CLEANLY_ON_ATTEMPT_3", nil)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	subExt, _ := subagent.NewWithController(subagent.Options{
		RateLimitBackoffs: []time.Duration{20 * time.Millisecond, 30 * time.Millisecond},
		StreamFn:          streamFn,
	})
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   filepath.Join(work, "agent"),
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		NoMCP:      true,
		NoSkills:   true,
		StreamFn:   streamFn,
		Extensions: []extensions.InlineExtension{subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()
	subTool := findTool(rt, "subagent")

	res, err := subTool.Execute(ctx, "tpm_test", map[string]any{
		"agent": "scout",
		"task":  "Run under 429 TPM pressure",
	}, nil, nil)
	if err != nil || res.IsError || !strings.Contains(res.Content[0].Text, "TPM_RECOVERED_CLEANLY_ON_ATTEMPT_3") {
		t.Fatalf("expected 429 TPM auto-backoff recovery, got err=%v isErr=%v: %s", err, res.IsError, res.Content[0].Text)
	}
	if attempts.Load() != 3 {
		t.Errorf("expected 3 stream attempts (2 x 429 + 1 success), got %d", attempts.Load())
	}
}


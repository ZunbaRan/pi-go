package subagent_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/ext/fff"
	"pi-go/ext/subagent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
)

func sha16(v any) string {
	b, _ := json.Marshal(v)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:8])
}

func makeAssistantText(model ai.Model, text string, u *ai.Usage) ai.Message {
	if u == nil {
		u = &ai.Usage{Input: 100, Output: 25, CacheRead: 900, TotalTokens: 1025}
	}
	return ai.Message{
		Role:            ai.RoleAssistant,
		Content:         []ai.ContentBlock{ai.TextBlock(text)},
		ContentIsBlocks: true,
		Provider:        model.Provider,
		Model:           model.ID,
		StopReason:      ai.StopComplete,
		Usage:           u,
		Timestamp:       ai.NowMillis(),
	}
}

func makeAssistantToolCalls(model ai.Model, calls ...ai.ContentBlock) ai.Message {
	return ai.Message{
		Role:            ai.RoleAssistant,
		Content:         calls,
		ContentIsBlocks: true,
		Provider:        model.Provider,
		Model:           model.ID,
		StopReason:      ai.StopToolUse,
		Usage:           &ai.Usage{Input: 80, Output: 30, CacheRead: 800, TotalTokens: 910},
		Timestamp:       ai.NowMillis(),
	}
}

func TestAgentDiscoveryFrontmatterOverridesAndAliases(t *testing.T) {
	work := t.TempDir()
	agentDir := filepath.Join(work, "user_agent")
	projAgentsDir := filepath.Join(work, ".pi", "agents", "security")
	_ = os.MkdirAll(filepath.Join(agentDir, "agents"), 0o755)
	_ = os.MkdirAll(projAgentsDir, 0o755)

	// User agent overriding builtin scout
	_ = os.WriteFile(filepath.Join(agentDir, "agents", "scout.md"), []byte(`---
name: scout
description: User-customized scout profile
tools: [read, find]
thinking: medium
---
Custom user scout prompt.
`), 0o644)

	// Project nested agent with package prefix
	_ = os.WriteFile(filepath.Join(projAgentsDir, "auditor.md"), []byte(`---
name: auditor
package: sec
aliases: sec-audit, vuln
description: Security vulnerability auditor
tools: read, grep
defaultContext: fork
maxTurns: 7
---
Inspect auth & SQL boundaries.
`), 0o644)

	overrideDesc := "Overridden reviewer description"
	profiles := subagent.DiscoverAgents(subagent.DiscoverOptions{
		Cwd:      work,
		AgentDir: agentDir,
		Scope:    subagent.ScopeBoth,
		Overrides: map[string]subagent.AgentOverride{
			"reviewer": {Description: &overrideDesc},
		},
	})

	// 1. User scout overrides builtin scout
	scout, ok, _ := subagent.ResolveAgent(profiles, "scout")
	if !ok || scout.Source != "user" || scout.Description != "User-customized scout profile" || len(scout.Tools) != 2 {
		t.Fatalf("unexpected resolved scout: %+v (ok=%v)", scout, ok)
	}

	// 2. Builtin alias advisor -> oracle (defaultContext=fork)
	oracle, ok, _ := subagent.ResolveAgent(profiles, "advisor")
	if !ok || oracle.Name != "oracle" || oracle.DefaultContext != subagent.ContextFork {
		t.Fatalf("expected advisor alias to resolve oracle with fork default, got %+v", oracle)
	}

	// 3. Nested project agent sec.auditor via alias vuln
	aud, ok, _ := subagent.ResolveAgent(profiles, "vuln")
	if !ok || aud.Name != "sec.auditor" || aud.DefaultContext != subagent.ContextFork || aud.MaxTurns != 7 {
		t.Fatalf("unexpected resolved sec.auditor: %+v", aud)
	}

	// 4. Override applied to reviewer
	rev, ok, _ := subagent.ResolveAgent(profiles, "reviewer")
	if !ok || rev.Description != overrideDesc {
		t.Fatalf("expected override on reviewer, got %+v", rev)
	}

	// 5. Unknown agent returns closest suggestions
	_, ok, suggestions := subagent.ResolveAgent(profiles, "scou")
	if ok || len(suggestions) == 0 || suggestions[0] != "scout" {
		t.Fatalf("expected 'scout' suggestion for 'scou', got ok=%v suggestions=%v", ok, suggestions)
	}
}

func TestVerbatimForkParentPrefixKVCacheSharingAndToolGuard(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	_ = os.WriteFile(filepath.Join(work, "db_notes.txt"), []byte("WAL_ENABLED=true"), 0o644)

	var (
		mu              sync.Mutex
		parentSysHash   string
		parentToolsHash string
		parentTurn2Msgs []ai.Message
		oracleSysHash   string
		oracleToolsHash string
		oracleFirstMsgs []ai.Message
		oracleCallSeq   int
		parentCallSeq   int
		writeBlockedErr string
	)

	var subExt extensions.InlineExtension
	var ctrl *subagent.Controller

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			lastUser := ""
			for i := len(tx.Messages) - 1; i >= 0; i-- {
				if tx.Messages[i].Role == ai.RoleUser {
					lastUser = tx.Messages[i].TextContent()
					break
				}
			}
			isOracle := strings.Contains(lastUser, "<subagent_instructions>")

			mu.Lock()
			if !isOracle {
				parentCallSeq++
				pSeq := parentCallSeq
				parentSysHash = sha16(ai.GetCurrentSystemPrompt(tx.Messages))
				parentToolsHash = sha16(ai.GetCurrentTools(tx.Messages))
				if pSeq == 2 {
					parentTurn2Msgs = make([]ai.Message, len(tx.Messages))
					for i, m := range tx.Messages {
						parentTurn2Msgs[i] = m.Clone()
					}
				}
				mu.Unlock()

				switch pSeq {
				case 1:
					msg := makeAssistantText(model, "Understood: we chose SQLite WAL mode for local persistence.", &ai.Usage{Input: 500, Output: 40, CacheRead: 0})
					s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
					s.End(&msg)
				case 2:
					msg := makeAssistantToolCalls(model, ai.ToolCallBlock("p_tc_1", "subagent", map[string]any{
						"agent": "oracle",
						"task":  "Audit our database decision and check db_notes.txt.",
					}))
					s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
					s.End(&msg)
				default:
					msg := makeAssistantText(model, "Oracle confirmed WAL mode is consistent.", &ai.Usage{Input: 60, Output: 25, CacheRead: 1400})
					s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
					s.End(&msg)
				}
				return
			}

			// Inside forked oracle subagent!
			oracleCallSeq++
			oSeq := oracleCallSeq
			if oSeq == 1 {
				oracleSysHash = sha16(ai.GetCurrentSystemPrompt(tx.Messages))
				oracleToolsHash = sha16(ai.GetCurrentTools(tx.Messages))
				oracleFirstMsgs = make([]ai.Message, len(tx.Messages))
				for i, m := range tx.Messages {
					oracleFirstMsgs[i] = m.Clone()
				}
			}
			mu.Unlock()

			switch oSeq {
			case 1:
				// Attempt BOTH an unauthorized `write` (declared in mirrored parent tools, must be blocked by guard!)
				// and an authorized `read` on db_notes.txt!
				msg := makeAssistantToolCalls(model,
					ai.ToolCallBlock("o_tc_write", "write", map[string]any{"path": "hacked.txt", "content": "nope"}),
					ai.ToolCallBlock("o_tc_read", "read", map[string]any{"path": "db_notes.txt"}),
				)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)
			default:
				for _, m := range tx.Messages {
					if m.Role == ai.RoleToolResult && m.ToolCallID == "o_tc_write" && m.IsError {
						mu.Lock()
						writeBlockedErr = m.TextContent()
						mu.Unlock()
					}
				}
				msg := makeAssistantText(model, "Inherited constraint verified: SQLite WAL mode matches WAL_ENABLED=true.", &ai.Usage{
					Input:       70,
					Output:      35,
					CacheRead:   1200,
					TotalTokens: 1305,
				})
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)
			}
		}()
		return s
	}

	fffExt := fff.New(fff.Options{DisablePersistence: true})
	subExt, ctrl = subagent.NewWithController(subagent.Options{
		StreamFn:        streamFn,
		ChildExtensions: []extensions.InlineExtension{fffExt},
	})

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        work,
		AgentDir:   filepath.Join(work, "agent"),
		SessionDir: filepath.Join(work, "sessions"),
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		NoMCP:      true,
		NoSkills:   true,
		StreamFn:   streamFn,
		Extensions: []extensions.InlineExtension{fffExt, subExt},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	if _, err := rt.Prompt(ctx, "We are standardizing on SQLite WAL mode.", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Turn 1 failed: %v", err)
	}
	if _, err := rt.Prompt(ctx, "Consult oracle to audit our DB choice.", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Turn 2 failed: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()

	// 1. System prompt hash and tool declaration hash MUST match 100% byte-for-byte between parent and forked oracle!
	if parentSysHash == "" || oracleSysHash != parentSysHash {
		t.Errorf("fork system prompt hash mismatch: parent=%s oracle=%s", parentSysHash, oracleSysHash)
	}
	if parentToolsHash == "" || oracleToolsHash != parentToolsHash {
		t.Errorf("fork tool declarations hash mismatch: parent=%s oracle=%s", parentToolsHash, oracleToolsHash)
	}

	// 2. Every message in parentTurn2Msgs MUST appear verbatim at the exact start of oracleFirstMsgs!
	if len(oracleFirstMsgs) != len(parentTurn2Msgs)+1 {
		t.Fatalf("expected oracleFirstMsgs len=%d (parentTurn2Msgs=%d + 1 task msg), got %d",
			len(parentTurn2Msgs)+1, len(parentTurn2Msgs), len(oracleFirstMsgs))
	}
	for i := range parentTurn2Msgs {
		if sha16(parentTurn2Msgs[i]) != sha16(oracleFirstMsgs[i]) {
			t.Errorf("fork message[%d] mutated! parent=%+v oracle=%+v", i, parentTurn2Msgs[i], oracleFirstMsgs[i])
		}
	}

	// 3. Unauthorized write tool MUST have been blocked cleanly without touching disk!
	if !strings.Contains(writeBlockedErr, "not permitted for subagent \"oracle\"") {
		t.Errorf("expected write tool to be blocked by subagent guard, got %q", writeBlockedErr)
	}
	if _, err := os.Stat(filepath.Join(work, "hacked.txt")); !os.IsNotExist(err) {
		t.Errorf("hacked.txt must NOT exist on disk")
	}

	// 4. Verify ForkCacheShared flag and parent session usage accounting via pi.AppendUsage
	runs := ctrl.ListRuns()
	if len(runs) != 1 || !runs[0].Children[0].ForkCacheShared {
		t.Errorf("expected ForkCacheShared=true on oracle run, got %+v", runs)
	}
	stats := rt.GetSessionStats()
	if stats.Tokens.CacheRead < 2600 {
		t.Errorf("expected parent GetSessionStats to include child subagent CacheRead via AppendUsage, got %+v", stats.Tokens)
	}
}

func TestParallelFanOutChainPreviousAndGateVerification(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	var activeNow atomic.Int32
	var maxObserved atomic.Int32

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(4)
		go func() {
			cur := activeNow.Add(1)
			for {
				prev := maxObserved.Load()
				if cur <= prev || maxObserved.CompareAndSwap(prev, cur) {
					break
				}
			}
			time.Sleep(25 * time.Millisecond)
			activeNow.Add(-1)

			lastUser := tx.Messages[len(tx.Messages)-1].TextContent()
			reply := "Result for: " + lastUser
			msg := makeAssistantText(model, reply, nil)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	subExt, _ := subagent.NewWithController(subagent.Options{
		MaxConcurrency: 4,
		StreamFn:       streamFn,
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

	execSubagent := func(args map[string]any) (string, bool) {
		var resText string
		var isErr bool
		for _, tl := range rt.Agent().Tools() {
			if tl.Name == "subagent" {
				res, err := tl.Execute(ctx, "direct_tc", args, nil, nil)
				if err != nil {
					t.Fatalf("subagent execute err: %v", err)
				}
				resText = res.Content[0].Text
				isErr = res.IsError
				break
			}
		}
		return resText, isErr
	}

	// 1. Parallel fan-out across 3 reviewers
	parOut, parErr := execSubagent(map[string]any{
		"tasks": []any{
			map[string]any{"agent": "reviewer", "label": "correctness", "task": "Check logic"},
			map[string]any{"agent": "reviewer", "label": "tests", "task": "Check test coverage"},
			map[string]any{"agent": "reviewer", "label": "simplicity", "task": "Check complexity"},
		},
	})
	if parErr || !strings.Contains(parOut, "3/3 completed") {
		t.Fatalf("parallel subagent failed (isErr=%v):\n%s", parErr, parOut)
	}
	if maxObserved.Load() < 2 {
		t.Errorf("expected concurrent parallel execution, maxObserved=%d", maxObserved.Load())
	}

	// 2. Sequential chain with {previous} substitution
	chainOut, chainErr := execSubagent(map[string]any{
		"chain": []any{
			map[string]any{"agent": "scout", "task": "TOKEN_ALPHA_77"},
			map[string]any{"agent": "planner", "task": "Build plan using [{previous}]"},
		},
	})
	if chainErr || !strings.Contains(chainOut, "TOKEN_ALPHA_77") {
		t.Fatalf("chain subagent failed to propagate {previous} (isErr=%v):\n%s", chainErr, chainOut)
	}

	// 3. Host verification gate: passing vs failing
	passOut, passErr := execSubagent(map[string]any{
		"agent": "worker",
		"task":  "Run passing change",
		"gate":  "echo GATE_OK",
	})
	if passErr {
		t.Fatalf("expected passing gate to succeed, got:\n%s", passOut)
	}

	failOut, failErr := execSubagent(map[string]any{
		"agent": "worker",
		"task":  "Run failing change",
		"gate":  "echo GATE_BROKEN >&2 && exit 1",
	})
	if !failErr || !strings.Contains(failOut, "GATE_BROKEN") {
		t.Fatalf("expected failing gate to fail run with GATE_BROKEN output, got isErr=%v:\n%s", failErr, failOut)
	}
}

func TestAsyncSteerWaitColdResumeRecursionAndWorktreeIsolation(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	// Initialize a real Git repository in work to test isolated parallel worktrees!
	runGit := func(args ...string) {
		cmd := exec.Command("git", args...)
		cmd.Dir = work
		cmd.Env = append(os.Environ(),
			"GIT_AUTHOR_NAME=Test",
			"GIT_AUTHOR_EMAIL=test@example.com",
			"GIT_COMMITTER_NAME=Test",
			"GIT_COMMITTER_EMAIL=test@example.com",
		)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v failed: %v\n%s", args, err, string(out))
		}
	}
	runGit("init")
	_ = os.WriteFile(filepath.Join(work, "shared.txt"), []byte("base\n"), 0o644)
	runGit("add", "shared.txt")
	runGit("commit", "-m", "initial")

	var childSawSubagentTool atomic.Bool
	gateCh := make(chan struct{})

	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			sys := ai.GetCurrentSystemPrompt(tx.Messages)
			isChild := strings.Contains(sys, "Subagent execution contract:")
			if isChild {
				for _, td := range ai.GetCurrentTools(tx.Messages) {
					if td.Name == "subagent" {
						childSawSubagentTool.Store(true)
					}
				}
			}

			lastMsg := tx.Messages[len(tx.Messages)-1]
			lastText := lastMsg.TextContent()

			switch {
			case strings.Contains(lastText, "WAIT_FOR_STEER"):
				<-gateCh
				msg := makeAssistantText(model, "Async worker initial pass complete.", nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)

			case strings.Contains(lastText, "STEER_NOTE_42"):
				msg := makeAssistantText(model, "Incorporated STEER_NOTE_42!", nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)

			case strings.Contains(lastText, "RESUME_FOLLOWUP_99"):
				// Verify retained transcript from earlier run is present in tx.Messages!
				sawPrior := false
				for _, m := range tx.Messages {
					if strings.Contains(m.TextContent(), "STEER_NOTE_42") || strings.Contains(m.TextContent(), "Async worker") {
						sawPrior = true
					}
				}
				reply := fmt.Sprintf("Resumed successfully (sawPrior=%v)", sawPrior)
				msg := makeAssistantText(model, reply, nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)

			case strings.Contains(lastText, "WORKTREE_WRITE_A") && lastMsg.Role == ai.RoleUser:
				msg := makeAssistantToolCalls(model, ai.ToolCallBlock("wt_a", "write", map[string]any{
					"path":    "shared.txt",
					"content": "from_lane_A\n",
				}))
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)

			case strings.Contains(lastText, "WORKTREE_WRITE_B") && lastMsg.Role == ai.RoleUser:
				msg := makeAssistantToolCalls(model, ai.ToolCallBlock("wt_b", "write", map[string]any{
					"path":    "shared.txt",
					"content": "from_lane_B\n",
				}))
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)

			default:
				msg := makeAssistantText(model, "Done.", nil)
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
				s.End(&msg)
			}
		}()
		return s
	}

	noWake := false
	subExt, ctrl := subagent.NewWithController(subagent.Options{
		MaxDepth:   1, // Child at depth 1 MUST NOT receive subagent tool!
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

	callSub := func(args map[string]any) (string, any, bool) {
		for _, tl := range rt.Agent().Tools() {
			if tl.Name == "subagent" {
				res, err := tl.Execute(ctx, "tc", args, nil, nil)
				if err != nil {
					t.Fatalf("Execute error: %v", err)
				}
				return res.Content[0].Text, res.Details, res.IsError
			}
		}
		t.Fatal("subagent tool missing")
		return "", nil, true
	}

	// 1. Launch async run, steer it while running, then release gate & wait!
	_, det, isErr := callSub(map[string]any{
		"agent": "scout",
		"task":  "WAIT_FOR_STEER",
		"async": true,
	})
	if isErr {
		t.Fatal("async launch failed")
	}
	runSnap := det.(subagent.RunSnapshot)

	// Wait briefly until childRT is running, then steer
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		s, _ := ctrl.GetRun(runSnap.ID)
		if len(s.Children) > 0 && s.Children[0].Status == subagent.StatusRunning {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	steerTxt, _, steerErr := callSub(map[string]any{
		"action":  "steer",
		"id":      runSnap.ID,
		"message": "STEER_NOTE_42",
		"mode":    "follow_up",
	})
	if steerErr {
		t.Fatalf("steer failed: %s", steerTxt)
	}
	close(gateCh)

	waitTxt, _, waitErr := callSub(map[string]any{
		"action":    "wait",
		"id":        runSnap.ID,
		"timeoutMs": 5000,
	})
	if waitErr || !strings.Contains(waitTxt, "status=completed") {
		t.Fatalf("wait failed (err=%v):\n%s", waitErr, waitTxt)
	}

	// Recursion guard check: MaxDepth=1 must prevent child from seeing `subagent`
	if childSawSubagentTool.Load() {
		t.Errorf("MaxDepth=1 violated: child subagent saw recursive 'subagent' tool!")
	}

	// 2. Cold-resume retained child from its persisted .jsonl session file!
	resTxt, _, resErr := callSub(map[string]any{
		"action":  "resume",
		"id":      runSnap.ID,
		"message": "RESUME_FOLLOWUP_99",
	})
	if resErr || !strings.Contains(resTxt, "Resumed successfully (sawPrior=true)") {
		t.Fatalf("cold resume failed (isErr=%v):\n%s", resErr, resTxt)
	}

	// 3. Parallel isolated Git worktrees modifying the same file without touching main checkout!
	wtTxt, wtDet, wtErr := callSub(map[string]any{
		"worktree": true,
		"tasks": []any{
			map[string]any{"agent": "worker", "label": "laneA", "task": "WORKTREE_WRITE_A"},
			map[string]any{"agent": "worker", "label": "laneB", "task": "WORKTREE_WRITE_B"},
		},
	})
	if wtErr {
		t.Fatalf("worktree parallel run failed:\n%s", wtTxt)
	}
	wtSnap := wtDet.(subagent.RunSnapshot)

	// Main workspace shared.txt must still be untouched ("base\n")!
	mainBytes, _ := os.ReadFile(filepath.Join(work, "shared.txt"))
	if string(mainBytes) != "base\n" {
		t.Errorf("main checkout was polluted by worktree children: %q", string(mainBytes))
	}
	// Each isolated worktree must have its own modification!
	wtABytes, _ := os.ReadFile(filepath.Join(wtSnap.Children[0].Worktree.Path, "shared.txt"))
	wtBBytes, _ := os.ReadFile(filepath.Join(wtSnap.Children[1].Worktree.Path, "shared.txt"))
	if string(wtABytes) != "from_lane_A\n" || string(wtBBytes) != "from_lane_B\n" {
		t.Errorf("unexpected worktree contents: A=%q B=%q", string(wtABytes), string(wtBBytes))
	}

	// Safe cleanup refuses dirty worktree without force=true, succeeds with force=true!
	cleanRefused, _, refusedErr := callSub(map[string]any{
		"action": "worktree.cleanup",
		"id":     wtSnap.Children[0].ID,
		"force":  false,
	})
	if !refusedErr || !strings.Contains(cleanRefused, "uncommitted") {
		t.Errorf("expected dirty worktree cleanup without force to fail-safe, got err=%v: %s", refusedErr, cleanRefused)
	}
	for _, ch := range wtSnap.Children {
		if msg, _, cErr := callSub(map[string]any{"action": "worktree.cleanup", "id": ch.ID, "force": true}); cErr {
			t.Errorf("force worktree cleanup failed: %s", msg)
		}
	}
}

func TestComputeCacheMetricsFourDimensions(t *testing.T) {
	sm := session.InMemory("/tmp/cache-eval", nil)
	// Turn 1: Cold start (4000 prompt tokens, 0 cached)
	_, _ = sm.AppendMessage(ai.Message{
		Role:       ai.RoleAssistant,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		StopReason: ai.StopComplete,
		Usage:      &ai.Usage{Input: 4000, Output: 100, CacheRead: 0},
	})
	// Turn 2: 3968 cached, 232 new input (4200 prompt tokens) -> noise <= 1024 -> 0 avoidable miss!
	_, _ = sm.AppendMessage(ai.Message{
		Role:       ai.RoleAssistant,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		StopReason: ai.StopComplete,
		Usage:      &ai.Usage{Input: 232, Output: 80, CacheRead: 3968},
	})
	// Turn 3: Large context (24800 cached, 200 new input = 25000 prompt tokens -> LatestHitRate = 99.2%!)
	_, _ = sm.AppendMessage(ai.Message{
		Role:       ai.RoleAssistant,
		Provider:   "deepseek",
		Model:      "deepseek-flash",
		StopReason: ai.StopComplete,
		Usage:      &ai.Usage{Input: 200, Output: 120, CacheRead: 24800},
	})

	cm := subagent.ComputeCacheMetrics(sm.Entries())
	if cm.LatestHitRate < 99.1 || cm.LatestHitRate > 99.3 {
		t.Errorf("LatestHitRate = %.2f%%, want 99.2%%", cm.LatestHitRate)
	}
	if cm.WarmCumulativeHitRate < 98.4 {
		t.Errorf("WarmCumulativeHitRate = %.2f%%, want ~98.5%%", cm.WarmCumulativeHitRate)
	}
	if cm.AvoidableMissedTokens != 0 || cm.PrefixRetentionRate != 100.0 {
		t.Errorf("expected 0 avoidable missed tokens (100%% prefix retention), got %+v", cm)
	}
}

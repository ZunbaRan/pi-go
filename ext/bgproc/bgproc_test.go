//go:build !windows

package bgproc_test

import (
	"context"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"pi-go/ext/bgproc"
	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/runtime"
)

func findTool(t *testing.T, rt *runtime.SessionRuntime, name string) agent.Tool {
	t.Helper()
	for _, tl := range rt.Agent().Tools() {
		if tl.Name == name {
			return tl
		}
	}
	t.Fatalf("tool %q not registered", name)
	return agent.Tool{}
}

func TestBgProcLifecycleDuplicateGuardRestartCrashDetectionAndShutdownCleanup(t *testing.T) {
	ctx := context.Background()
	ws := t.TempDir()
	logDir := filepath.Join(t.TempDir(), "bgproc-logs")

	ext, mgr := bgproc.NewWithManager(bgproc.Options{
		MaxProcesses:       4,
		LogDir:             logDir,
		StopGrace:          400 * time.Millisecond,
		DefaultStartupWait: 200 * time.Millisecond,
	})

	var (
		evMu   sync.Mutex
		events []bgproc.EventType
	)
	unsub := mgr.Subscribe(func(ev bgproc.ProcessEvent) {
		evMu.Lock()
		events = append(events, ev.Type)
		evMu.Unlock()
	})
	defer unsub()

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        ws,
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		NoMCP:      true,
		NoSkills:   true,
		Extensions: []extensions.InlineExtension{ext},
	})
	if err != nil {
		t.Fatal(err)
	}

	startTool := findTool(t, rt, "bg_proc_start")
	statusTool := findTool(t, rt, "bg_proc_status")
	logsTool := findTool(t, rt, "bg_proc_logs")
	stopTool := findTool(t, rt, "bg_proc_stop")

	// 1. Start a named background daemon ("watcher")
	r1, err := startTool.Execute(ctx, "c1", map[string]any{
		"name":            "watcher",
		"command":         "echo WATCHER_BANNER_V1; while true; do echo tick_v1; sleep 0.08; done",
		"startup_wait_ms": 200,
	}, nil, &agent.ToolCallContext{Cwd: ws})
	if err != nil || r1.IsError {
		t.Fatalf("bg_proc_start failed: err=%v res=%+v", err, r1)
	}
	snap1, ok := mgr.Snapshot("watcher")
	if !ok || snap1.Status != bgproc.StatusRunning || snap1.PID <= 0 {
		t.Fatalf("expected running watcher snapshot, got %+v", snap1)
	}
	if !strings.Contains(r1.Content[0].Text, "WATCHER_BANNER_V1") {
		t.Errorf("expected initial startup banner in bg_proc_start result: %s", r1.Content[0].Text)
	}

	// 2. Duplicate launch with same `name` and restart=false MUST be blocked!
	rDup, err := startTool.Execute(ctx, "c2", map[string]any{
		"name":    "watcher",
		"command": "sleep 30",
	}, nil, &agent.ToolCallContext{Cwd: ws})
	if err != nil {
		t.Fatalf("unexpected hard error on duplicate: %v", err)
	}
	if !rDup.IsError || !strings.Contains(rDup.Content[0].Text, "already running") {
		t.Errorf("expected duplicate name guard error result, got %+v", rDup)
	}

	// 3. Restart with `restart: true` MUST cleanly stop old PID and launch a fresh PID!
	oldPID := snap1.PID
	rRestart, err := startTool.Execute(ctx, "c3", map[string]any{
		"name":            "watcher",
		"command":         "echo WATCHER_BANNER_V2; while true; do sleep 0.1; done",
		"restart":         true,
		"startup_wait_ms": 200,
	}, nil, &agent.ToolCallContext{Cwd: ws})
	if err != nil || rRestart.IsError {
		t.Fatalf("restart failed: err=%v res=%+v", err, rRestart)
	}
	if kErr := syscall.Kill(oldPID, 0); kErr == nil {
		t.Errorf("expected old watcher PID %d to be terminated after restart=true", oldPID)
	}
	snap2, _ := mgr.Snapshot("watcher")
	if snap2.PID == oldPID || snap2.Status != bgproc.StatusRunning {
		t.Errorf("expected new running PID after restart, got %+v (old=%d)", snap2, oldPID)
	}

	// 4. Inspect status and logs
	stRes, err := statusTool.Execute(ctx, "c4", map[string]any{}, nil, nil)
	if err != nil || !strings.Contains(stRes.Content[0].Text, "watcher") {
		t.Errorf("bg_proc_status failed: err=%v res=%+v", err, stRes)
	}
	lgRes, err := logsTool.Execute(ctx, "c5", map[string]any{"target": "watcher", "lines": 10}, nil, nil)
	if err != nil || !strings.Contains(lgRes.Content[0].Text, "WATCHER_BANNER_V2") {
		t.Errorf("bg_proc_logs failed: err=%v res=%+v", err, lgRes)
	}

	// 5. Immediate startup crash detection (e.g. port in use)
	rCrash, err := startTool.Execute(ctx, "c6", map[string]any{
		"name":            "bad-server",
		"command":         "echo EADDRINUSE_8080 >&2; exit 98",
		"startup_wait_ms": 300,
	}, nil, &agent.ToolCallContext{Cwd: ws})
	if err != nil {
		t.Fatal(err)
	}
	if !rCrash.IsError || !strings.Contains(rCrash.Content[0].Text, "EADDRINUSE_8080") || !strings.Contains(rCrash.Content[0].Text, "Exit code: 98") {
		t.Errorf("expected immediate crash detection with stderr & exit code 98, got %+v", rCrash)
	}

	// 6. Start a second daemon to verify OnSessionShutdown (`rt.Close()`) auto-reaps running daemons,
	// while explicit `bg_proc_stop` stops "watcher" cleanly!
	_, err = stopTool.Execute(ctx, "c7", map[string]any{"target": "watcher"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if kErr := syscall.Kill(snap2.PID, 0); kErr == nil {
		t.Errorf("expected stopped watcher PID %d to be dead", snap2.PID)
	}

	_, err = startTool.Execute(ctx, "c8", map[string]any{
		"name":            "orphan-check",
		"command":         "while true; do sleep 0.1; done",
		"startup_wait_ms": 100,
	}, nil, &agent.ToolCallContext{Cwd: ws})
	if err != nil {
		t.Fatal(err)
	}
	orphanSnap, _ := mgr.Snapshot("orphan-check")

	// Verify zero system prompt mutation (KV-cache invariant) before closing
	sysCount := 0
	for _, m := range rt.Agent().Messages() {
		if m.Role == ai.RoleSystem {
			sysCount++
		}
	}
	if sysCount > 1 {
		t.Errorf("expected <= 1 system message (KV-cache invariant), got %d", sysCount)
	}

	// Closing SessionRuntime triggers OnSessionShutdown -> StopAll!
	rt.Close()

	if kErr := syscall.Kill(orphanSnap.PID, 0); kErr == nil {
		_ = syscall.Kill(orphanSnap.PID, syscall.SIGKILL)
		t.Errorf("expected OnSessionShutdown to terminate managed PID %d", orphanSnap.PID)
	}

	evMu.Lock()
	evCount := len(events)
	evMu.Unlock()
	if evCount == 0 {
		t.Errorf("expected Manager.Subscribe to receive lifecycle events")
	}
}

//go:build !windows

package tools_test

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/runtime"
	"pi-go/pkg/tools"
)

// P0 #1: Detached background child inheriting stdout/stderr (`sleep 30 & disown`) MUST NOT hang bash or leave a zombie!
func TestBashNohupDisownInheritedPipeDoesNotHangOrZombie(t *testing.T) {
	dir := t.TempDir()
	pidFile := filepath.Join(dir, "bg.pid")
	bashT := tools.NewBashTool(dir)

	start := time.Now()
	// Intentionally omit `>/dev/null 2>&1` so `sleep 30` inherits stdout & stderr pipe write ends!
	cmdStr := fmt.Sprintf("echo READY_BEFORE_BG; sleep 30 & echo $! > %q; disown; exit 0", pidFile)
	res, err := bashT.Execute(context.Background(), "p0_1", map[string]any{"command": cmdStr}, nil, nil)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("expected nil error, got %v", err)
	}

	// Clean up background sleep process at end of test
	if rawPID, rErr := os.ReadFile(pidFile); rErr == nil {
		if bgPID, pErr := strconv.Atoi(strings.TrimSpace(string(rawPID))); pErr == nil && bgPID > 0 {
			t.Cleanup(func() {
				_ = syscall.Kill(bgPID, syscall.SIGKILL)
			})
			// Confirm detached daemon was NOT killed by pipe drain!
			if kErr := syscall.Kill(bgPID, 0); kErr != nil {
				t.Errorf("expected legitimate detached background process %d to still be alive, got %v", bgPID, kErr)
			}
		}
	}

	if elapsed > 2*time.Second {
		t.Fatalf("P0 #1 regression: bash hung for %v waiting on inherited pipe!", elapsed)
	}
	txt := res.Content[0].Text
	if !strings.Contains(txt, "READY_BEFORE_BG") {
		t.Errorf("missing expected stdout before detach: %q", txt)
	}
	sc, _ := res.StructuredContent.(map[string]any)
	if sc["output_pipe_not_closed"] != true {
		t.Errorf("expected structuredContent.output_pipe_not_closed == true, got %+v", sc)
	}
}

// P0 #1b: Even a chatty detached background child continuously writing to stdout must detach at the 2s post-exit ceiling!
func TestBashChattyDetachedChildDetachesAtMaxDrainCeiling(t *testing.T) {
	dir := t.TempDir()
	pidFile := filepath.Join(dir, "chatty.pid")
	bashT := tools.NewBashTool(dir)

	start := time.Now()
	cmdStr := fmt.Sprintf("echo MAIN_DONE; (while true; do echo tick; sleep 0.04; done) & echo $! > %q; disown; exit 0", pidFile)
	res, err := bashT.Execute(context.Background(), "p0_1b", map[string]any{"command": cmdStr}, nil, nil)
	elapsed := time.Since(start)

	if rawPID, rErr := os.ReadFile(pidFile); rErr == nil {
		if bgPID, pErr := strconv.Atoi(strings.TrimSpace(string(rawPID))); pErr == nil && bgPID > 0 {
			_ = syscall.Kill(bgPID, syscall.SIGKILL)
		}
	}
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if elapsed > 4*time.Second {
		t.Fatalf("chatty background pipe holder hung bash for %v (expected ~2s max drain ceiling)", elapsed)
	}
	if !strings.Contains(res.Content[0].Text, "MAIN_DONE") {
		t.Errorf("missing MAIN_DONE in output: %q", res.Content[0].Text)
	}
}

// P0 #3a: Cancel MUST unblock immediately even when a grandchild escaped the process group via setsid() and holds stdout!
func TestBashCancelUnblocksSetsidDetachedPipeHolder(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not installed")
	}
	dir := t.TempDir()
	pidFile := filepath.Join(dir, "setsid.pid")
	bashT := tools.NewBashTool(dir)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	ready := make(chan struct{}, 1)
	// Fork a subprocess (`... & wait`) so python3 is NOT the pgrp leader and os.setsid() succeeds in escaping `-pid`!
	py := fmt.Sprintf(
		`(python3 -c 'import os, time; os.setsid(); open(%q,"w").write(str(os.getpid())); print("SETSID_LIVE", flush=True); time.sleep(30)') & wait`,
		pidFile,
	)

	done := make(chan error, 1)
	go func() {
		_, err := bashT.Execute(ctx, "p0_3a", map[string]any{"command": py}, func(partial agent.ToolResult) {
			if len(partial.Content) > 0 && strings.Contains(partial.Content[0].Text, "SETSID_LIVE") {
				select {
				case ready <- struct{}{}:
				default:
				}
			}
		}, nil)
		done <- err
	}()

	select {
	case <-ready:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for SETSID_LIVE output")
	}

	cancelStart := time.Now()
	cancel()

	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "Command aborted") {
			t.Errorf("expected Command aborted error, got %v", err)
		}
		if d := time.Since(cancelStart); d > 1500*time.Millisecond {
			t.Errorf("cancel took too long (%v) on setsid pipe holder", d)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("P0 #3 regression: cancel deadlocked on setsid grandchild holding pipe FD!")
	}

	if rawPID, rErr := os.ReadFile(pidFile); rErr == nil {
		if pid, pErr := strconv.Atoi(strings.TrimSpace(string(rawPID))); pErr == nil && pid > 0 {
			_ = syscall.Kill(pid, syscall.SIGKILL)
		}
	}
}

// P0 #3b & P0 #2: Soft SIGTERM allows graceful flush before SIGKILL, and PI_BASH_DEFAULT_TIMEOUT_SEC applies when timeout is omitted!
func TestBashSIGTERMGracefulFlushAndDefaultTimeoutEnv(t *testing.T) {
	if tools.DefaultShellTimeoutSeconds != 180.0 || tools.ResolveDefaultShellTimeoutSeconds([]string{}) != 180.0 {
		t.Fatalf("expected DefaultShellTimeoutSeconds == 180.0 (3m), got %v", tools.DefaultShellTimeoutSeconds)
	}
	dir := t.TempDir()
	flushFile := filepath.Join(dir, "flushed.txt")
	bashT := tools.NewBashTool(dir)

	script := fmt.Sprintf(`trap 'printf GRACEFUL_SIGTERM_OK > %q; exit 0' TERM; echo WAITING; while true; do sleep 0.05; done`, flushFile)
	// Omit `timeout` param — rely on PI_BASH_DEFAULT_TIMEOUT_SEC=0.3 via ToolCallContext.Env!
	_, err := bashT.Execute(context.Background(), "p0_2_3b", map[string]any{
		"command": script,
	}, nil, &agent.ToolCallContext{
		Cwd: dir,
		Env: map[string]string{"PI_BASH_DEFAULT_TIMEOUT_SEC": "0.3"},
	})
	if err == nil || !strings.Contains(err.Error(), "Command timed out after 0.3 seconds") {
		t.Fatalf("expected default timeout 0.3s error, got %v", err)
	}

	flushed, rErr := os.ReadFile(flushFile)
	if rErr != nil || string(flushed) != "GRACEFUL_SIGTERM_OK" {
		t.Errorf("P0 #3 regression: process did not receive SIGTERM grace before SIGKILL (err=%v, content=%q)", rErr, string(flushed))
	}
}

// P1 #4 + ExecuteBash Details: Multi-MB streaming output uses O(1) memory, throttles onUpdate, caps StructuredContent at 1MB, and wires ExecuteBash.FullOutputPath!
func TestBashLargeOutputBoundedStreamingThrottleAndExecuteBashDetails(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not installed")
	}
	dir := t.TempDir()
	bashT := tools.NewBashTool(dir)

	// Emit ~3.2 MiB (65,000 lines) across multiple chunks over 250ms
	cmdStr := `python3 -c '
import sys, time
line = "LOG_LINE_PAYLOAD_ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789\n"
for batch in range(5):
    sys.stdout.write(line * 13000)
    sys.stdout.flush()
    time.sleep(0.04)
print("FINAL_TAIL_MARKER_99999", flush=True)
'`
	var updateCount atomic.Int32
	res, err := bashT.Execute(context.Background(), "p1_4", map[string]any{"command": cmdStr}, func(_ agent.ToolResult) {
		updateCount.Add(1)
	}, nil)
	if err != nil {
		t.Fatalf("large output command failed: %v", err)
	}

	// With 100ms throttle over ~250ms execution, updateCount must be tiny (<= 10), never hundreds!
	if got := updateCount.Load(); got > 12 {
		t.Errorf("expected throttled onUpdate callbacks (<=12), got %d", got)
	}
	if !strings.Contains(res.Content[0].Text, "FINAL_TAIL_MARKER_99999") {
		t.Errorf("expected tail output to preserve FINAL_TAIL_MARKER_99999")
	}
	det, _ := res.Details.(map[string]any)
	fullPath, _ := det["fullOutputPath"].(string)
	if fullPath == "" {
		t.Fatalf("expected Details.fullOutputPath to be populated, got %+v", res.Details)
	}
	t.Cleanup(func() { _ = os.Remove(fullPath) })

	sc, _ := res.StructuredContent.(map[string]any)
	scOut, _ := sc["output"].(string)
	if sc["truncated"] != true || len(scOut) > 1100*1024 || !strings.Contains(scOut, "omitted") {
		t.Errorf("expected 1MB head+tail bounded StructuredContent.output, got len=%d truncated=%v", len(scOut), sc["truncated"])
	}

	// Verify SessionRuntime.ExecuteBash also receives Truncated=true, FullOutputPath, and exact non-zero ExitCode!
	rt, err := runtime.New(context.Background(), runtime.Options{
		Cwd:       dir,
		NoSession: true,
		Provider:  "deepseek",
		Model:     "deepseek-chat",
		NoMCP:     true,
		NoSkills:  true,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()

	ebRes, err := rt.ExecuteBash(context.Background(), `python3 -c 'print("X"*80000); raise SystemExit(42)'`, true)
	if err != nil {
		t.Fatal(err)
	}
	if ebRes.FullOutputPath != "" {
		t.Cleanup(func() { _ = os.Remove(ebRes.FullOutputPath) })
	}
	if !ebRes.Truncated || ebRes.FullOutputPath == "" {
		t.Errorf("expected ExecuteBash Truncated=true and non-empty FullOutputPath, got %+v", ebRes)
	}
	if ebRes.ExitCode == nil || *ebRes.ExitCode != 42 {
		t.Errorf("expected ExecuteBash ExitCode=42, got %+v", ebRes.ExitCode)
	}
}

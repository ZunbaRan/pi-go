//go:build !windows

package acp

import (
	"os/exec"
	"testing"
	"time"
)

// The process table must be read before the parent is signalled, and every
// member of the tree must be signalled, not only the direct child.
func TestTerminateProcessTreeSnapshotsBeforeSignalling(t *testing.T) {
	cmd := exec.Command("sleep", "30")
	configureProcessGroup(cmd)
	if err := cmd.Start(); err != nil {
		t.Skipf("cannot start sleep: %v", err)
	}
	exited := make(chan struct{})
	go func() {
		_ = cmd.Wait()
		close(exited)
	}()
	pid := cmd.Process.Pid

	const child, grandchild = 7_000_001, 7_000_002
	var events []string
	signalled := map[int][]bool{}
	list := func() []ProcessInfo {
		events = append(events, "list")
		return []ProcessInfo{
			{Pid: pid, Ppid: 1, Pgid: pid, Comm: "agy"},
			{Pid: child, Ppid: pid, Pgid: pid, Comm: "language_server"},
			{Pid: grandchild, Ppid: child, Pgid: child, Comm: "sh"},
			{Pid: 7_000_099, Ppid: 1, Pgid: 7_000_099, Comm: "unrelated"},
		}
	}
	send := func(p int, kill bool) error {
		events = append(events, "signal")
		signalled[p] = append(signalled[p], kill)
		return nil
	}

	terminateProcessTree(cmd, exited, 0, list, send)

	if len(events) == 0 || events[0] != "list" {
		t.Fatalf("process table must be read before any signal, got %v", events)
	}
	for _, target := range []int{-pid, child, grandchild, pid} {
		rounds := signalled[target]
		if len(rounds) != 2 || rounds[0] || !rounds[1] {
			t.Errorf("pid %d: want a TERM round then a KILL round, got %v", target, rounds)
		}
	}
	if _, hit := signalled[7_000_099]; hit {
		t.Error("an unrelated process was signalled")
	}
	select {
	case <-exited:
	case <-time.After(5 * time.Second):
		t.Fatal("the agent process was not killed")
	}
}

// A real tree: a shell with two background children. All of it must be gone
// after teardown.
func TestTerminateProcessGroupKillsRealDescendants(t *testing.T) {
	cmd := exec.Command("sh", "-c", "sleep 30 & sleep 30 & wait")
	configureProcessGroup(cmd)
	if err := cmd.Start(); err != nil {
		t.Skipf("cannot start sh: %v", err)
	}
	exited := make(chan struct{})
	go func() {
		_ = cmd.Wait()
		close(exited)
	}()
	pid := cmd.Process.Pid

	var descendants []int
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		table := listProcesses()
		if table == nil {
			_ = cmd.Process.Kill()
			t.Skip("ps is unavailable")
		}
		descendants = DescendantsOf(pid, table)
		if len(descendants) >= 2 {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if len(descendants) < 2 {
		_ = cmd.Process.Kill()
		t.Fatalf("expected 2 background children, saw %v", descendants)
	}

	terminateProcessGroup(cmd, exited, 2*time.Second)

	select {
	case <-exited:
	case <-time.After(5 * time.Second):
		t.Fatal("the shell did not exit")
	}
	deadline = time.Now().Add(5 * time.Second)
	for anyProcessAlive(descendants) && time.Now().Before(deadline) {
		time.Sleep(25 * time.Millisecond)
	}
	if anyProcessAlive(descendants) {
		t.Fatalf("descendants %v survived process-tree teardown", descendants)
	}
}

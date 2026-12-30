//go:build !windows

// Adapted from Alma (server-go/internal/acpsession/processes.go and
// processes_unix.go). Copyright (c) 2025-2026 yetone. Licensed under the MIT
// License.

package acp

import (
	"context"
	"errors"
	"os/exec"
	"syscall"
	"time"
)

// configureProcessGroup puts the child in a process group of its own so a
// tool it launches calling kill(0, ...) can never signal the host's group,
// and so the whole group can be signalled on teardown.
func configureProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

// hideChildWindow is a no-op off Windows.
func hideChildWindow(_ *exec.Cmd) {}

// listProcesses reads the process table (`ps`); nil when ps is unavailable.
func listProcesses() []ProcessInfo {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "ps", "-A", "-o", "pid=,ppid=,pgid=,comm=").Output()
	if err != nil {
		return nil
	}
	return ParsePsDetailed(string(out))
}

func osTreeSignal(pid int, kill bool) error {
	sig := syscall.SIGTERM
	if kill {
		sig = syscall.SIGKILL
	}
	return syscall.Kill(pid, sig)
}

func processAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, syscall.Signal(0))
	return err == nil || errors.Is(err, syscall.EPERM)
}

func anyProcessAlive(pids []int) bool {
	for _, pid := range pids {
		if processAlive(pid) {
			return true
		}
	}
	return false
}

// terminateProcessGroup ends cmd's whole process tree. The tree is
// snapshotted BEFORE the parent is signalled; everything in it gets SIGTERM,
// and whatever is still alive after grace gets SIGKILL (including children
// that were re-parented once the agent itself exited).
func terminateProcessGroup(cmd *exec.Cmd, exited <-chan struct{}, grace time.Duration) {
	terminateProcessTree(cmd, exited, grace, listProcesses, osTreeSignal)
}

func terminateProcessTree(cmd *exec.Cmd, exited <-chan struct{}, grace time.Duration, list func() []ProcessInfo, send TreeSignaler) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	pid := cmd.Process.Pid
	if pid <= 0 {
		return
	}
	var table []ProcessInfo
	if list != nil {
		table = list()
	}
	rootExited := false
	if exited != nil {
		select {
		case <-exited:
			rootExited = true
		default:
		}
	}
	var snap ProcessTreeSnapshot
	if rootExited {
		// The agent was already reaped: its pid may belong to someone else
		// now, so only what is still in its old process group is ours.
		snap = ProcessTreeSnapshot{Root: pid, RootExited: true}
		for _, p := range table {
			if p.Pid == pid {
				return // pid reused: nothing of ours can be told apart
			}
		}
		for _, p := range table {
			if p.Pgid == pid && p.Pid > 1 {
				snap.Members = append(snap.Members, p.Pid)
			}
		}
		if len(snap.Members) == 0 {
			return
		}
		snap.OwnGroup = true
	} else {
		snap = SnapshotProcessTree(pid, table, syscall.Getpgrp())
		if !snap.OwnGroup && pid > 1 && pid != syscall.Getpgrp() {
			// configureProcessGroup made the child a group leader even when
			// the process table could not be read.
			snap.OwnGroup = true
		}
	}
	snap.Signal(send, false)

	if grace > 0 {
		deadline := time.Now().Add(grace)
		for time.Now().Before(deadline) {
			if exited != nil {
				select {
				case <-exited:
					snap.RootExited = true
				default:
				}
			} else if !processAlive(pid) {
				snap.RootExited = true
			}
			if snap.RootExited && !anyProcessAlive(snap.Members) {
				return
			}
			time.Sleep(25 * time.Millisecond)
		}
	}
	snap.Signal(send, true)
	if !snap.RootExited {
		_ = cmd.Process.Kill()
	}
}

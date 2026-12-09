//go:build !windows

package tools

import (
	"os/exec"
	"syscall"
	"time"
)

// ConfigureProcessGroup places cmd into its own process group so signals reach the full process tree.
func ConfigureProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

func configureProcessGroup(cmd *exec.Cmd) {
	ConfigureProcessGroup(cmd)
}

// TerminateProcessGroup sends SIGTERM to the process group first, waits up to grace (or until exited closes),
// and escalates to SIGKILL to ensure stubborn descendants never linger.
func TerminateProcessGroup(cmd *exec.Cmd, exited <-chan struct{}, grace time.Duration) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	pid := cmd.Process.Pid
	if pid > 0 {
		_ = syscall.Kill(-pid, syscall.SIGTERM)
	}
	_ = cmd.Process.Signal(syscall.SIGTERM)

	if grace > 0 {
		if exited != nil {
			select {
			case <-exited:
			case <-time.After(grace):
			}
		} else {
			time.Sleep(grace)
		}
	}

	if pid > 0 {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
	}
	_ = cmd.Process.Kill()
}

func killProcessGroup(cmd *exec.Cmd) {
	TerminateProcessGroup(cmd, nil, 0)
}

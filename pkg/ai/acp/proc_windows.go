//go:build windows

// Adapted from Alma (server-go/internal/acpsession/processes.go KillPlan and
// processes_windows.go). Copyright (c) 2025-2026 yetone. Licensed under the
// MIT License.

package acp

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"syscall"
	"time"
)

// configureProcessGroup keeps the child from opening a console window.
func configureProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
}

// hideChildWindow keeps a short-lived CLI helper from flashing a console.
func hideChildWindow(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
}

// listProcesses is not needed on Windows: taskkill /T walks the tree itself.
func listProcesses() []ProcessInfo { return nil }

func osTreeSignal(pid int, _ bool) error {
	if pid <= 0 {
		return os.ErrInvalid
	}
	p, err := os.FindProcess(pid)
	if err != nil {
		return err
	}
	return p.Kill()
}

// terminateProcessGroup ends cmd's whole process tree with `taskkill /T /F`,
// which enumerates the descendants itself before the parent is terminated.
func terminateProcessGroup(cmd *exec.Cmd, exited <-chan struct{}, grace time.Duration) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	sysRoot := os.Getenv("SystemRoot")
	if sysRoot == "" {
		sysRoot = `C:\Windows`
	}
	taskkill := filepath.Join(sysRoot, "System32", "taskkill.exe")
	kill := exec.Command(taskkill, "/T", "/F", "/PID", strconv.Itoa(cmd.Process.Pid))
	hideChildWindow(kill)
	_ = kill.Run()
	if exited != nil && grace > 0 {
		select {
		case <-exited:
			return
		case <-time.After(grace):
		}
	}
	_ = cmd.Process.Kill()
}

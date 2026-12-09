//go:build windows

package tools

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"time"
)

// ConfigureProcessGroup is a no-op on Windows (process trees are terminated via taskkill /T).
func ConfigureProcessGroup(_ *exec.Cmd) {}

func configureProcessGroup(_ *exec.Cmd) {}

// TerminateProcessGroup kills the full Windows process tree using System32\taskkill.exe.
func TerminateProcessGroup(cmd *exec.Cmd, _ <-chan struct{}, _ time.Duration) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	sysRoot := os.Getenv("SystemRoot")
	if sysRoot == "" {
		sysRoot = `C:\Windows`
	}
	taskkill := filepath.Join(sysRoot, "System32", "taskkill.exe")
	_ = exec.Command(taskkill, "/T", "/F", "/PID", fmt.Sprintf("%d", cmd.Process.Pid)).Run()
	_ = cmd.Process.Kill()
}

func killProcessGroup(cmd *exec.Cmd) {
	TerminateProcessGroup(cmd, nil, 0)
}

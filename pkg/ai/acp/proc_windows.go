//go:build windows

package acp

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"time"
)

func configureProcessGroup(_ *exec.Cmd) {}

func terminateProcessGroup(cmd *exec.Cmd, _ <-chan struct{}, _ time.Duration) {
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

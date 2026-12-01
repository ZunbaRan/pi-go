package tools

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
)

const structuredOutputMaxBytes = 1024 * 1024

// BashResult matches Pi's RPC BashResult shape.
type BashResult struct {
	Output         string `json:"output"`
	ExitCode       *int   `json:"exitCode"`
	Cancelled      bool   `json:"cancelled"`
	Truncated      bool   `json:"truncated"`
	FullOutputPath string `json:"fullOutputPath,omitempty"`
}

func resolveShellArgs(shellKind, command string) (string, []string) {
	if shellKind == "powershell" {
		if p, err := exec.LookPath("pwsh"); err == nil {
			return p, []string{"-NoLogo", "-NoProfile", "-Command", command}
		}
		return "powershell", []string{"-NoLogo", "-NoProfile", "-Command", command}
	}
	if runtime.GOOS == "windows" {
		if p, err := exec.LookPath("bash.exe"); err == nil {
			return p, []string{"-c", command}
		}
		return "cmd.exe", []string{"/d", "/s", "/c", command}
	}
	if p, err := exec.LookPath("bash"); err == nil {
		return p, []string{"-c", command}
	}
	return "sh", []string{"-c", command}
}

type liveCaptureWriter struct {
	mu      sync.Mutex
	buf     bytes.Buffer
	onChunk func(delta string)
}

func (w *liveCaptureWriter) Write(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	w.mu.Lock()
	w.buf.Write(p)
	cb := w.onChunk
	w.mu.Unlock()
	if cb != nil {
		cb(string(p))
	}
	return len(p), nil
}

func (w *liveCaptureWriter) Bytes() []byte {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]byte(nil), w.buf.Bytes()...)
}

// ExecuteShellCommand runs a local shell command with process-tree cancellation and tail truncation.
func ExecuteShellCommand(
	ctx context.Context,
	shellKind, command, cwd string,
	env []string,
	timeoutSecs float64,
	onDelta func(delta string),
) (BashResult, float64, error) {
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	if st, err := os.Stat(cwd); err != nil || !st.IsDir() {
		return BashResult{}, 0, fmt.Errorf("Working directory does not exist: %s\nCannot execute %s commands.", cwd, shellKind)
	}

	execCtx := ctx
	var cancel context.CancelFunc
	timedOut := false
	var timer *time.Timer
	if timeoutSecs > 0 {
		d := time.Duration(timeoutSecs * float64(time.Second))
		execCtx, cancel = context.WithCancel(ctx)
		timer = time.AfterFunc(d, func() {
			timedOut = true
			cancel()
		})
		defer timer.Stop()
	} else {
		execCtx, cancel = context.WithCancel(ctx)
	}
	defer cancel()

	bin, args := resolveShellArgs(shellKind, command)
	cmd := exec.Command(bin, args...)
	cmd.Dir = cwd
	if len(env) > 0 {
		cmd.Env = env
	} else {
		cmd.Env = os.Environ()
	}
	configureProcessGroup(cmd)

	capture := &liveCaptureWriter{onChunk: onDelta}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return BashResult{}, 0, err
	}
	stderrPipe, err := cmd.StderrPipe()
	if err != nil {
		return BashResult{}, 0, err
	}

	started := time.Now()
	if err := cmd.Start(); err != nil {
		return BashResult{}, 0, err
	}

	doneWait := make(chan struct{})
	go func() {
		select {
		case <-execCtx.Done():
			killProcessGroup(cmd)
		case <-doneWait:
		}
	}()

	var ioWG sync.WaitGroup
	ioWG.Add(2)
	go func() {
		defer ioWG.Done()
		_, _ = io.Copy(capture, stdoutPipe)
	}()
	go func() {
		defer ioWG.Done()
		_, _ = io.Copy(capture, stderrPipe)
	}()

	ioWG.Wait()
	waitErr := cmd.Wait()
	close(doneWait)
	wallSecs := math.Round(time.Since(started).Seconds()*10) / 10

	rawBytes := capture.Bytes()
	rawText := string(rawBytes)
	trunc := TruncateTail(rawText, DefaultMaxLines, DefaultMaxBytes)
	fullPath := ""
	if trunc.Truncated {
		fullPath, _ = WriteOutputTempFile("pi-"+shellKind, ".txt", rawBytes)
	}

	if ctx.Err() != nil {
		return BashResult{
			Output:         trunc.Content,
			Cancelled:      true,
			Truncated:      trunc.Truncated,
			FullOutputPath: fullPath,
		}, wallSecs, errors.New("aborted")
	}
	if timedOut {
		return BashResult{
			Output:         trunc.Content,
			Cancelled:      true,
			Truncated:      trunc.Truncated,
			FullOutputPath: fullPath,
		}, wallSecs, fmt.Errorf("timeout:%v", timeoutSecs)
	}

	exitCode := 0
	if waitErr != nil {
		var exitErr *exec.ExitError
		if errors.As(waitErr, &exitErr) {
			exitCode = exitErr.ExitCode()
			if exitCode < 0 {
				exitCode = 1
			}
		} else {
			return BashResult{}, wallSecs, waitErr
		}
	}

	return BashResult{
		Output:         trunc.Content,
		ExitCode:       &exitCode,
		Truncated:      trunc.Truncated,
		FullOutputPath: fullPath,
	}, wallSecs, nil
}

func makeShellTool(name, shellName, snippet string, guidelines []string, defaultCwd string) agent.Tool {
	return agent.Tool{
		Name:             name,
		Label:            name,
		Description:      fmt.Sprintf("Execute a %s command in the current working directory. Returns stdout and stderr. Output is truncated to last %d lines or %dKB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.", shellName, DefaultMaxLines, DefaultMaxBytes/1024),
		PromptSnippet:    snippet,
		PromptGuidelines: guidelines,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"command": map[string]any{"type": "string", "description": "Shell command to execute"},
				"timeout": map[string]any{"type": "number", "description": "Timeout in seconds (optional)"},
			},
			"required": []any{"command"},
		},
		OutputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"output":            map[string]any{"type": "string"},
				"truncated":         map[string]any{"type": "boolean"},
				"full_output_path":  map[string]any{"type": "string"},
				"exit_code":         map[string]any{"type": "number"},
				"wall_time_seconds": map[string]any{"type": "number"},
			},
			"required": []any{"output", "truncated", "exit_code", "wall_time_seconds"},
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, onUpdate agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
			command, _ := params["command"].(string)
			timeoutSecs := 0.0
			if rawT, ok := params["timeout"]; ok && rawT != nil {
				switch tv := rawT.(type) {
				case float64:
					timeoutSecs = tv
				case int:
					timeoutSecs = float64(tv)
				}
				if timeoutSecs <= 0 {
					return agent.ToolResult{}, errors.New("Invalid timeout: must be a positive number of seconds")
				}
			}

			cwd := defaultCwd
			env := os.Environ()
			if callCtx != nil {
				if callCtx.Cwd != "" {
					cwd = callCtx.Cwd
				}
				if callCtx.SessionID != "" {
					env = append(env, "PI_SESSION_ID="+callCtx.SessionID)
				}
				if callCtx.SessionFile != "" {
					env = append(env, "PI_SESSION_FILE="+callCtx.SessionFile)
				}
				if callCtx.Model.Provider != "" {
					env = append(env, "PI_PROVIDER="+callCtx.Model.Provider, "PI_MODEL="+callCtx.Model.ID)
				}
				if callCtx.Thinking != "" {
					env = append(env, "PI_REASONING_LEVEL="+string(callCtx.Thinking))
				}
			}

			var accumMu sync.Mutex
			var accum strings.Builder
			res, wallSecs, err := ExecuteShellCommand(ctx, shellName, command, cwd, env, timeoutSecs, func(delta string) {
				if onUpdate == nil {
					return
				}
				accumMu.Lock()
				accum.WriteString(delta)
				cur := accum.String()
				accumMu.Unlock()
				t := TruncateTail(cur, DefaultMaxLines, DefaultMaxBytes)
				onUpdate(agent.TextToolResult(t.Content))
			})

			formatBody := func(emptyFallback string) string {
				txt := res.Output
				if txt == "" {
					txt = emptyFallback
				}
				if res.Truncated && res.FullOutputPath != "" {
					txt += fmt.Sprintf("\n\n[Output truncated (%s limit). Full output: %s]", FormatSize(DefaultMaxBytes), res.FullOutputPath)
				}
				return txt
			}

			if err != nil {
				body := formatBody("")
				if err.Error() == "aborted" {
					if body != "" {
						return agent.ToolResult{}, fmt.Errorf("%s\n\nCommand aborted", body)
					}
					return agent.ToolResult{}, errors.New("Command aborted")
				}
				if len(err.Error()) > 8 && err.Error()[:8] == "timeout:" {
					secs := err.Error()[8:]
					if body != "" {
						return agent.ToolResult{}, fmt.Errorf("%s\n\nCommand timed out after %s seconds", body, secs)
					}
					return agent.ToolResult{}, fmt.Errorf("Command timed out after %s seconds", secs)
				}
				return agent.ToolResult{}, err
			}

			exitCode := 0
			if res.ExitCode != nil {
				exitCode = *res.ExitCode
			}
			structOut := res.Output
			structTrunc := res.Truncated
			if res.FullOutputPath != "" {
				if fullBytes, rErr := os.ReadFile(res.FullOutputPath); rErr == nil {
					if len(fullBytes) <= structuredOutputMaxBytes {
						structOut = string(fullBytes)
						structTrunc = false
					} else {
						structOut = string(fullBytes[:structuredOutputMaxBytes])
						structTrunc = true
					}
				}
			}
			sc := map[string]any{
				"output":            structOut,
				"truncated":         structTrunc,
				"exit_code":         exitCode,
				"wall_time_seconds": wallSecs,
			}
			if structTrunc && res.FullOutputPath != "" {
				sc["full_output_path"] = res.FullOutputPath
			}

			outText := formatBody("(no output)")
			if exitCode != 0 {
				return agent.ToolResult{
					Content:           []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("%s\n\nCommand exited with code %d", outText, exitCode))},
					StructuredContent: sc,
					IsError:           true,
				}, nil
			}
			return agent.ToolResult{
				Content:           []ai.ContentBlock{ai.TextBlock(outText)},
				StructuredContent: sc,
			}, nil
		},
	}
}

// NewBashTool creates Pi's built-in "bash" tool.
func NewBashTool(defaultCwd string) agent.Tool {
	return makeShellTool(
		"bash",
		"bash",
		"Execute bash commands (ls, grep, find, etc.)",
		[]string{"You can inspect PI_* environment variables for current model and session details."},
		defaultCwd,
	)
}

// NewPowerShellTool creates Pi's built-in "powershell" tool.
func NewPowerShellTool(defaultCwd string) agent.Tool {
	return makeShellTool(
		"powershell",
		"powershell",
		"Execute PowerShell commands",
		[]string{"You can inspect PI_* environment variables for current model and session details."},
		defaultCwd,
	)
}

package tools

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
)

const (
	structuredOutputMaxBytes = 1024 * 1024

	// DefaultShellTimeoutSeconds is the safety wall-clock timeout applied when a caller omits `timeout` (180s = 3 minutes).
	// Override per-call via `timeout`, or globally via `PI_BASH_DEFAULT_TIMEOUT_SEC` (`0` disables default timeout).
	DefaultShellTimeoutSeconds = 180.0

	maxTimeoutSeconds = 2147483.0

	// Post-exit pipe drain bounds when direct shell exits while a background descendant keeps stdout/stderr open.
	postExitPipeIdleGrace = 150 * time.Millisecond
	postExitPipeMaxDrain  = 2 * time.Second
	processTermGrace      = 250 * time.Millisecond

	// ShellCommandEnvVar carries the command string for Windows bash builds (Git Bash / MSYS2 / Cygwin)
	// so commands >8KB or with newlines are never truncated by Cygwin's argv parser (Pi 1.8.0 #12340).
	ShellCommandEnvVar = "PI_BASH_COMMAND"

	// WindowsEnvCommandRunner unsets PI_BASH_COMMAND on line 1 (preserving $LINENO) and evals it safely.
	WindowsEnvCommandRunner = `: "${PI_BASH_COMMAND?pi: the command was not passed in PI_BASH_COMMAND}"; eval -- "unset PI_BASH_COMMAND; $PI_BASH_COMMAND"`
)

// BashResult matches Pi's RPC BashResult shape, augmented with pipe-drain diagnostics.
type BashResult struct {
	Output              string `json:"output"`
	ExitCode            *int   `json:"exitCode"`
	Cancelled           bool   `json:"cancelled"`
	Truncated           bool   `json:"truncated"`
	FullOutputPath      string `json:"fullOutputPath,omitempty"`
	OutputPipeNotClosed bool   `json:"outputPipeNotClosed,omitempty"`
}

type shellExecReport struct {
	result     BashResult
	truncation TruncationResult
	accum      *OutputAccumulator
	wallSecs   float64
}

// ResolveDefaultShellTimeoutSeconds reads PI_BASH_DEFAULT_TIMEOUT_SEC from env (or process environment).
// Returns DefaultShellTimeoutSeconds (180s) when unset, or 0 when explicitly set to <= 0.
func ResolveDefaultShellTimeoutSeconds(env []string) float64 {
	raw := ""
	const key = "PI_BASH_DEFAULT_TIMEOUT_SEC="
	for i := len(env) - 1; i >= 0; i-- {
		if strings.HasPrefix(env[i], key) {
			raw = strings.TrimSpace(env[i][len(key):])
			break
		}
	}
	if raw == "" {
		raw = strings.TrimSpace(os.Getenv("PI_BASH_DEFAULT_TIMEOUT_SEC"))
	}
	if raw == "" {
		return DefaultShellTimeoutSeconds
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return DefaultShellTimeoutSeconds
	}
	if v <= 0 {
		return 0
	}
	if v > maxTimeoutSeconds {
		return maxTimeoutSeconds
	}
	return v
}

var legacyWSLBashRe = regexp.MustCompile(`^[a-z]:\\windows\\(?:system32|sysnative)\\bash\.exe$`)

func normalizeWinPathLower(p string) string {
	s := strings.ReplaceAll(strings.TrimSpace(p), "/", `\`)
	for strings.Contains(s, `\\`) {
		s = strings.ReplaceAll(s, `\\`, `\`)
	}
	return strings.ToLower(strings.TrimRight(s, `\`))
}

// IsLegacyWSLBashPath reports whether path points to Windows' legacy System32/Sysnative bash.exe launcher.
func IsLegacyWSLBashPath(path string) bool {
	norm := normalizeWinPathLower(path)
	if sysRoot := os.Getenv("SystemRoot"); sysRoot != "" && len(sysRoot) >= 3 && sysRoot[1] == ':' && (sysRoot[2] == '\\' || sysRoot[2] == '/') {
		rootNorm := normalizeWinPathLower(sysRoot)
		if norm == rootNorm+`\system32\bash.exe` || norm == rootNorm+`\sysnative\bash.exe` {
			return true
		}
		return false
	}
	return legacyWSLBashRe.MatchString(norm)
}

// IsWindowsBashPath reports whether path is a Windows bash build (Git Bash, MSYS2, Cygwin)
// rather than a WindowsApps WSL Store launcher (which does not inherit Windows env vars).
func IsWindowsBashPath(path string) bool {
	if IsLegacyWSLBashPath(path) {
		return false
	}
	norm := normalizeWinPathLower(path)
	if norm == "" {
		return false
	}
	segs := strings.Split(norm, `\`)
	name := segs[len(segs)-1]
	if name != "bash.exe" && name != "bash" {
		return false
	}
	for _, seg := range segs[:len(segs)-1] {
		if seg == "windowsapps" {
			return false
		}
	}
	return true
}

func findWindowsBash() string {
	var candidates []string
	if pf := os.Getenv("ProgramFiles"); pf != "" {
		candidates = append(candidates, filepath.Join(pf, "Git", "bin", "bash.exe"))
	}
	if pf86 := os.Getenv("ProgramFiles(x86)"); pf86 != "" {
		candidates = append(candidates, filepath.Join(pf86, "Git", "bin", "bash.exe"))
	}
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return c
		}
	}
	if gitExe, err := exec.LookPath("git.exe"); err == nil {
		if out, err := exec.Command(gitExe, "var", "GIT_SHELL_PATH").Output(); err == nil {
			gitShell := strings.ReplaceAll(strings.TrimSpace(string(out)), "/", `\`)
			const suffix = `\usr\bin\sh.exe`
			if strings.HasSuffix(strings.ToLower(gitShell), suffix) {
				bash := gitShell[:len(gitShell)-len(suffix)] + `\bin\bash.exe`
				if _, err := os.Stat(bash); err == nil {
					return bash
				}
			}
		}
	}
	if p, err := exec.LookPath("bash.exe"); err == nil {
		return p
	}
	return ""
}

// PowerShellTelemetryOptOutEnvVar makes PowerShell 7 (pwsh) skip its startup telemetry, which saves
// ~25 ms of every pwsh launch (Pi 1.11.0). It is set for powershell commands unless the environment
// already sets it.
const PowerShellTelemetryOptOutEnvVar = "POWERSHELL_TELEMETRY_OPTOUT"

var (
	shellPathCacheMu sync.Mutex
	shellPathCache   = make(map[string]string)
)

// cachedShellPath returns the shell binary remembered under key while that file still exists on
// disk, and otherwise calls resolve and remembers an absolute result. Looking a shell up on Windows
// starts where.exe (and for Git outside Program Files also `git var`), which blocked every command
// for ~100 to 250 ms; the shell is looked up again only once its file is gone (Pi 1.11.0).
func cachedShellPath(key string, resolve func() string) string {
	shellPathCacheMu.Lock()
	if p, ok := shellPathCache[key]; ok {
		// Lstat: a Store (MSIX) pwsh.exe is an app execution alias that Stat may refuse to follow.
		if _, err := os.Lstat(p); err == nil {
			shellPathCacheMu.Unlock()
			return p
		}
		delete(shellPathCache, key)
	}
	shellPathCacheMu.Unlock()

	p := resolve()
	if p != "" && filepath.IsAbs(p) {
		shellPathCacheMu.Lock()
		shellPathCache[key] = p
		shellPathCacheMu.Unlock()
	}
	return p
}

func findPowerShell() string {
	if p, err := exec.LookPath("pwsh"); err == nil {
		return p
	}
	if runtime.GOOS == "windows" {
		if p, err := exec.LookPath("powershell"); err == nil {
			return p
		}
	}
	return "powershell"
}

// withPowerShellTelemetryOptOut appends POWERSHELL_TELEMETRY_OPTOUT=1 unless env already sets the
// variable (to any value; names compare case-insensitively on Windows).
func withPowerShellTelemetryOptOut(env []string) []string {
	for _, kv := range env {
		name, _, found := strings.Cut(kv, "=")
		if !found {
			continue
		}
		if name == PowerShellTelemetryOptOutEnvVar ||
			(runtime.GOOS == "windows" && strings.EqualFold(name, PowerShellTelemetryOptOutEnvVar)) {
			return env
		}
	}
	return append(env, PowerShellTelemetryOptOutEnvVar+"=1")
}

func resolveShellInvocation(shellKind, command string) (bin string, args []string, extraEnv string, stdin string) {
	if shellKind == "powershell" {
		psBin := ""
		if runtime.GOOS == "windows" {
			psBin = cachedShellPath("powershell", findPowerShell)
		} else {
			psBin = findPowerShell()
		}
		return psBin, []string{"-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command}, "", ""
	}
	if runtime.GOOS == "windows" {
		if p := cachedShellPath("bash", findWindowsBash); p != "" {
			if IsLegacyWSLBashPath(p) {
				return p, []string{"-s"}, "", command
			}
			if IsWindowsBashPath(p) {
				return p, []string{"-c", WindowsEnvCommandRunner}, ShellCommandEnvVar + "=" + command, ""
			}
			return p, []string{"-c", command}, "", ""
		}
		return "cmd.exe", []string{"/d", "/s", "/c", command}, "", ""
	}
	if _, err := os.Stat("/bin/bash"); err == nil {
		return "/bin/bash", []string{"-c", command}, "", ""
	}
	if p, err := exec.LookPath("bash"); err == nil {
		return p, []string{"-c", command}, "", ""
	}
	return "sh", []string{"-c", command}, "", ""
}

// ExecuteShellCommand runs a local shell command with process-tree cancellation, non-blocking post-exit
// pipe draining (immune to `nohup ... & disown` pipe-inheritance deadlocks & zombies), and O(1) bounded tail truncation.
// Pass timeoutSecs == 0 to use ResolveDefaultShellTimeoutSeconds(env) (180s default), or timeoutSecs < 0 for no timeout.
func ExecuteShellCommand(
	ctx context.Context,
	shellKind, command, cwd string,
	env []string,
	timeoutSecs float64,
	onDelta func(delta string),
) (BashResult, float64, error) {
	rep, err := executeShellInternal(ctx, shellKind, command, cwd, env, timeoutSecs, onDelta, nil)
	return rep.result, rep.wallSecs, err
}

func executeShellInternal(
	ctx context.Context,
	shellKind, command, cwd string,
	env []string,
	timeoutSecs float64,
	onDelta func(delta string),
	onChunkAccum func(acc *OutputAccumulator),
) (shellExecReport, error) {
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	if st, err := os.Stat(cwd); err != nil || !st.IsDir() {
		return shellExecReport{}, fmt.Errorf("Working directory does not exist: %s\nCannot execute %s commands.", cwd, shellKind)
	}
	if ctx.Err() != nil {
		return shellExecReport{result: BashResult{Cancelled: true}}, errors.New("aborted")
	}

	effectiveTimeout := timeoutSecs
	if effectiveTimeout == 0 {
		effectiveTimeout = ResolveDefaultShellTimeoutSeconds(env)
	} else if effectiveTimeout < 0 {
		effectiveTimeout = 0
	}

	execCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	var timedOut atomic.Bool
	if effectiveTimeout > 0 {
		d := time.Duration(effectiveTimeout * float64(time.Second))
		timer := time.AfterFunc(d, func() {
			timedOut.Store(true)
			cancel()
		})
		defer timer.Stop()
	}

	bin, args, extraEnv, stdinPayload := resolveShellInvocation(shellKind, command)
	cmd := exec.Command(bin, args...)
	cmd.Dir = cwd
	if len(env) > 0 {
		cmd.Env = append([]string(nil), env...)
	} else {
		cmd.Env = os.Environ()
	}
	if extraEnv != "" {
		cmd.Env = append(cmd.Env, extraEnv)
	}
	if shellKind == "powershell" {
		cmd.Env = withPowerShellTelemetryOptOut(cmd.Env)
	}
	if stdinPayload != "" {
		cmd.Stdin = strings.NewReader(stdinPayload)
	}
	configureProcessGroup(cmd)

	// Use explicit os.Pipe() (*os.File) rather than cmd.StdoutPipe()/io.Writer so Go's os/exec
	// does NOT spawn internal io.Copy goroutines that block cmd.Wait() when grandchildren inherit FDs!
	stdoutR, stdoutW, err := os.Pipe()
	if err != nil {
		return shellExecReport{}, err
	}
	stderrR, stderrW, err := os.Pipe()
	if err != nil {
		_ = stdoutR.Close()
		_ = stdoutW.Close()
		return shellExecReport{}, err
	}
	cmd.Stdout = stdoutW
	cmd.Stderr = stderrW

	started := time.Now()
	if err := cmd.Start(); err != nil {
		_ = stdoutW.Close()
		_ = stderrW.Close()
		_ = stdoutR.Close()
		_ = stderrR.Close()
		return shellExecReport{}, err
	}
	// Parent MUST close write ends immediately after fork/exec so EOF arrives when writers exit.
	_ = stdoutW.Close()
	_ = stderrW.Close()

	var closeReadOnce sync.Once
	closeReadPipes := func() {
		closeReadOnce.Do(func() {
			_ = stdoutR.Close()
			_ = stderrR.Close()
		})
	}
	defer closeReadPipes()

	accum := NewOutputAccumulator("pi-"+shellKind, DefaultMaxLines, DefaultMaxBytes)
	var lastChunkUnixNano atomic.Int64

	readPipe := func(r *os.File) {
		buf := make([]byte, 8192)
		for {
			n, rErr := r.Read(buf)
			if n > 0 {
				chunk := buf[:n]
				lastChunkUnixNano.Store(time.Now().UnixNano())
				_, _ = accum.Write(chunk)
				if onDelta != nil {
					onDelta(string(chunk))
				}
				if onChunkAccum != nil {
					onChunkAccum(accum)
				}
			}
			if rErr != nil {
				return
			}
		}
	}

	ioDone := make(chan struct{})
	var ioWG sync.WaitGroup
	ioWG.Add(2)
	go func() {
		defer ioWG.Done()
		readPipe(stdoutR)
	}()
	go func() {
		defer ioWG.Done()
		readPipe(stderrR)
	}()
	go func() {
		ioWG.Wait()
		close(ioDone)
	}()

	// Reap direct child immediately upon exit so it NEVER becomes a zombie even if a detached
	// background descendant (`nohup ... & disown`) keeps stdout/stderr FDs open!
	exitedCh := make(chan struct{})
	waitCh := make(chan error, 1)
	go func() {
		wErr := cmd.Wait()
		close(exitedCh)
		waitCh <- wErr
	}()

	stopCancelWatch := make(chan struct{})
	cancelDone := make(chan struct{})
	go func() {
		defer close(cancelDone)
		select {
		case <-execCtx.Done():
			TerminateProcessGroup(cmd, exitedCh, processTermGrace)
			// Guarantee read-pipe unblock even if a descendant escaped via setsid() into a new process group!
			closeReadPipes()
		case <-stopCancelWatch:
		}
	}()

	waitErr := <-waitCh

	var pipeNotClosed atomic.Bool
	select {
	case <-ioDone:
		// Clean EOF from all writers.
	default:
		// Direct child has exited, but an inherited background handle still holds stdout/stderr open.
		// Drain while output is actively arriving (150ms quiet idle grace), capped at 2s max post-exit drain.
		postExitStart := time.Now()
		ticker := time.NewTicker(25 * time.Millisecond)
		for {
			select {
			case <-ioDone:
				ticker.Stop()
				goto drainFinished
			case <-execCtx.Done():
				ticker.Stop()
				pipeNotClosed.Store(true)
				closeReadPipes()
				<-ioDone
				goto drainFinished
			case now := <-ticker.C:
				idle := now.Sub(postExitStart)
				if last := lastChunkUnixNano.Load(); last > 0 {
					if sinceChunk := now.Sub(time.Unix(0, last)); sinceChunk < idle {
						idle = sinceChunk
					}
				}
				if idle >= postExitPipeIdleGrace || now.Sub(postExitStart) >= postExitPipeMaxDrain {
					ticker.Stop()
					pipeNotClosed.Store(true)
					closeReadPipes()
					<-ioDone
					goto drainFinished
				}
			}
		}
	drainFinished:
	}

	close(stopCancelWatch)
	<-cancelDone

	wallSecs := math.Round(time.Since(started).Seconds()*10) / 10
	snap := accum.Finish()

	if ctx.Err() != nil {
		return shellExecReport{
			result: BashResult{
				Output:              snap.Content,
				Cancelled:           true,
				Truncated:           snap.Truncation.Truncated,
				FullOutputPath:      snap.FullOutputPath,
				OutputPipeNotClosed: pipeNotClosed.Load(),
			},
			truncation: snap.Truncation,
			accum:      accum,
			wallSecs:   wallSecs,
		}, errors.New("aborted")
	}
	if timedOut.Load() {
		var exitedPtr *int
		if !pipeNotClosed.Load() {
			// Shell itself timed out before exiting.
		} else {
			ec := 0
			if waitErr != nil {
				var exitErr *exec.ExitError
				if errors.As(waitErr, &exitErr) {
					ec = exitErr.ExitCode()
					if ec < 0 {
						ec = 1
					}
				} else {
					ec = 1
				}
			}
			exitedPtr = &ec
		}
		return shellExecReport{
			result: BashResult{
				Output:              snap.Content,
				ExitCode:            exitedPtr,
				Cancelled:           true,
				Truncated:           snap.Truncation.Truncated,
				FullOutputPath:      snap.FullOutputPath,
				OutputPipeNotClosed: pipeNotClosed.Load(),
			},
			truncation: snap.Truncation,
			accum:      accum,
			wallSecs:   wallSecs,
		}, fmt.Errorf("timeout:%v", effectiveTimeout)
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
			return shellExecReport{wallSecs: wallSecs, accum: accum}, waitErr
		}
	}

	return shellExecReport{
		result: BashResult{
			Output:              snap.Content,
			ExitCode:            &exitCode,
			Truncated:           snap.Truncation.Truncated,
			FullOutputPath:      snap.FullOutputPath,
			OutputPipeNotClosed: pipeNotClosed.Load(),
		},
		truncation: snap.Truncation,
		accum:      accum,
		wallSecs:   wallSecs,
	}, nil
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
				"timeout": map[string]any{"type": "number", "description": "Timeout in seconds (optional, defaults to 180s)"},
			},
			"required": []any{"command"},
		},
		OutputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"output":                 map[string]any{"type": "string"},
				"truncated":              map[string]any{"type": "boolean"},
				"full_output_path":       map[string]any{"type": "string"},
				"exit_code":              map[string]any{"type": "number"},
				"wall_time_seconds":      map[string]any{"type": "number"},
				"output_pipe_not_closed": map[string]any{"type": "boolean"},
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
				case int64:
					timeoutSecs = float64(tv)
				}
				if math.IsNaN(timeoutSecs) || math.IsInf(timeoutSecs, 0) || timeoutSecs <= 0 {
					return agent.ToolResult{}, errors.New("Invalid timeout: must be a positive number of seconds")
				}
				if timeoutSecs > maxTimeoutSeconds {
					return agent.ToolResult{}, fmt.Errorf("Invalid timeout: maximum is %.0f seconds", maxTimeoutSeconds)
				}
			}

			cwd := defaultCwd
			env := os.Environ()
			if callCtx != nil {
				if callCtx.Cwd != "" {
					cwd = callCtx.Cwd
				}
				for k, v := range callCtx.Env {
					env = append(env, k+"="+v)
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

			// Throttled (100ms) O(1) live streaming updater matching upstream BASH_UPDATE_THROTTLE_MS.
			var (
				updMu        sync.Mutex
				updTimer     *time.Timer
				updDirty     bool
				updClosed    bool
				lastUpdateAt time.Time
				latestAcc    *OutputAccumulator
			)
			emitThrottled := func(acc *OutputAccumulator) {
				snap := acc.Snapshot(true)
				var det map[string]any
				if snap.Truncation.Truncated {
					det = map[string]any{
						"truncation":     snap.Truncation,
						"fullOutputPath": snap.FullOutputPath,
					}
				}
				onUpdate(agent.ToolResult{
					Content: []ai.ContentBlock{ai.TextBlock(snap.Content)},
					Details: det,
				})
			}
			var chunkHook func(acc *OutputAccumulator)
			if onUpdate != nil {
				chunkHook = func(acc *OutputAccumulator) {
					var fireNow bool
					updMu.Lock()
					if !updClosed {
						latestAcc = acc
						updDirty = true
						elapsed := time.Since(lastUpdateAt)
						if lastUpdateAt.IsZero() || elapsed >= BashUpdateThrottle {
							if updTimer != nil {
								updTimer.Stop()
								updTimer = nil
							}
							updDirty = false
							lastUpdateAt = time.Now()
							fireNow = true
						} else if updTimer == nil {
							delay := BashUpdateThrottle - elapsed
							updTimer = time.AfterFunc(delay, func() {
								var accToEmit *OutputAccumulator
								updMu.Lock()
								updTimer = nil
								if !updClosed && updDirty && latestAcc != nil {
									updDirty = false
									lastUpdateAt = time.Now()
									accToEmit = latestAcc
								}
								updMu.Unlock()
								if accToEmit != nil {
									emitThrottled(accToEmit)
								}
							})
						}
					}
					updMu.Unlock()
					if fireNow {
						emitThrottled(acc)
					}
				}
			}

			rep, err := executeShellInternal(ctx, shellName, command, cwd, env, timeoutSecs, nil, chunkHook)

			updMu.Lock()
			updClosed = true
			if updTimer != nil {
				updTimer.Stop()
				updTimer = nil
			}
			updMu.Unlock()

			res := rep.result
			tr := rep.truncation

			formatBody := func(emptyFallback string) (string, map[string]any) {
				txt := res.Output
				if txt == "" {
					txt = emptyFallback
				}
				var det map[string]any
				if res.Truncated && res.FullOutputPath != "" {
					det = map[string]any{
						"truncation":     tr,
						"fullOutputPath": res.FullOutputPath,
					}
					startLine := max(1, tr.TotalLines-tr.OutputLines+1)
					endLine := tr.TotalLines
					if tr.LastLinePartial {
						txt += fmt.Sprintf("\n\n[Showing last %s of line %d. Full output: %s]", FormatSize(tr.OutputBytes), endLine, res.FullOutputPath)
					} else if tr.TruncatedBy == "lines" {
						txt += fmt.Sprintf("\n\n[Showing lines %d-%d of %d. Full output: %s]", startLine, endLine, tr.TotalLines, res.FullOutputPath)
					} else {
						txt += fmt.Sprintf("\n\n[Showing lines %d-%d of %d (%s limit). Full output: %s]", startLine, endLine, tr.TotalLines, FormatSize(DefaultMaxBytes), res.FullOutputPath)
					}
				}
				if res.OutputPipeNotClosed {
					if det == nil {
						det = make(map[string]any)
					}
					det["outputPipeNotClosed"] = true
					note := "[Note: stdout/stderr pipe remained open in a background process after shell exit; detached output capture after drain grace]"
					if txt != "" {
						txt += "\n\n" + note
					} else {
						txt = note
					}
				}
				return txt, det
			}

			if err != nil {
				body, _ := formatBody("")
				if err.Error() == "aborted" {
					if body != "" {
						return agent.ToolResult{}, fmt.Errorf("%s\n\nCommand aborted", body)
					}
					return agent.ToolResult{}, errors.New("Command aborted")
				}
				if strings.HasPrefix(err.Error(), "timeout:") {
					secs := err.Error()[len("timeout:"):]
					msg := fmt.Sprintf("Command timed out after %s seconds", secs)
					if res.ExitCode != nil {
						msg = fmt.Sprintf("Command timed out after %s seconds (shell exited with code %d after %.1fs while background child held output open)", secs, *res.ExitCode, rep.wallSecs)
					}
					if body != "" {
						return agent.ToolResult{}, fmt.Errorf("%s\n\n%s", body, msg)
					}
					return agent.ToolResult{}, errors.New(msg)
				}
				return agent.ToolResult{}, err
			}

			exitCode := 0
			if res.ExitCode != nil {
				exitCode = *res.ExitCode
			}
			var sc any
			if callCtx == nil || callCtx.Caller != "model" {
				structOut := res.Output
				structTrunc := res.Truncated
				if rep.accum != nil {
					structOut, structTrunc = rep.accum.ReadFullOutput(structuredOutputMaxBytes)
				}
				scMap := map[string]any{
					"output":            structOut,
					"truncated":         structTrunc,
					"exit_code":         exitCode,
					"wall_time_seconds": rep.wallSecs,
				}
				if structTrunc && res.FullOutputPath != "" {
					scMap["full_output_path"] = res.FullOutputPath
				}
				if res.OutputPipeNotClosed {
					scMap["output_pipe_not_closed"] = true
				}
				sc = scMap
			}

			outText, details := formatBody("(no output)")
			if exitCode != 0 {
				return agent.ToolResult{
					Content:           []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("%s\n\nCommand exited with code %d", outText, exitCode))},
					Details:           details,
					StructuredContent: sc,
					IsError:           true,
				}, nil
			}
			return agent.ToolResult{
				Content:           []ai.ContentBlock{ai.TextBlock(outText)},
				Details:           details,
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

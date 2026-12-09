// Package bgproc implements a standalone, zero-core-coupling Pi extension (`extensions.InlineExtension`)
// for managing long-running background OS processes (dev servers, watchers, tunnels, background scripts).
//
// Why `ext/bgproc` exists:
//   - Prevents LLMs from stuffing `nohup ... & disown` into synchronous `bash` calls (eliminating inherited
//     pipe hangs, working-directory drift, duplicate daemon launches, and orphaned process trees).
//   - Every managed process runs in its own isolated OS process group (`Setpgid: true` / `taskkill /T`)
//     with `/dev/null` stdin, bounded O(1) rolling memory tail + dedicated log file on disk, duplicate-name
//     idempotency guard (`restart: true` to replace), startup crash detection, and clean `SIGTERM -> SIGKILL`
//     teardown on `bg_proc_stop` or `OnSessionShutdown`.
//   - Zero `OnBeforeAgentStart` system-prompt mutation and static tool schemas -> 100% Prefix KV-Cache stability.
package bgproc

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/tools"
)

const (
	ExtensionName = "bgproc"

	DefaultMaxProcesses    = 16
	DefaultStartupWait     = 250 * time.Millisecond
	MaxStartupWait         = 5 * time.Second
	DefaultStopGrace       = 1500 * time.Millisecond
	DefaultLogTailLines    = 80
	MaxLogTailBytes        = 64 * 1024 // 64 KB bounded in-memory ring per process
	DefaultMaxLogFileBytes = 64 * 1024 * 1024
)

// ProcessStatus represents the lifecycle state of a managed OS process.
type ProcessStatus string

const (
	StatusRunning ProcessStatus = "running"
	StatusExited  ProcessStatus = "exited"
	StatusFailed  ProcessStatus = "failed"
	StatusStopped ProcessStatus = "stopped"
)

// ProcessSnapshot is an immutable, JSON-serializable view of a managed background OS process.
type ProcessSnapshot struct {
	ID          string        `json:"id"`
	Name        string        `json:"name,omitempty"`
	Command     string        `json:"command"`
	Cwd         string        `json:"cwd"`
	PID         int           `json:"pid"`
	Status      ProcessStatus `json:"status"`
	ExitCode    *int          `json:"exitCode,omitempty"`
	StartedAtMs int64         `json:"startedAtMs"`
	EndedAtMs   int64         `json:"endedAtMs,omitempty"`
	UptimeMs    int64         `json:"uptimeMs"`
	LogFile     string        `json:"logFile"`
	TotalBytes  int64         `json:"totalBytes"`
	KeepAlive   bool          `json:"keepAlive,omitempty"`
	Error       string        `json:"error,omitempty"`
}

// EventType classifies lifecycle notifications emitted to Manager.Subscribe listeners.
type EventType string

const (
	EventStarted EventType = "started"
	EventOutput  EventType = "output"
	EventExited  EventType = "exited"
	EventStopped EventType = "stopped"
)

// ProcessEvent is delivered to host UI subscribers with zero LLM token overhead.
type ProcessEvent struct {
	Type     EventType       `json:"type"`
	Snapshot ProcessSnapshot `json:"snapshot"`
	Tail     string          `json:"tail,omitempty"`
}

// Options configures the `bgproc` extension and its Manager.
type Options struct {
	// MaxProcesses caps concurrent running background processes (default: 16).
	MaxProcesses int
	// LogDir overrides where per-process log files are stored (default: <cwd>/.pi/bgproc/logs or os.TempDir()/pi-go-bgproc).
	LogDir string
	// StopGrace configures the SIGTERM grace window before SIGKILL escalation (default: 1.5s).
	StopGrace time.Duration
	// DefaultStartupWait waits briefly during bg_proc_start to catch immediate startup crashes
	// (e.g. syntax errors or EADDRINUSE) and capture initial banner logs (default: 250ms).
	DefaultStartupWait time.Duration
	// MaxLogFileBytes caps on-disk log size per process (default: 64 MiB).
	MaxLogFileBytes int64
	// Env provides extra environment variables merged into started processes.
	Env map[string]string
	// KeepOnSessionSwitch keeps running processes alive across `/new` or session switches (default: false).
	KeepOnSessionSwitch bool
}

// StartRequest describes parameters for launching a managed background OS process.
type StartRequest struct {
	Name          string
	Command       string
	Cwd           string
	Env           map[string]string
	Restart       bool
	KeepAlive     bool
	StartupWaitMs *int
}

type managedProc struct {
	mu      sync.Mutex
	snap    ProcessSnapshot
	cmd     *exec.Cmd
	exited  chan struct{}
	stopped bool

	ringBuf      []byte
	maxRingBytes int
	logFile      *os.File
	maxFileBytes int64
	writtenBytes int64
	lastEmitMs   int64
}

func (p *managedProc) writeChunk(chunk []byte) (string, ProcessSnapshot, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()

	p.snap.TotalBytes += int64(len(chunk))
	if len(chunk) >= p.maxRingBytes {
		p.ringBuf = append(p.ringBuf[:0], chunk[len(chunk)-p.maxRingBytes:]...)
	} else if len(p.ringBuf)+len(chunk) <= p.maxRingBytes {
		p.ringBuf = append(p.ringBuf, chunk...)
	} else {
		keep := p.maxRingBytes - len(chunk)
		copy(p.ringBuf, p.ringBuf[len(p.ringBuf)-keep:])
		p.ringBuf = append(p.ringBuf[:keep], chunk...)
	}

	if p.logFile != nil && p.writtenBytes < p.maxFileBytes {
		rem := p.maxFileBytes - p.writtenBytes
		toWrite := chunk
		if int64(len(toWrite)) > rem {
			toWrite = toWrite[:rem]
		}
		n, _ := p.logFile.Write(toWrite)
		p.writtenBytes += int64(n)
	}

	now := ai.NowMillis()
	shouldEmit := now-p.lastEmitMs >= 150
	var tail string
	if shouldEmit {
		p.lastEmitMs = now
		tail = tailLinesFromBytes(p.ringBuf, 12, 4096)
	}
	return tail, p.snapshotLocked(now), shouldEmit
}

func (p *managedProc) snapshotLocked(nowMs int64) ProcessSnapshot {
	s := p.snap
	if s.StartedAtMs > 0 {
		if s.Status == StatusRunning {
			if nowMs >= s.StartedAtMs {
				s.UptimeMs = nowMs - s.StartedAtMs
			}
		} else if s.EndedAtMs >= s.StartedAtMs {
			s.UptimeMs = s.EndedAtMs - s.StartedAtMs
		}
	}
	if s.ExitCode != nil {
		ec := *s.ExitCode
		s.ExitCode = &ec
	}
	return s
}

func (p *managedProc) snapshot() ProcessSnapshot {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.snapshotLocked(ai.NowMillis())
}

func (p *managedProc) tail(maxLines, maxBytes int) string {
	p.mu.Lock()
	raw := append([]byte(nil), p.ringBuf...)
	logPath := p.snap.LogFile
	p.mu.Unlock()

	if maxLines <= 0 {
		maxLines = DefaultLogTailLines
	}
	if maxBytes <= 0 || maxBytes > MaxLogTailBytes {
		maxBytes = tools.DefaultMaxBytes
	}
	// If request fits within our 64KB in-memory ring, serve directly from memory with zero disk I/O.
	if len(raw) > 0 && maxBytes <= MaxLogTailBytes {
		return tailLinesFromBytes(raw, maxLines, maxBytes)
	}
	if logPath != "" {
		if f, err := os.Open(logPath); err == nil {
			defer f.Close()
			if st, sErr := f.Stat(); sErr == nil && st.Size() > 0 {
				readLen := min(st.Size(), int64(MaxLogTailBytes))
				buf := make([]byte, readLen)
				n, _ := f.ReadAt(buf, st.Size()-readLen)
				return tailLinesFromBytes(buf[:n], maxLines, maxBytes)
			}
		}
	}
	return tailLinesFromBytes(raw, maxLines, maxBytes)
}

func tailLinesFromBytes(b []byte, maxLines, maxBytes int) string {
	start := 0
	for start < len(b) && start < 4 && (b[start]&0xc0) == 0x80 {
		start++
	}
	tr := tools.TruncateTail(string(b[start:]), maxLines, maxBytes)
	return tr.Content
}

// Manager supervises background OS processes for a Pi session and exposes programmatic Go control.
type Manager struct {
	opts Options

	mu      sync.RWMutex
	seq     atomic.Uint64
	procs   map[string]*managedProc
	order   []string
	byName  map[string]string // name -> id
	defaultCwd string

	subMu   sync.RWMutex
	nextSub int
	subs    map[int]func(ProcessEvent)
}

// New creates the `bgproc` extension (`bg_proc_start`, `bg_proc_status`, `bg_proc_logs`, `bg_proc_stop`).
func New(opts Options) extensions.InlineExtension {
	ext, _ := NewWithManager(opts)
	return ext
}

// NewWithManager returns both the `extensions.InlineExtension` and its `*Manager`.
func NewWithManager(opts Options) (extensions.InlineExtension, *Manager) {
	if opts.MaxProcesses <= 0 {
		opts.MaxProcesses = DefaultMaxProcesses
	}
	if opts.StopGrace <= 0 {
		opts.StopGrace = DefaultStopGrace
	}
	if opts.DefaultStartupWait <= 0 {
		opts.DefaultStartupWait = DefaultStartupWait
	}
	if opts.MaxLogFileBytes <= 0 {
		opts.MaxLogFileBytes = DefaultMaxLogFileBytes
	}

	mgr := &Manager{
		opts:   opts,
		procs:  make(map[string]*managedProc),
		byName: make(map[string]string),
		subs:   make(map[int]func(ProcessEvent)),
	}
	ext := extensions.NewExtension(ExtensionName, func(pi extensions.API) error {
		mgr.bind(pi)
		return nil
	})
	return ext, mgr
}

// Subscribe registers a zero-token host listener for background OS process lifecycle & output events.
func (m *Manager) Subscribe(fn func(ProcessEvent)) func() {
	if fn == nil {
		return func() {}
	}
	m.subMu.Lock()
	m.nextSub++
	id := m.nextSub
	m.subs[id] = fn
	m.subMu.Unlock()
	return func() {
		m.subMu.Lock()
		delete(m.subs, id)
		m.subMu.Unlock()
	}
}

func (m *Manager) emit(ev ProcessEvent) {
	m.subMu.RLock()
	if len(m.subs) == 0 {
		m.subMu.RUnlock()
		return
	}
	listeners := make([]func(ProcessEvent), 0, len(m.subs))
	for _, fn := range m.subs {
		listeners = append(listeners, fn)
	}
	m.subMu.RUnlock()
	for _, fn := range listeners {
		fn(ev)
	}
}

func resolveShellForBg(command string) (string, []string) {
	if runtime.GOOS == "windows" {
		if p, err := exec.LookPath("bash.exe"); err == nil {
			return p, []string{"-c", command}
		}
		return "cmd.exe", []string{"/d", "/s", "/c", command}
	}
	if _, err := os.Stat("/bin/bash"); err == nil {
		return "/bin/bash", []string{"-c", command}
	}
	if p, err := exec.LookPath("bash"); err == nil {
		return p, []string{"-c", command}
	}
	return "sh", []string{"-c", command}
}

func normalizeProcName(s string) string {
	return strings.TrimSpace(s)
}

func (m *Manager) resolveUnlocked(idOrName string) (*managedProc, bool) {
	key := strings.TrimSpace(idOrName)
	if key == "" {
		return nil, false
	}
	if p, ok := m.procs[key]; ok {
		return p, true
	}
	if id, ok := m.byName[key]; ok {
		if p, exists := m.procs[id]; exists {
			return p, true
		}
	}
	return nil, false
}

// Start launches a managed background OS process with isolated stdio and optional startup health check.
func (m *Manager) Start(ctx context.Context, req StartRequest) (ProcessSnapshot, string, error) {
	cmdText := strings.TrimSpace(req.Command)
	if cmdText == "" {
		return ProcessSnapshot{}, "", errors.New("command is required")
	}

	cwd := strings.TrimSpace(req.Cwd)
	if cwd == "" {
		m.mu.RLock()
		cwd = m.defaultCwd
		m.mu.RUnlock()
	}
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	if !filepath.IsAbs(cwd) {
		m.mu.RLock()
		base := m.defaultCwd
		m.mu.RUnlock()
		if base != "" {
			cwd = filepath.Join(base, cwd)
		} else if abs, err := filepath.Abs(cwd); err == nil {
			cwd = abs
		}
	}
	cwd = filepath.Clean(cwd)
	if st, err := os.Stat(cwd); err != nil || !st.IsDir() {
		return ProcessSnapshot{}, "", fmt.Errorf("working directory does not exist: %s", cwd)
	}

	name := normalizeProcName(req.Name)

	// Check duplicate name guard & concurrency cap.
	m.mu.RLock()
	var existingRunning *managedProc
	if name != "" {
		if oldID, ok := m.byName[name]; ok {
			if oldP, ok2 := m.procs[oldID]; ok2 && oldP.snapshot().Status == StatusRunning {
				existingRunning = oldP
			}
		}
	}
	runningCount := 0
	for _, p := range m.procs {
		if p.snapshot().Status == StatusRunning {
			runningCount++
		}
	}
	m.mu.RUnlock()

	if existingRunning != nil {
		if !req.Restart {
			s := existingRunning.snapshot()
			return s, existingRunning.tail(30, 8192), fmt.Errorf(
				"background process %q is already running (id=%s, pid=%d, cwd=%s); pass restart=true to replace it or call bg_proc_stop first",
				name, s.ID, s.PID, s.Cwd,
			)
		}
		_, _ = m.Stop(existingRunning.snapshot().ID, false)
	} else if runningCount >= m.opts.MaxProcesses {
		return ProcessSnapshot{}, "", fmt.Errorf("maximum running background processes (%d) reached; stop unused processes via bg_proc_stop", m.opts.MaxProcesses)
	}

	id := fmt.Sprintf("proc-%d", m.seq.Add(1))
	logDir := m.opts.LogDir
	if logDir == "" {
		logDir = filepath.Join(os.TempDir(), "pi-go-bgproc")
	}
	if err := os.MkdirAll(logDir, 0o700); err != nil {
		return ProcessSnapshot{}, "", fmt.Errorf("create log dir: %w", err)
	}
	logPath := filepath.Join(logDir, fmt.Sprintf("%s-%d.log", id, time.Now().UnixMilli()))
	logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0o600)
	if err != nil {
		return ProcessSnapshot{}, "", fmt.Errorf("open log file: %w", err)
	}

	bin, args := resolveShellForBg(cmdText)
	cmd := exec.Command(bin, args...)
	cmd.Dir = cwd
	env := os.Environ()
	for k, v := range m.opts.Env {
		env = append(env, k+"="+v)
	}
	for k, v := range req.Env {
		env = append(env, k+"="+v)
	}
	cmd.Env = env
	cmd.Stdin = nil // /dev/null: detached daemon never blocks waiting on terminal stdin
	tools.ConfigureProcessGroup(cmd)

	outR, outW, err := os.Pipe()
	if err != nil {
		_ = logFile.Close()
		return ProcessSnapshot{}, "", err
	}
	errR, errW, err := os.Pipe()
	if err != nil {
		_ = outR.Close()
		_ = outW.Close()
		_ = logFile.Close()
		return ProcessSnapshot{}, "", err
	}
	cmd.Stdout = outW
	cmd.Stderr = errW

	nowMs := ai.NowMillis()
	if err := cmd.Start(); err != nil {
		_ = outW.Close()
		_ = errW.Close()
		_ = outR.Close()
		_ = errR.Close()
		_ = logFile.Close()
		return ProcessSnapshot{}, "", err
	}
	_ = outW.Close()
	_ = errW.Close()

	rec := &managedProc{
		snap: ProcessSnapshot{
			ID:          id,
			Name:        name,
			Command:     cmdText,
			Cwd:         cwd,
			PID:         cmd.Process.Pid,
			Status:      StatusRunning,
			StartedAtMs: nowMs,
			LogFile:     logPath,
			KeepAlive:   req.KeepAlive,
		},
		cmd:          cmd,
		exited:       make(chan struct{}),
		maxRingBytes: MaxLogTailBytes,
		logFile:      logFile,
		maxFileBytes: m.opts.MaxLogFileBytes,
	}

	m.mu.Lock()
	m.procs[id] = rec
	m.order = append(m.order, id)
	if name != "" {
		m.byName[name] = id
	}
	m.mu.Unlock()

	var ioWG sync.WaitGroup
	ioWG.Add(2)
	pump := func(r *os.File) {
		defer ioWG.Done()
		defer r.Close()
		buf := make([]byte, 8192)
		for {
			n, rErr := r.Read(buf)
			if n > 0 {
				tail, snap, emitNow := rec.writeChunk(buf[:n])
				if emitNow {
					m.emit(ProcessEvent{Type: EventOutput, Snapshot: snap, Tail: tail})
				}
			}
			if rErr != nil {
				return
			}
		}
	}
	go pump(outR)
	go pump(errR)

	// Reaper goroutine: reaps direct shell immediately so zero zombies ever accumulate,
	// and closes pipes after a short drain if orphaned grandchildren remain after exit.
	go func() {
		wErr := cmd.Wait()
		doneIO := make(chan struct{})
		go func() {
			ioWG.Wait()
			close(doneIO)
		}()
		select {
		case <-doneIO:
		case <-time.After(300 * time.Millisecond):
			_ = outR.Close()
			_ = errR.Close()
			<-doneIO
		}

		exitCode := 0
		if wErr != nil {
			var exitErr *exec.ExitError
			if errors.As(wErr, &exitErr) {
				exitCode = exitErr.ExitCode()
				if exitCode < 0 {
					exitCode = 1
				}
			} else {
				exitCode = 1
			}
		}

		endMs := ai.NowMillis()
		rec.mu.Lock()
		if rec.logFile != nil {
			_ = rec.logFile.Close()
			rec.logFile = nil
		}
		rec.snap.EndedAtMs = endMs
		rec.snap.ExitCode = &exitCode
		evType := EventExited
		switch {
		case rec.stopped:
			rec.snap.Status = StatusStopped
			evType = EventStopped
		case exitCode != 0:
			rec.snap.Status = StatusFailed
			if wErr != nil {
				rec.snap.Error = wErr.Error()
			}
		default:
			rec.snap.Status = StatusExited
		}
		finalSnap := rec.snapshotLocked(endMs)
		finalTail := tailLinesFromBytes(rec.ringBuf, 20, 8192)
		rec.mu.Unlock()

		close(rec.exited)
		m.emit(ProcessEvent{Type: evType, Snapshot: finalSnap, Tail: finalTail})
	}()

	m.emit(ProcessEvent{Type: EventStarted, Snapshot: rec.snapshot()})

	waitDur := m.opts.DefaultStartupWait
	if req.StartupWaitMs != nil {
		ms := *req.StartupWaitMs
		if ms <= 0 {
			waitDur = 0
		} else {
			waitDur = min(time.Duration(ms)*time.Millisecond, MaxStartupWait)
		}
	}
	if waitDur > 0 {
		select {
		case <-rec.exited:
		case <-time.After(waitDur):
		case <-ctx.Done():
		}
	}

	return rec.snapshot(), rec.tail(40, 16384), nil
}

// Snapshot returns the current status of a single managed process by ID or name.
func (m *Manager) Snapshot(idOrName string) (ProcessSnapshot, bool) {
	m.mu.RLock()
	p, ok := m.resolveUnlocked(idOrName)
	m.mu.RUnlock()
	if !ok {
		return ProcessSnapshot{}, false
	}
	return p.snapshot(), true
}

// List returns snapshots of all managed processes in creation order.
func (m *Manager) List() []ProcessSnapshot {
	m.mu.RLock()
	procs := make([]*managedProc, 0, len(m.order))
	for _, id := range m.order {
		if p, ok := m.procs[id]; ok {
			procs = append(procs, p)
		}
	}
	m.mu.RUnlock()

	out := make([]ProcessSnapshot, 0, len(procs))
	for _, p := range procs {
		out = append(out, p.snapshot())
	}
	return out
}

// Logs returns the bounded tail output of a managed process by ID or name.
func (m *Manager) Logs(idOrName string, maxLines int) (ProcessSnapshot, string, error) {
	m.mu.RLock()
	p, ok := m.resolveUnlocked(idOrName)
	m.mu.RUnlock()
	if !ok {
		return ProcessSnapshot{}, "", fmt.Errorf("background process %q not found", idOrName)
	}
	return p.snapshot(), p.tail(maxLines, tools.DefaultMaxBytes), nil
}

// Stop terminates a managed process group (`SIGTERM -> grace -> SIGKILL`, or immediate `SIGKILL` when force=true).
func (m *Manager) Stop(idOrName string, force bool) (ProcessSnapshot, error) {
	m.mu.RLock()
	p, ok := m.resolveUnlocked(idOrName)
	m.mu.RUnlock()
	if !ok {
		return ProcessSnapshot{}, fmt.Errorf("background process %q not found", idOrName)
	}

	p.mu.Lock()
	if p.snap.Status != StatusRunning {
		snap := p.snapshotLocked(ai.NowMillis())
		p.mu.Unlock()
		return snap, nil
	}
	p.stopped = true
	cmd := p.cmd
	exited := p.exited
	p.mu.Unlock()

	grace := m.opts.StopGrace
	if force {
		grace = 0
	}
	tools.TerminateProcessGroup(cmd, exited, grace)
	select {
	case <-exited:
	case <-time.After(1 * time.Second):
	}
	return p.snapshot(), nil
}

// StopAll terminates running managed processes (skipping KeepAlive processes unless includeKeepAlive is true).
func (m *Manager) StopAll(force, includeKeepAlive bool) []ProcessSnapshot {
	m.mu.RLock()
	var targets []*managedProc
	for _, id := range m.order {
		if p, ok := m.procs[id]; ok {
			s := p.snapshot()
			if s.Status == StatusRunning && (includeKeepAlive || !s.KeepAlive) {
				targets = append(targets, p)
			}
		}
	}
	m.mu.RUnlock()

	var wg sync.WaitGroup
	results := make([]ProcessSnapshot, len(targets))
	for i, t := range targets {
		wg.Add(1)
		go func(idx int, proc *managedProc) {
			defer wg.Done()
			snap, _ := m.Stop(proc.snapshot().ID, force)
			results[idx] = snap
		}(i, t)
	}
	wg.Wait()
	return results
}

func (m *Manager) bind(pi extensions.API) {
	m.registerTools(pi)

	pi.OnSessionStart(func(ctx extensions.Context, _ extensions.SessionStartEvent) error {
		m.mu.Lock()
		m.defaultCwd = ctx.Cwd()
		m.mu.Unlock()
		return nil
	})

	pi.OnSessionSwitch(func(ctx extensions.Context, _ extensions.SessionSwitchEvent) error {
		m.mu.Lock()
		m.defaultCwd = ctx.Cwd()
		m.mu.Unlock()
		if !m.opts.KeepOnSessionSwitch {
			m.StopAll(false, false)
		}
		return nil
	})

	pi.OnSessionShutdown(func(_ extensions.Context, _ extensions.SessionShutdownEvent) error {
		m.StopAll(false, false)
		return nil
	})
}

func (m *Manager) registerTools(pi extensions.API) {
	// 1. bg_proc_start
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          "bg_proc_start",
			Label:         "bg_proc_start",
			Description:   "Start a long-running background OS process (dev server, watcher, daemon, script) in an isolated process group with dedicated log capture and zero pipe coupling to foreground bash.",
			PromptSnippet: "Start a managed background OS process (dev servers, watchers, daemons) instead of `nohup ... &`",
			PromptGuidelines: []string{
				"Never use `nohup ... &` or `& disown` inside `bash` for long-running servers or daemons; always use `bg_proc_start` so output pipes never block and the process can be inspected and stopped cleanly.",
			},
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{
						"type":        "string",
						"description": "Shell command to run in the background",
					},
					"name": map[string]any{
						"type":        "string",
						"description": "Optional unique logical name (e.g. 'dev-server'). Prevents duplicate launches unless restart=true.",
					},
					"cwd": map[string]any{
						"type":        "string",
						"description": "Optional working directory (relative to workspace or absolute)",
					},
					"restart": map[string]any{
						"type":        "boolean",
						"description": "If true and a process with the same `name` is already running, stop it first and start a fresh instance.",
					},
					"startup_wait_ms": map[string]any{
						"type":        "number",
						"description": "Optional startup observation window in ms (0-5000, default 250) to catch immediate crashes and initial logs.",
					},
					"keep_alive": map[string]any{
						"type":        "boolean",
						"description": "If true, keep the process running across session shutdown unless explicitly stopped.",
					},
				},
				"required": []any{"command"},
			},
		},
		ExecuteWithContext: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, extCtx extensions.ToolContext) (agent.ToolResult, error) {
			cmdStr, _ := params["command"].(string)
			name, _ := params["name"].(string)
			cwdParam, _ := params["cwd"].(string)
			restart, _ := params["restart"].(bool)
			keepAlive, _ := params["keep_alive"].(bool)
			var waitPtr *int
			if rawW, ok := params["startup_wait_ms"]; ok && rawW != nil {
				w := intFromAny(rawW, 250)
				waitPtr = &w
			}

			baseCwd := extCtx.Cwd()
			useCwd := strings.TrimSpace(cwdParam)
			if useCwd == "" {
				useCwd = baseCwd
			} else if !filepath.IsAbs(useCwd) && baseCwd != "" {
				useCwd = filepath.Join(baseCwd, useCwd)
			}

			snap, tail, err := m.Start(ctx, StartRequest{
				Name:          name,
				Command:       cmdStr,
				Cwd:           useCwd,
				Restart:       restart,
				KeepAlive:     keepAlive,
				StartupWaitMs: waitPtr,
			})
			if err != nil {
				if snap.ID != "" {
					return agent.ToolResult{
						Content: []ai.ContentBlock{ai.TextBlock(formatProcSummary(snap, tail) + "\n\nError: " + err.Error())},
						Details: snap,
						IsError: true,
					}, nil
				}
				return agent.ToolResult{}, err
			}

			isErr := snap.Status == StatusFailed
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(formatProcSummary(snap, tail))},
				Details: snap,
				IsError: isErr,
			}, nil
		},
	})

	// 2. bg_proc_status
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          "bg_proc_status",
			Label:         "bg_proc_status",
			Description:   "Inspect the live status, PID, uptime, exit code, and log file path of one or all managed background OS processes.",
			PromptSnippet: "Check status of managed background OS processes",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"target": map[string]any{
						"type":        "string",
						"description": "Optional process ID (e.g. 'proc-1') or logical name (e.g. 'dev-server'). Omit to list all.",
					},
				},
			},
		},
		ExecuteWithContext: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ extensions.ToolContext) (agent.ToolResult, error) {
			target, _ := params["target"].(string)
			target = strings.TrimSpace(target)
			if target != "" {
				snap, tail, err := m.Logs(target, 20)
				if err != nil {
					return agent.ToolResult{}, err
				}
				return agent.ToolResult{
					Content: []ai.ContentBlock{ai.TextBlock(formatProcSummary(snap, tail))},
					Details: snap,
				}, nil
			}
			list := m.List()
			if len(list) == 0 {
				return agent.TextToolResult("No managed background processes in this session."), nil
			}
			var buf bytes.Buffer
			for i, s := range list {
				if i > 0 {
					buf.WriteByte('\n')
				}
				label := s.ID
				if s.Name != "" {
					label = fmt.Sprintf("%s (%s)", s.ID, s.Name)
				}
				exitInfo := ""
				if s.ExitCode != nil {
					exitInfo = fmt.Sprintf(" exit=%d", *s.ExitCode)
				}
				fmt.Fprintf(&buf, "- %s [%s] pid=%d uptime=%dms%s cwd=%s cmd=%q log=%s",
					label, s.Status, s.PID, s.UptimeMs, exitInfo, s.Cwd, s.Command, s.LogFile)
			}
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(buf.String())},
				Details: slices.Clone(list),
			}, nil
		},
	})

	// 3. bg_proc_logs
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          "bg_proc_logs",
			Label:         "bg_proc_logs",
			Description:   "Read recent stdout/stderr output lines from a managed background OS process.",
			PromptSnippet: "Read recent logs of a managed background OS process",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"target": map[string]any{
						"type":        "string",
						"description": "Process ID (e.g. 'proc-1') or logical name (e.g. 'dev-server')",
					},
					"lines": map[string]any{
						"type":        "number",
						"description": "Maximum tail lines to return (default: 80, max: 1000)",
					},
				},
				"required": []any{"target"},
			},
		},
		ExecuteWithContext: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ extensions.ToolContext) (agent.ToolResult, error) {
			target, _ := params["target"].(string)
			lines := clamp(intFromAny(params["lines"], DefaultLogTailLines), 1, 1000)
			snap, tail, err := m.Logs(target, lines)
			if err != nil {
				return agent.ToolResult{}, err
			}
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(formatProcSummary(snap, tail))},
				Details: snap,
			}, nil
		},
	})

	// 4. bg_proc_stop
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          "bg_proc_stop",
			Label:         "bg_proc_stop",
			Description:   "Stop a managed background OS process (or all running processes) cleanly via process-group SIGTERM followed by SIGKILL escalation.",
			PromptSnippet: "Stop one or all managed background OS processes",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"target": map[string]any{
						"type":        "string",
						"description": "Process ID or logical name to stop (required unless all=true)",
					},
					"all": map[string]any{
						"type":        "boolean",
						"description": "Stop all running managed background processes",
					},
					"force": map[string]any{
						"type":        "boolean",
						"description": "Send SIGKILL immediately without waiting for graceful SIGTERM shutdown",
					},
				},
			},
		},
		ExecuteWithContext: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ extensions.ToolContext) (agent.ToolResult, error) {
			target, _ := params["target"].(string)
			all, _ := params["all"].(bool)
			force, _ := params["force"].(bool)
			if all {
				stopped := m.StopAll(force, true)
				return agent.ToolResult{
					Content: []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("Stopped %d managed background process(es).", len(stopped)))},
					Details: stopped,
				}, nil
			}
			if strings.TrimSpace(target) == "" {
				return agent.ToolResult{}, errors.New("provide either `target` (process id or name) or `all: true`")
			}
			snap, err := m.Stop(target, force)
			if err != nil {
				return agent.ToolResult{}, err
			}
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("Process %s (%s, pid=%d) -> %s", snap.ID, snap.Name, snap.PID, snap.Status))},
				Details: snap,
			}, nil
		},
	})
}

func formatProcSummary(s ProcessSnapshot, tail string) string {
	var sb strings.Builder
	label := s.ID
	if s.Name != "" {
		label = fmt.Sprintf("%s (%q)", s.ID, s.Name)
	}
	fmt.Fprintf(&sb, "Process %s [%s] pid=%d uptime=%dms\n", label, s.Status, s.PID, s.UptimeMs)
	fmt.Fprintf(&sb, "Cwd: %s\nCommand: %s\nLog file: %s (%s written)", s.Cwd, s.Command, s.LogFile, tools.FormatSize(int(s.TotalBytes)))
	if s.ExitCode != nil {
		fmt.Fprintf(&sb, "\nExit code: %d", *s.ExitCode)
	}
	if s.Error != "" {
		fmt.Fprintf(&sb, "\nError: %s", s.Error)
	}
	if strings.TrimSpace(tail) != "" {
		fmt.Fprintf(&sb, "\n\nRecent output:\n%s", strings.TrimRight(tail, "\n"))
	} else {
		sb.WriteString("\n\nRecent output: (empty)")
	}
	return sb.String()
}

func intFromAny(v any, def int) int {
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	case int64:
		return int(n)
	default:
		return def
	}
}

func clamp(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

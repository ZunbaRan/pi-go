// Package sdk exposes a clean, in-process Go embedding API for pi-go,
// including a Backend adapter directly matching agent-lite's agent.Backend
// lifecycle and event stream with zero Node.js, zero child processes, and
// optional zero-socket in-memory MCP servers.
package sdk

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"maps"
	"slices"
	"strings"
	"sync"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/mcp"
	"pi-go/pkg/runtime"
	"pi-go/pkg/skills"
)

// Status represents the in-process backend lifecycle state (matching agent-lite's agent.Status).
type Status string

const (
	Starting Status = "starting"
	Ready    Status = "ready"
	Busy     Status = "busy"
	Offline  Status = "offline"
)

// EventKind names a high-level SDK Event (matching agent-lite's agent.EventKind).
type EventKind string

const (
	TextDelta       EventKind = "text_delta"
	ThinkDelta      EventKind = "think_delta"
	ToolStart       EventKind = "tool_start"
	ToolEnd         EventKind = "tool_end"
	QueuedTurnStart EventKind = "queued_turn_start"
	TurnDone        EventKind = "turn_done"
	Error           EventKind = "error"
	Retrying        EventKind = "retrying"
	StatusChg       EventKind = "status"
)

// Event represents a high-level streaming update for UI/host consumers.
type Event struct {
	Kind    EventKind
	Text    string
	Tool    string
	ToolID  string
	Args    string
	Result  string
	Details any
	IsError bool
	Aborted bool
	Status  Status
}

// Config configures an embedded in-process Backend.
type Config struct {
	AgentDir            string
	Cwd                 string
	SessionDir          string
	NoSession           bool
	Provider            string // e.g. "deepseek"
	Model               string // e.g. "deepseek-v4-flash" or "deepseek-flash"
	Thinking            string // e.g. "off", "low", "medium", "high"
	APIKey              string
	SystemPrompt        string
	AppendSystemPrompts []string
	BuiltinTools        bool // false (default for embedded apps like agent-lite) -> NoBuiltinTools=true
	NoContextFiles      bool
	NoSkills            bool
	SkillPaths          []string
	NoPromptTemplates   bool
	PromptPaths         []string
	NoExtensions        bool
	Extensions          []extensions.InlineExtension
	AutoResizeImages    *bool
	Env                 map[string]string
	CustomTools         []agent.Tool
	// InMemoryMCPServers binds in-process *mcp.Server instances directly over memory pipes!
	InMemoryMCPServers map[string]*gomcp.Server
	// ExtraMCPEntries allows full per-server exposure ("direct", "codemode", "deferred") customization.
	ExtraMCPEntries      []mcp.ServerEntry
	AutoEnableCodemode   *bool
	CodemodeMode         string // "on" (default) or "only"
	CodemodeInlineBudget *int
	StreamFn             ai.StreamFn
	Registry           *ai.Registry
	BeforeStart        func() error
	// TrimToolPrefix optionally strips a namespace prefix (e.g. "mcp__lite__") on ToolStart/ToolEnd events.
	TrimToolPrefix            string
	SkipRemainingToolsOnSteer bool
	MaxTurns                  int
	Logf                      func(format string, args ...any)
}

// Backend runs pi-go completely in-process behind a thread-safe channel/method API.
type Backend struct {
	mu           sync.Mutex
	emitMu       sync.RWMutex
	cfg          Config
	rt           *runtime.SessionRuntime
	unsub        func()
	status       Status
	busy         bool
	turnDepth    int
	closed       bool
	eventsClosed bool
	events       chan Event
}

// New creates an embedded Backend; call Start() to initialize its runtime and connect MCP servers.
func New(cfg Config) *Backend {
	if cfg.Logf == nil {
		cfg.Logf = log.Printf
	}
	return &Backend{
		cfg:    cfg,
		status: Starting,
		events: make(chan Event, 1024),
	}
}

// Start initializes the underlying SessionRuntime and transitions Status to Ready.
func (b *Backend) Start(ctx context.Context) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.startLocked(ctx)
}

func (b *Backend) startLocked(ctx context.Context) error {
	if b.cfg.BeforeStart != nil {
		if err := b.cfg.BeforeStart(); err != nil {
			b.setStatusLocked(Offline)
			return err
		}
	}
	b.setStatusLocked(Starting)

	var extraMCP []mcp.ServerEntry
	for _, name := range slices.Sorted(maps.Keys(b.cfg.InMemoryMCPServers)) {
		srv := b.cfg.InMemoryMCPServers[name]
		if srv == nil {
			continue
		}
		extraMCP = append(extraMCP, mcp.ServerEntry{
			Name: name,
			Config: mcp.ServerConfig{
				InMemoryServer: srv,
				Exposure:       agent.ExposureDirect,
			},
		})
	}
	extraMCP = append(extraMCP, b.cfg.ExtraMCPEntries...)

	envCopy := make(map[string]string, len(b.cfg.Env))
	for k, v := range b.cfg.Env {
		envCopy[k] = v
	}

	rtOpts := runtime.Options{
		Cwd:                 b.cfg.Cwd,
		AgentDir:            b.cfg.AgentDir,
		SessionDir:          b.cfg.SessionDir,
		NoSession:           b.cfg.NoSession,
		Provider:            b.cfg.Provider,
		Model:               b.cfg.Model,
		APIKey:              b.cfg.APIKey,
		ThinkingLevel:       ai.ThinkingLevel(b.cfg.Thinking),
		SystemPrompt:        b.cfg.SystemPrompt,
		HasSystemPromptFlag: b.cfg.SystemPrompt != "",
		AppendSystemPrompts: b.cfg.AppendSystemPrompts,
		NoBuiltinTools:      !b.cfg.BuiltinTools,
		NoContextFiles:      b.cfg.NoContextFiles,
		NoSkills:            b.cfg.NoSkills,
		SkillPaths:          b.cfg.SkillPaths,
		NoPromptTemplates:   b.cfg.NoPromptTemplates,
		PromptPaths:         b.cfg.PromptPaths,
		NoExtensions:        b.cfg.NoExtensions,
		Extensions:          b.cfg.Extensions,
		AutoResizeImages:    b.cfg.AutoResizeImages,
		CustomTools:         b.cfg.CustomTools,
		ExtraMCPEntries:      extraMCP,
		AutoEnableCodemode:   b.cfg.AutoEnableCodemode,
		CodemodeMode:         b.cfg.CodemodeMode,
		CodemodeInlineBudget: b.cfg.CodemodeInlineBudget,
		StreamFn:             b.cfg.StreamFn,
		Registry:                  b.cfg.Registry,
		SkipRemainingToolsOnSteer: b.cfg.SkipRemainingToolsOnSteer,
		MaxTurns:                  b.cfg.MaxTurns,
		Env:                       envCopy,
	}

	rt, err := runtime.New(ctx, rtOpts)
	if err != nil {
		b.setStatusLocked(Offline)
		return err
	}
	b.rt = rt
	b.busy = false
	for _, d := range rt.Diagnostics() {
		kind := d.Type
		if kind == "" {
			kind = "warning"
		}
		if d.Path != "" && !strings.Contains(d.Message, d.Path) {
			b.cfg.Logf("pi-go sdk: startup %s (%s): %s", kind, d.Path, d.Message)
		} else {
			b.cfg.Logf("pi-go sdk: startup %s: %s", kind, d.Message)
		}
	}
	b.unsub = rt.Subscribe(b.handleSessionEvent)
	b.setStatusLocked(Ready)
	return nil
}

func (b *Backend) setStatusLocked(s Status) {
	if b.status == s {
		return
	}
	b.status = s
	b.emit(Event{Kind: StatusChg, Status: s})
}

func (b *Backend) emit(e Event) {
	b.emitMu.RLock()
	defer b.emitMu.RUnlock()
	if b.eventsClosed {
		return
	}
	select {
	case b.events <- e:
	default:
		b.cfg.Logf("pi-go sdk: event channel full, dropping %s", e.Kind)
	}
}

func (b *Backend) handleSessionEvent(sev runtime.SessionEvent) {
	if sev.AgentEvent != nil {
		ev := sev.AgentEvent
		switch ev.Type {
		case agent.EventAgentStart:
			b.mu.Lock()
			b.busy = true
			b.turnDepth = 0
			if !b.closed {
				b.setStatusLocked(Busy)
			}
			b.mu.Unlock()

		case agent.EventTurnStart:
			b.mu.Lock()
			b.turnDepth++
			b.mu.Unlock()

		case agent.EventMessageStart:
			if ev.Message != nil && ev.Message.Role == ai.RoleUser {
				b.mu.Lock()
				depth := b.turnDepth
				b.mu.Unlock()
				if depth >= 1 {
					b.emit(Event{Kind: QueuedTurnStart, Text: ev.Message.TextContent()})
				}
			}

		case agent.EventMessageUpdate:
			if ev.AssistantMessageEvent != nil && ev.AssistantMessageEvent.Delta != "" {
				switch ev.AssistantMessageEvent.Type {
				case ai.AssistantEventTextDelta:
					b.emit(Event{Kind: TextDelta, Text: ev.AssistantMessageEvent.Delta})
				case ai.AssistantEventThinkingDelta:
					b.emit(Event{Kind: ThinkDelta, Text: ev.AssistantMessageEvent.Delta})
				}
			}

		case agent.EventMessageEnd:
			if ev.Message != nil && ev.Message.Role == ai.RoleAssistant && ev.Message.StopReason == ai.StopError {
				b.emit(Event{Kind: Error, Text: FriendlyError(ev.Message.ErrorMessage)})
			}

		case agent.EventToolExecutionStart:
			argsJSON, _ := json.Marshal(ev.Args)
			toolName := ev.ToolName
			if b.cfg.TrimToolPrefix != "" {
				toolName = strings.TrimPrefix(toolName, b.cfg.TrimToolPrefix)
			}
			b.emit(Event{
				Kind:   ToolStart,
				Tool:   toolName,
				ToolID: ev.ToolCallID,
				Args:   clipStr(string(argsJSON), 4000),
			})

		case agent.EventToolExecutionEnd:
			toolName := ev.ToolName
			if b.cfg.TrimToolPrefix != "" {
				toolName = strings.TrimPrefix(toolName, b.cfg.TrimToolPrefix)
			}
			resText := ""
			var resDetails any
			if ev.Result != nil {
				var sb strings.Builder
				for _, c := range ev.Result.Content {
					if c.Type == ai.ContentText {
						sb.WriteString(c.Text)
					}
				}
				resText = clipStr(sb.String(), 4000)
				resDetails = ev.Result.Details
			}
			b.emit(Event{
				Kind:    ToolEnd,
				Tool:    toolName,
				ToolID:  ev.ToolCallID,
				Result:  resText,
				Details: resDetails,
				IsError: ev.IsError,
			})
		}
		return
	}

	switch runtime.SessionEventType(sev.Type) {
	case runtime.EventAutoRetryStart:
		b.emit(Event{Kind: Retrying, Text: FriendlyError(sev.ErrorMessage)})
	case runtime.EventAutoRetryEnd:
		if !sev.Success {
			b.emit(Event{Kind: Error, Text: FriendlyError(sev.FinalError)})
		}
	case runtime.EventAgentSettled:
		b.mu.Lock()
		b.busy = false
		b.turnDepth = 0
		if !b.closed {
			b.setStatusLocked(Ready)
		}
		b.mu.Unlock()
		b.emit(Event{Kind: TurnDone, Aborted: sev.Aborted})
	}
}

// Runtime returns the underlying *runtime.SessionRuntime for advanced session/tree operations.
func (b *Backend) Runtime() *runtime.SessionRuntime {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.rt
}

// Prompt sends a user message asynchronously (or queues it as a follow-up while busy).
func (b *Backend) Prompt(text string) error {
	b.mu.Lock()
	rt := b.rt
	st := b.status
	busy := b.busy
	b.mu.Unlock()
	if st == Offline || rt == nil {
		return errors.New("agent is offline")
	}
	behavior := ""
	if busy || rt.IsStreaming() {
		behavior = "followUp"
	}

	preflightCh := make(chan error, 1)
	go func() {
		_, err := rt.Prompt(context.Background(), text, runtime.PromptOptions{
			StreamingBehavior: behavior,
			OnPreflight: func(_ runtime.PromptDisposition) {
				preflightCh <- nil
			},
		})
		select {
		case preflightCh <- err:
		default:
		}
	}()
	return <-preflightCh
}

// Continue resumes an interrupted session branch whose tail ends with a RoleUser
// or RoleToolResult message without appending a duplicate user prompt.
func (b *Backend) Continue() error {
	b.mu.Lock()
	rt := b.rt
	st := b.status
	b.mu.Unlock()
	if st == Offline || rt == nil {
		return errors.New("agent is offline")
	}
	preflightCh := make(chan error, 1)
	go func() {
		err := rt.Continue(context.Background(), func() {
			preflightCh <- nil
		})
		select {
		case preflightCh <- err:
		default:
		}
	}()
	return <-preflightCh
}

// Abort cancels the active run.
func (b *Backend) Abort() error {
	b.mu.Lock()
	rt := b.rt
	b.mu.Unlock()
	if rt == nil {
		return errors.New("agent is offline")
	}
	rt.Abort(context.Background())
	return nil
}

// NewSession starts a fresh session.
func (b *Backend) NewSession() error {
	b.mu.Lock()
	rt := b.rt
	b.mu.Unlock()
	if rt == nil {
		return errors.New("agent is offline")
	}
	return rt.NewSession(context.Background(), "")
}

// SetModel switches model and/or thinking level.
func (b *Backend) SetModel(model, thinking string) error {
	b.mu.Lock()
	rt := b.rt
	prov := b.cfg.Provider
	b.mu.Unlock()
	if rt == nil {
		return errors.New("agent is offline")
	}
	if model != "" {
		targetProv := prov
		if slash := strings.IndexByte(model, '/'); slash > 0 {
			if _, hasP := rt.Registry().Provider(model[:slash]); hasP {
				targetProv = model[:slash]
				model = model[slash+1:]
			}
		}
		resolved, err := rt.SetModel(targetProv, model)
		if err != nil {
			return err
		}
		b.mu.Lock()
		b.cfg.Provider = resolved.Provider
		b.cfg.Model = resolved.ID
		b.mu.Unlock()
	}
	if thinking != "" {
		rt.SetThinkingLevel(ai.ThinkingLevel(thinking))
		b.mu.Lock()
		b.cfg.Thinking = thinking
		b.mu.Unlock()
	}
	return nil
}

// SetEnv updates an environment variable both for future restarts and the active runtime.
func (b *Backend) SetEnv(k, v string) {
	b.mu.Lock()
	if b.cfg.Env == nil {
		b.cfg.Env = make(map[string]string)
	}
	b.cfg.Env[k] = v
	rt := b.rt
	b.mu.Unlock()
	if rt != nil {
		rt.SetEnv(k, v)
	}
}

// Events returns the ordered channel of high-level backend events.
func (b *Backend) Events() <-chan Event { return b.events }

// Status returns the current backend status.
func (b *Backend) Status() Status {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.status
}

// Diagnostics returns startup and resource-loading diagnostics from the active runtime.
func (b *Backend) Diagnostics() []skills.Diagnostic {
	b.mu.Lock()
	rt := b.rt
	b.mu.Unlock()
	if rt == nil {
		return nil
	}
	return rt.Diagnostics()
}

// Restart cleanly closes the current SessionRuntime and starts a fresh one.
func (b *Backend) Restart() error {
	b.mu.Lock()
	oldRT := b.rt
	oldUnsub := b.unsub
	b.rt = nil
	b.unsub = nil
	b.mu.Unlock()

	if oldUnsub != nil {
		oldUnsub()
	}
	if oldRT != nil {
		_ = oldRT.Close()
	}

	b.mu.Lock()
	defer b.mu.Unlock()
	b.emitMu.Lock()
	if b.eventsClosed {
		b.events = make(chan Event, 1024)
		b.eventsClosed = false
	}
	b.emitMu.Unlock()
	b.closed = false
	return b.startLocked(context.Background())
}

// Close shuts down the backend, its MCP connections, and closes Events() cleanly.
func (b *Backend) Close() error {
	b.mu.Lock()
	b.closed = true
	rt := b.rt
	unsub := b.unsub
	b.rt = nil
	b.unsub = nil
	b.setStatusLocked(Offline)
	b.mu.Unlock()

	if unsub != nil {
		unsub()
	}
	var err error
	if rt != nil {
		err = rt.Close()
	}
	b.emitMu.Lock()
	if !b.eventsClosed {
		b.eventsClosed = true
		close(b.events)
	}
	b.emitMu.Unlock()
	return err
}

// FriendlyError maps raw provider HTTP/network error messages into clean user-facing explanations.
func FriendlyError(msg string) string {
	m := strings.ToLower(msg)
	switch {
	case strings.Contains(m, "401") || strings.Contains(m, "unauthorized") || strings.Contains(m, "invalid api key") || strings.Contains(m, "authentication"):
		return "Rejected API key. Check your provider credentials."
	case strings.Contains(m, "402") || strings.Contains(m, "insufficient balance"):
		return "The provider account has insufficient balance."
	case strings.Contains(m, "429") || strings.Contains(m, "rate limit"):
		return "Rate limit reached. Try again in a moment."
	case strings.Contains(m, "fetch failed") || strings.Contains(m, "no such host") || strings.Contains(m, "connection refused") || strings.Contains(m, "network") || strings.Contains(m, "timeout"):
		return "Network error reaching model provider."
	}
	if msg == "" {
		return "The model returned an error."
	}
	if len(msg) > 160 {
		msg = msg[:160] + "…"
	}
	return "The model returned an error: " + msg
}

func clipStr(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

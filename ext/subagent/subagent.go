package subagent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	 stdruntime "runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/codemode"
	"pi-go/pkg/extensions"
	"pi-go/pkg/mcp"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
	"pi-go/pkg/tools"
)

const (
	ExtensionName           = "subagent"
	ToolName                = "subagent"
	LedgerEntryType         = "subagent.run"
	NotificationType        = "subagent.notification"
	AnomalyNotificationType = "subagent.anomaly"
	UsageRecordKind         = "subagent"

	DefaultMaxConcurrency   = 4
	DefaultMaxParallelTasks = 16
	DefaultMaxDepth         = 1
	DefaultMaxSpawns        = 64
	DefaultRunTimeout       = 15 * time.Minute
	DefaultStallTimeout     = 2 * time.Minute
	DefaultMaxErrorStreak   = 4
	DefaultWaitTimeout      = 30 * time.Second
	DefaultGateTimeout      = 2 * time.Minute
	DefaultProgressThrottle = 150 * time.Millisecond
	MaxOutputBytesPerTask   = 50 * 1024
	MaxOutputLinesPerTask   = 2000
	MaxRecentSteps          = 10
)

// Static, byte-immutable tool description so `tools` declarations NEVER drift across turns (100% KV-Cache safe).
const subagentToolDescription = `Delegate focused tasks to specialized child agents with isolated context windows, parallel fan-out, sequential chains, or background execution.

Built-in agents (customizable via .pi/agents/*.md or action="list"):
- scout: Fast read-only codebase recon (entry points, symbols, data flow, start-here brief).
- reviewer: Read-only code/diff/plan review with evidence-backed P0/P1/P2 findings and verdict.
- oracle (alias advisor): High-context decision advisor (defaults to context="fork", sharing parent prompt cache) to challenge assumptions and catch drift without editing.
- planner (alias plan): Read-only architecture and step-by-step implementation planner.
- worker (alias coder): Focused implementation agent that edits files and runs validation.
- delegate: Lightweight general delegate inheriting default coding tools.

Execution modes:
1. Single: { "agent": "scout", "task": "...", "context"?: "fresh"|"fork", "async"?: false|true, "worktree"?: true, "gate"?: "go test ./...", "output"?: "report.md", "outputMode"?: "inline"|"file-only" }
2. Parallel: { "tasks": [{ "agent": "reviewer", "label": "correctness", "task": "..." }, { "agent": "reviewer", "label": "tests", "task": "..." }] }
3. Chain: { "chain": [{ "agent": "scout", "task": "..." }, { "agent": "planner", "task": "Plan using:\n{previous}" }] }
4. Control & discovery actions:
   - { "action": "list", "search"?: "..." } / { "action": "get", "agent": "scout" }
   - { "action": "status", "id"?: "<run-id>", "view"?: "fleet"|"transcript", "lines"?: 80 }
   - { "action": "wait", "id"?: "<run-id>", "ids"?: ["<id1>", "<id2>"], "waitMode"?: "all"|"any", "timeoutMs"?: 30000 }
   - { "action": "steer", "id": "<run-id>", "message": "...", "mode"?: "steer"|"follow_up" }
   - { "action": "resume", "id": "<run-id>", "message": "...", "async"?: false }
   - { "action": "stop"|"interrupt", "id": "<run-id>"|"all" }
   - { "action": "worktree.cleanup", "id": "<run-id>", "force"?: false }`

// RunStatus describes the lifecycle state of a subagent run or child step.
type RunStatus string

const (
	StatusQueued    RunStatus = "queued"
	StatusRunning   RunStatus = "running"
	StatusCompleted RunStatus = "completed"
	StatusFailed    RunStatus = "failed"
	StatusStopped   RunStatus = "stopped"
)

// EventType categorizes real-time updates emitted via Controller.Subscribe.
type EventType string

const (
	EventStarted   EventType = "started"
	EventProgress  EventType = "progress"
	EventAnomaly   EventType = "anomaly"
	EventCompleted EventType = "completed"
)

// Event is delivered to host UI/programmatic subscribers at zero LLM token cost.
type Event struct {
	Type     EventType   `json:"type"`
	Reason   string      `json:"reason,omitempty"`
	Snapshot RunSnapshot `json:"snapshot"`
}

// StepRecord summarizes one tool execution inside a child subagent.
type StepRecord struct {
	Tool       string `json:"tool"`
	Action     string `json:"action"`
	StartedAt  int64  `json:"startedAtMs"`
	DurationMs int64  `json:"durationMs,omitempty"`
	IsError    bool   `json:"isError,omitempty"`
	ErrorHint  string `json:"errorHint,omitempty"`
}

// ChildRunSnapshot captures the state, telemetry, KV-cache efficiency, and artifacts of one child agent session.
type ChildRunSnapshot struct {
	ID                string        `json:"id"`
	ParentRunID       string        `json:"parentRunId"`
	Index             int           `json:"index"`
	Label             string        `json:"label,omitempty"`
	Agent             string        `json:"agent"`
	AgentSource       string        `json:"agentSource,omitempty"`
	ContextMode       ContextMode   `json:"contextMode"`
	ForkCacheShared   bool          `json:"forkCacheShared,omitempty"`
	Status            RunStatus     `json:"status"`
	Provider          string        `json:"provider,omitempty"`
	Model             string        `json:"model,omitempty"`
	Thinking          string        `json:"thinking,omitempty"`
	Cwd               string        `json:"cwd"`
	Worktree          *WorktreeInfo `json:"worktree,omitempty"`
	OutputFile        string        `json:"outputFile,omitempty"`
	OutputMode        string        `json:"outputMode,omitempty"`
	SessionFile       string        `json:"sessionFile,omitempty"`
	Resumable         bool          `json:"resumable"`
	ResumedFrom       string        `json:"resumedFrom,omitempty"`
	Depth             int           `json:"depth"`
	ActiveTool        string        `json:"activeTool,omitempty"`
	ActiveAction      string        `json:"activeAction,omitempty"`
	LastNote          string        `json:"lastNote,omitempty"`
	LiveOutputTail    string        `json:"liveOutputTail,omitempty"`
	RecentSteps       []StepRecord  `json:"recentSteps,omitempty"`
	ConsecutiveErrors int           `json:"consecutiveErrors,omitempty"`
	TurnCount         int           `json:"turnCount"`
	ToolCallCount     int           `json:"toolCallCount"`
	Cache             CacheMetrics  `json:"cache"`
	GateCommand       string        `json:"gateCommand,omitempty"`
	GatePassed        *bool         `json:"gatePassed,omitempty"`
	GateOutput        string        `json:"gateOutput,omitempty"`
	Anomaly           string        `json:"anomaly,omitempty"`
	Output            string        `json:"output,omitempty"`
	Error             string        `json:"error,omitempty"`
	CreatedAtMs       int64         `json:"createdAtMs"`
	StartedAtMs       int64         `json:"startedAtMs,omitempty"`
	LastActivityAtMs  int64         `json:"lastActivityAtMs,omitempty"`
	EndedAtMs         int64         `json:"endedAtMs,omitempty"`
	ElapsedMs         int64         `json:"elapsedMs"`
}

// RunSnapshot is a point-in-time serializable view of a top-level subagent invocation (single, parallel, or chain).
type RunSnapshot struct {
	ID          string             `json:"id"`
	Mode        string             `json:"mode"` // "single", "parallel", "chain", "resume"
	Async       bool               `json:"async"`
	Label       string             `json:"label,omitempty"`
	Status      RunStatus          `json:"status"`
	Depth       int                `json:"depth"`
	Children    []ChildRunSnapshot `json:"children"`
	Cache       CacheMetrics       `json:"cache"`
	Output      string             `json:"output,omitempty"`
	Error       string             `json:"error,omitempty"`
	CreatedAtMs int64              `json:"createdAtMs"`
	StartedAtMs int64              `json:"startedAtMs,omitempty"`
	EndedAtMs   int64              `json:"endedAtMs,omitempty"`
	ElapsedMs   int64              `json:"elapsedMs"`
}

// Options configures the Subagent extension and Controller.
type Options struct {
	MaxConcurrency      int
	MaxParallelTasks    int
	MaxDepth            int
	MaxSpawnsPerSession int
	DefaultTimeout      time.Duration
	GateTimeout         time.Duration
	StallTimeout        time.Duration
	MaxErrorStreak      int
	DisableWatchdog     bool
	ProgressThrottle    time.Duration
	RateLimitBackoffs   []time.Duration // Optional admission 429/TPM retry schedule (defaults to [5s, 12s, 25s])

	AgentScope      AgentScope
	AgentDir        string
	DisableBuiltins bool
	ExtraAgents     []AgentProfile
	AgentOverrides  map[string]AgentOverride

	DefaultProvider string
	DefaultModel    string
	DefaultThinking ai.ThinkingLevel
	DefaultContext  ContextMode

	ArtifactDir       string
	APIKey            string
	Env               map[string]string
	ExtraMCPEntries   []mcp.ServerEntry
	CustomTools       []agent.Tool
	ChildExtensions   []extensions.InlineExtension
	StreamFn          ai.StreamFn
	AutoWakeup        *bool
	RecordParentUsage *bool
}

type activeStepMeta struct {
	action    string
	startedAt int64
}

type childState struct {
	id          string
	parentRunID string

	mu                sync.Mutex
	snap              ChildRunSnapshot
	profile           AgentProfile
	task              string
	allowedTools      []string
	excludedTools     []string
	forkPinnedSys     *ai.Message
	forkMirroredTools []agent.Tool
	childRT           *runtime.SessionRuntime
	cancel            context.CancelFunc
	activeSteps       map[string]activeStepMeta
	lastStreamEmitMs  int64
	stallAlerted      bool
	errorAlerted      bool
	queuedFollowUps   []string
	activeRevivalID   string
}

type runRecord struct {
	id      string
	mode    string
	isAsync bool

	mu          sync.Mutex
	snap        RunSnapshot
	children    []*childState
	cancel      context.CancelFunc
	doneCh      chan struct{}
	onFinish    func()
	suppressNot bool
}

func (r *runRecord) snapshot() RunSnapshot {
	r.mu.Lock()
	cp := r.snap
	children := slices.Clone(r.children)
	r.mu.Unlock()

	now := ai.NowMillis()
	cp.Children = make([]ChildRunSnapshot, len(children))
	var agg CacheMetrics
	for i, ch := range children {
		cs := ch.snapshot(now)
		cp.Children[i] = cs
		agg.Requests += cs.Cache.Requests
		agg.InputTokens += cs.Cache.InputTokens
		agg.OutputTokens += cs.Cache.OutputTokens
		agg.CacheReadTokens += cs.Cache.CacheReadTokens
		agg.CacheWriteTokens += cs.Cache.CacheWriteTokens
		agg.PromptTokens += cs.Cache.PromptTokens
		agg.TotalTokens += cs.Cache.TotalTokens
		agg.Cost += cs.Cache.Cost
		agg.AvoidableMissedTokens += cs.Cache.AvoidableMissedTokens
		agg.AvoidableMissCount += cs.Cache.AvoidableMissCount
		if cs.Cache.Requests > 0 {
			agg.LatestHitRate = cs.Cache.LatestHitRate
		}
	}
	if agg.PromptTokens > 0 {
		agg.CumulativeHitRate = float64(agg.CacheReadTokens) * 100.0 / float64(agg.PromptTokens)
	}
	agg.PrefixRetentionRate = 100.0
	cp.Cache = agg

	if cp.StartedAtMs > 0 {
		if cp.EndedAtMs > 0 {
			cp.ElapsedMs = max(0, cp.EndedAtMs-cp.StartedAtMs)
		} else {
			cp.ElapsedMs = max(0, now-cp.StartedAtMs)
		}
	}
	return cp
}

func (ch *childState) snapshot(now int64) ChildRunSnapshot {
	ch.mu.Lock()
	defer ch.mu.Unlock()
	cp := ch.snap
	if len(ch.snap.RecentSteps) > 0 {
		cp.RecentSteps = slices.Clone(ch.snap.RecentSteps)
	}
	if ch.snap.Worktree != nil {
		wtCopy := *ch.snap.Worktree
		wtCopy.ChangedFiles = slices.Clone(ch.snap.Worktree.ChangedFiles)
		cp.Worktree = &wtCopy
	}
	if cp.StartedAtMs > 0 {
		if cp.EndedAtMs > 0 {
			cp.ElapsedMs = max(0, cp.EndedAtMs-cp.StartedAtMs)
		} else {
			cp.ElapsedMs = max(0, now-cp.StartedAtMs)
		}
	}
	return cp
}

// Controller manages subagent discovery, synchronous & async execution, retained sessions, and telemetry.
type Controller struct {
	opts         Options
	depth        int
	spawnCounter *atomic.Int64
	pi           extensions.API
	sem          chan struct{}
	seq          atomic.Uint64
	shutting     atomic.Bool
	wg           sync.WaitGroup

	mu    sync.RWMutex
	runs  map[string]*runRecord
	order []string

	subMu  sync.RWMutex
	nextID int
	subs   map[int]func(Event)
}

// New creates an `extensions.InlineExtension` registering the `subagent` tool and `/subagents` commands.
func New(opts Options) extensions.InlineExtension {
	ext, _ := NewWithController(opts)
	return ext
}

// NewWithController returns both the `extensions.InlineExtension` and its programmatic `*Controller`.
func NewWithController(opts Options) (extensions.InlineExtension, *Controller) {
	var sharedSpawns atomic.Int64
	return newWithControllerAtDepth(opts, 0, &sharedSpawns)
}

func newWithControllerAtDepth(opts Options, depth int, spawnCounter *atomic.Int64) (extensions.InlineExtension, *Controller) {
	if opts.MaxConcurrency <= 0 {
		opts.MaxConcurrency = DefaultMaxConcurrency
	}
	if opts.MaxParallelTasks <= 0 {
		opts.MaxParallelTasks = DefaultMaxParallelTasks
	}
	if opts.MaxDepth <= 0 {
		opts.MaxDepth = DefaultMaxDepth
	}
	if opts.MaxSpawnsPerSession <= 0 {
		opts.MaxSpawnsPerSession = DefaultMaxSpawns
	}
	if opts.DefaultTimeout <= 0 {
		opts.DefaultTimeout = DefaultRunTimeout
	}
	if opts.GateTimeout <= 0 {
		opts.GateTimeout = DefaultGateTimeout
	}
	if opts.StallTimeout <= 0 {
		opts.StallTimeout = DefaultStallTimeout
	}
	if opts.MaxErrorStreak <= 0 {
		opts.MaxErrorStreak = DefaultMaxErrorStreak
	}
	if opts.ProgressThrottle <= 0 {
		opts.ProgressThrottle = DefaultProgressThrottle
	}
	if opts.RateLimitBackoffs == nil {
		opts.RateLimitBackoffs = []time.Duration{5 * time.Second, 12 * time.Second, 25 * time.Second}
	}
	if opts.AgentScope == "" {
		opts.AgentScope = ScopeBoth
	}

	ctrl := &Controller{
		opts:         opts,
		depth:        depth,
		spawnCounter: spawnCounter,
		sem:          make(chan struct{}, opts.MaxConcurrency),
		runs:         make(map[string]*runRecord),
		subs:         make(map[int]func(Event)),
	}

	ext := extensions.NewExtension(ExtensionName, func(pi extensions.API) error {
		ctrl.bind(pi)
		return nil
	})
	return ext, ctrl
}

// Subscribe registers a zero-token real-time telemetry listener for host UIs and returns an unsubscribe closure.
func (c *Controller) Subscribe(fn func(Event)) func() {
	if fn == nil {
		return func() {}
	}
	c.subMu.Lock()
	c.nextID++
	id := c.nextID
	c.subs[id] = fn
	c.subMu.Unlock()
	return func() {
		c.subMu.Lock()
		delete(c.subs, id)
		c.subMu.Unlock()
	}
}

func (c *Controller) emitEvent(ev Event) {
	c.subMu.RLock()
	if len(c.subs) == 0 {
		c.subMu.RUnlock()
		return
	}
	listeners := make([]func(Event), 0, len(c.subs))
	for _, fn := range c.subs {
		listeners = append(listeners, fn)
	}
	c.subMu.RUnlock()
	for _, fn := range listeners {
		fn(ev)
	}
}

// ListRuns returns snapshots of all runs in launch order.
func (c *Controller) ListRuns() []RunSnapshot {
	c.mu.RLock()
	recs := make([]*runRecord, 0, len(c.order))
	for _, id := range c.order {
		if r := c.runs[id]; r != nil {
			recs = append(recs, r)
		}
	}
	c.mu.RUnlock()

	out := make([]RunSnapshot, len(recs))
	for i, r := range recs {
		out[i] = r.snapshot()
	}
	return out
}

// GetRun looks up a run snapshot by exact ID, child ID, or unambiguous ID prefix.
func (c *Controller) GetRun(id string) (RunSnapshot, bool) {
	rec, _ := c.resolveRunAndChild(id, -1)
	if rec == nil {
		return RunSnapshot{}, false
	}
	return rec.snapshot(), true
}

// Agents discovers all currently available agent profiles for cwd.
func (c *Controller) Agents(cwd string, scopeOverride AgentScope) []AgentProfile {
	scope := c.opts.AgentScope
	if scopeOverride != "" {
		scope = scopeOverride
	}
	agentDir := runtime.ResolveAgentDir(c.opts.AgentDir, c.opts.Env)
	return DiscoverAgents(DiscoverOptions{
		Cwd:             cwd,
		AgentDir:        agentDir,
		Scope:           scope,
		DisableBuiltins: c.opts.DisableBuiltins,
		ExtraAgents:     c.opts.ExtraAgents,
		Overrides:       c.opts.AgentOverrides,
	})
}

// WaitAll blocks until all currently launched async runs finish or ctx expires.
func (c *Controller) WaitAll(ctx context.Context) error {
	done := make(chan struct{})
	go func() {
		c.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (c *Controller) bind(pi extensions.API) {
	c.pi = pi

	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          ToolName,
			Label:         "Subagent",
			Description:   subagentToolDescription,
			PromptSnippet: "Delegate focused scouting, code review, oracle architecture checks, parallel audits, or implementation tasks to isolated child subagents",
			PromptGuidelines: []string{
				"Use subagent(agent='scout') for broad codebase exploration to keep raw search noise out of main context, subagent(agent='oracle') for second-opinion plan/decision audits (automatically shares parent prompt cache via fork), and subagent(agent='reviewer') for post-change code review.",
				"For independent tasks, fan out concurrently via subagent({ tasks: [...] }) or codemode Promise.all.",
			},
			Parameters: subagentParametersSchema(),
		},
		ExecuteWithContext: c.executeTool,
	})

	pi.RegisterCommand("subagents", extensions.CommandDefinition{
		Description: "Inspect available subagent profiles and active/retained runs",
		Handler: func(cmdCtx extensions.CommandContext, _ string) error {
			txt := c.formatFleetAndAgentsSummary(cmdCtx.Cwd())
			if cmdCtx.HasUI() {
				cmdCtx.UI().Notify(txt, "info")
			}
			return nil
		},
	})

	pi.RegisterCommand("subagents-stop", extensions.CommandDefinition{
		Description:  "Stop an active async subagent run by ID (or 'all')",
		ArgumentHint: "<run-id|all>",
		Handler: func(cmdCtx extensions.CommandContext, args string) error {
			target := strings.TrimSpace(args)
			if target == "" {
				target = "all"
			}
			msg, _ := c.stopRun(target)
			if cmdCtx.HasUI() {
				cmdCtx.UI().Notify(msg, "info")
			}
			return nil
		},
	})

	pi.OnSessionShutdown(func(_ extensions.Context, _ extensions.SessionShutdownEvent) error {
		c.shutting.Store(true)
		_, _ = c.stopRun("all")
		waitCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = c.WaitAll(waitCtx)
		return nil
	})
}

func subagentParametersSchema() map[string]any {
	taskItemSchema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"agent":      map[string]any{"type": "string", "description": "Agent profile name (e.g. scout, reviewer, oracle, planner, worker, delegate)."},
			"task":       map[string]any{"type": "string", "description": "Task instructions (in chain mode, {previous} is replaced with the prior step's output)."},
			"label":      map[string]any{"type": "string", "description": "Short 2-4 word label for status display."},
			"context":    map[string]any{"type": "string", "enum": []any{"fresh", "fork"}, "description": "Context mode override ('fresh' or 'fork')."},
			"model":      map[string]any{"type": "string", "description": "Optional model override (provider/id or provider/id:thinking)."},
			"cwd":        map[string]any{"type": "string", "description": "Optional working directory override."},
			"output":     map[string]any{"type": "string", "description": "Optional output file path to persist the child's report."},
			"outputMode": map[string]any{"type": "string", "enum": []any{"inline", "file-only"}},
			"worktree":   map[string]any{"type": "boolean", "description": "Run inside an isolated Git worktree."},
			"baseRef":    map[string]any{"type": "string", "description": "Git ref for worktree creation (default: HEAD)."},
			"gate":       map[string]any{"type": "string", "description": "Optional host verification shell command run after child finishes (e.g. 'go test ./...')."},
			"maxTurns":   map[string]any{"type": "integer", "description": "Optional maximum assistant turns for this child."},
		},
		"required": []any{"agent", "task"},
	}

	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"action": map[string]any{
				"type":        "string",
				"enum":        []any{"list", "get", "status", "wait", "steer", "resume", "stop", "interrupt", "worktree.cleanup"},
				"description": "Management or lifecycle action. Omit when launching a single/parallel/chain subagent run.",
			},
			"agent":      map[string]any{"type": "string", "description": "Specialist agent name for single run or action='get'."},
			"task":       map[string]any{"type": "string", "description": "Task description for single run."},
			"label":      map[string]any{"type": "string", "description": "Short 2-4 word run label."},
			"tasks":      map[string]any{"type": "array", "items": taskItemSchema, "description": "Parallel fan-out tasks."},
			"chain":      map[string]any{"type": "array", "items": taskItemSchema, "description": "Sequential pipeline steps ({previous} injects prior output)."},
			"context":    map[string]any{"type": "string", "enum": []any{"fresh", "fork"}, "description": "'fresh' (clean context) or 'fork' (inherits parent conversation & KV-cache)."},
			"async":      map[string]any{"type": "boolean", "description": "Run in background without blocking current turn (aliases: background)."},
			"background": map[string]any{"type": "boolean", "description": "Alias for async."},
			"model":      map[string]any{"type": "string", "description": "Optional model override (provider/id or provider/id:thinking)."},
			"cwd":        map[string]any{"type": "string", "description": "Optional working directory."},
			"output":     map[string]any{"type": "string", "description": "Optional file path to save child output."},
			"outputMode": map[string]any{"type": "string", "enum": []any{"inline", "file-only"}},
			"worktree":   map[string]any{"type": "boolean", "description": "Isolate execution in a temporary detached Git worktree."},
			"isolation":  map[string]any{"type": "string", "enum": []any{"none", "shared", "worktree"}},
			"baseRef":    map[string]any{"type": "string", "description": "Git ref for worktree allocation (default HEAD)."},
			"gate":       map[string]any{"type": "string", "description": "Optional verification command executed after child completion."},
			"maxTurns":   map[string]any{"type": "integer", "description": "Optional turn limit."},
			"timeoutMs":  map[string]any{"type": "integer", "description": "Run or wait timeout in milliseconds."},
			"id":         map[string]any{"type": "string", "description": "Target run ID (or 'all' for stop) for status/wait/steer/resume/stop/worktree.cleanup."},
			"ids":        map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Multiple target run IDs for action='wait'."},
			"waitMode":   map[string]any{"type": "string", "enum": []any{"all", "any"}, "description": "Wait completion policy for action='wait' ('all' or 'any')."},
			"message":    map[string]any{"type": "string", "description": "Message for action='steer' or action='resume'."},
			"mode":       map[string]any{"type": "string", "enum": []any{"steer", "follow_up", "auto"}, "description": "Delivery mode for action='steer'."},
			"search":     map[string]any{"type": "string", "description": "Filter query for action='list'."},
			"agentScope": map[string]any{"type": "string", "enum": []any{"user", "project", "both"}},
			"view":       map[string]any{"type": "string", "enum": []any{"fleet", "transcript"}},
			"lines":      map[string]any{"type": "integer", "description": "Max transcript lines for action='status' with view='transcript'."},
			"index":      map[string]any{"type": "integer", "description": "Child index (0-based) for multi-child steer/resume/status."},
			"force":      map[string]any{"type": "boolean", "description": "Force cleanup of dirty worktree for action='worktree.cleanup'."},
			"options":    map[string]any{"type": "object", "description": "Optional nested options bag (pi-subagents compatibility)."},
		},
	}
}

type childLaunchSpec struct {
	agentName  string
	task       string
	label      string
	context    ContextMode
	hasContext bool
	model      string
	cwd        string
	output     string
	outputMode string
	worktree   bool
	baseRef    string
	gate       string
	maxTurns   int
}

type parentEnvSnapshot struct {
	cwd            string
	sessionMgr     *session.Manager
	registry       *ai.Registry
	model          *ai.Model
	thinking       ai.ThinkingLevel
	forkPrefix     []ai.Message
	mirroredTools  []agent.Tool
	activeToolList []string
}

func (c *Controller) captureParentSnapshot(extCtx extensions.ToolContext) parentEnvSnapshot {
	var snap parentEnvSnapshot
	if extCtx != nil {
		snap.cwd = extCtx.Cwd()
		snap.sessionMgr = extCtx.SessionManager()
		snap.registry = extCtx.ModelRegistry()
		snap.model = extCtx.Model()
	}
	if snap.cwd == "" {
		snap.cwd, _ = os.Getwd()
	}
	if c.pi != nil {
		snap.thinking = c.pi.GetThinkingLevel()
		snap.activeToolList = c.pi.GetActiveTools()
	}
	if snap.sessionMgr != nil {
		sCtx := snap.sessionMgr.BuildContext()
		snap.forkPrefix = extractCompletedForkPrefix(sCtx.Messages)
	}
	if extCtx != nil && len(snap.activeToolList) > 0 {
		activeSet := make(map[string]bool, len(snap.activeToolList))
		for _, n := range snap.activeToolList {
			activeSet[n] = true
		}
		cmActive := activeSet[codemode.ToolName]
		allCallable := extCtx.CallableTools()
		byName := make(map[string]agent.Tool, len(allCallable))
		for _, tl := range allCallable {
			byName[tl.Name] = tl
		}
		// Preserve exact active tool order from pi.GetActiveTools() (which iterates rt.allTools in order)
		for _, name := range snap.activeToolList {
			tl, ok := byName[name]
			if !ok {
				// Model-only tools (such as codemode) may be omitted from CallableTools(); reconstruct declaration from GetAllTools()
				for _, info := range c.pi.GetAllTools() {
					if info.Name == name {
						tl = agent.Tool{
							Name:         info.Name,
							Label:        info.Name,
							Description:  info.Description,
							Parameters:   info.Parameters,
							OutputSchema: info.OutputSchema,
							Exposure:     info.Exposure,
						}
						ok = true
						break
					}
				}
			}
			if !ok {
				continue
			}
			exp := tl.Exposure
			if exp == "" {
				exp = agent.ExposureDirect
			}
			if cmActive && tl.Name != codemode.ToolName && exp != agent.ExposureModelOnly {
				if desc := codemode.DescribeScriptCall(tl); desc != "" {
					tl.Description = desc
				}
			}
			snap.mirroredTools = append(snap.mirroredTools, tl)
		}
	}
	return snap
}

// extractCompletedForkPrefix trims any in-flight assistant tool-call turn (such as the currently
// executing `subagent` call whose tool_result does not exist yet), leaving the exact byte-identical
// prefix that the parent session just sent to the LLM provider.
func extractCompletedForkPrefix(msgs []ai.Message) []ai.Message {
	if len(msgs) == 0 {
		return nil
	}
	end := len(msgs)
	satisfied := make(map[string]bool)
	for i := len(msgs) - 1; i >= 0; i-- {
		m := msgs[i]
		if m.Role == ai.RoleToolResult {
			if m.ToolCallID != "" {
				satisfied[m.ToolCallID] = true
			}
			continue
		}
		if m.Role == ai.RoleAssistant {
			tcs := m.ToolCalls()
			if len(tcs) > 0 {
				allDone := true
				for _, tc := range tcs {
					if !satisfied[tc.ID] {
						allDone = false
						break
					}
				}
				if !allDone {
					end = i
				}
			}
		}
		break
	}
	out := make([]ai.Message, end)
	for i := 0; i < end; i++ {
		out[i] = msgs[i].Clone()
	}
	return out
}

func mergeOptionsMap(params map[string]any) map[string]any {
	merged := make(map[string]any, len(params)+4)
	if optBag, ok := params["options"].(map[string]any); ok {
		for k, v := range optBag {
			merged[k] = v
		}
	}
	for k, v := range params {
		if k != "options" {
			merged[k] = v
		}
	}
	return merged
}

func (c *Controller) executeTool(ctx context.Context, _ string, rawParams map[string]any, onUpdate agent.ToolUpdateCallback, extCtx extensions.ToolContext) (agent.ToolResult, error) {
	params := mergeOptionsMap(rawParams)
	parentSnap := c.captureParentSnapshot(extCtx)

	if action := strings.ToLower(strings.TrimSpace(strParam(params, "action"))); action != "" {
		return c.handleAction(ctx, action, params, onUpdate, parentSnap)
	}

	isAsync := boolParam(params, "async", false) || boolParam(params, "background", false)
	outerWorktree := boolParam(params, "worktree", false) || strings.EqualFold(strParam(params, "isolation"), "worktree")
	outerBaseRef := strParam(params, "baseRef")
	outerCtxMode, hasOuterCtx := parseContextParam(strParam(params, "context"))
	timeout := c.opts.DefaultTimeout
	if tms := intParam(params, "timeoutMs", intParam(params, "maxRuntimeMs", 0)); tms > 0 {
		timeout = time.Duration(tms) * time.Millisecond
	}

	rawTasks, hasTasksKey, tasksErr := parseTaskArrayParam(params, "tasks")
	if tasksErr != nil {
		return errorToolResult(tasksErr.Error()), nil
	}
	rawChain, hasChainKey, chainErr := parseTaskArrayParam(params, "chain")
	if chainErr != nil {
		return errorToolResult(chainErr.Error()), nil
	}
	agentName := strings.TrimSpace(strParam(params, "agent"))
	taskText := strings.TrimSpace(strParam(params, "task"))

	modesSet := 0
	if hasTasksKey {
		modesSet++
	}
	if hasChainKey {
		modesSet++
	}
	if agentName != "" || taskText != "" {
		modesSet++
	}
	if modesSet == 0 {
		return errorToolResult("Specify { agent, task } for a single subagent, { tasks: [...] } for parallel execution, { chain: [...] } for sequential steps, or { action: 'list'|'status'|... }."), nil
	}
	if modesSet > 1 {
		return errorToolResult("Provide exactly one of { agent, task }, { tasks: [...] }, or { chain: [...] }."), nil
	}

	mode := "single"
	var specs []childLaunchSpec
	switch {
	case len(rawTasks) > 0:
		mode = "parallel"
		if len(rawTasks) > c.opts.MaxParallelTasks {
			return errorToolResult(fmt.Sprintf("Too many parallel tasks (%d > max %d).", len(rawTasks), c.opts.MaxParallelTasks)), nil
		}
		for _, item := range rawTasks {
			sp, err := parseChildSpec(item, outerCtxMode, hasOuterCtx, outerWorktree, outerBaseRef)
			if err != nil {
				return errorToolResult(err.Error()), nil
			}
			specs = append(specs, sp)
		}
	case len(rawChain) > 0:
		mode = "chain"
		for _, item := range rawChain {
			sp, err := parseChildSpec(item, outerCtxMode, hasOuterCtx, outerWorktree, outerBaseRef)
			if err != nil {
				return errorToolResult(err.Error()), nil
			}
			specs = append(specs, sp)
		}
	default:
		if agentName == "" || taskText == "" {
			return errorToolResult("Both 'agent' and 'task' are required for a single subagent launch."), nil
		}
		sp, err := parseChildSpec(params, outerCtxMode, hasOuterCtx, outerWorktree, outerBaseRef)
		if err != nil {
			return errorToolResult(err.Error()), nil
		}
		specs = []childLaunchSpec{sp}
	}

	// Validate agent names and session-wide spawn ceiling up front before launching work
	profiles := c.Agents(parentSnap.cwd, AgentScope(strParam(params, "agentScope")))
	resolvedProfiles := make([]AgentProfile, len(specs))
	for i, sp := range specs {
		prof, ok, suggestions := ResolveAgent(profiles, sp.agentName)
		if !ok {
			hint := ""
			if len(suggestions) > 0 {
				hint = fmt.Sprintf(" Available agents: %s.", strings.Join(suggestions, ", "))
			}
			return errorToolResult(fmt.Sprintf("Unknown subagent %q.%s", sp.agentName, hint)), nil
		}
		resolvedProfiles[i] = prof
	}

	newTotal := c.spawnCounter.Add(int64(len(specs)))
	if int(newTotal) > c.opts.MaxSpawnsPerSession {
		c.spawnCounter.Add(-int64(len(specs)))
		return errorToolResult(fmt.Sprintf("Subagent spawn budget exceeded (%d > max %d per session).", newTotal, c.opts.MaxSpawnsPerSession)), nil
	}

	rec := c.createRunRecord(mode, isAsync, strParam(params, "label"), specs, resolvedProfiles, parentSnap)

	if isAsync {
		runCtx, cancel := context.WithTimeout(context.Background(), timeout)
		rec.mu.Lock()
		rec.cancel = cancel
		rec.mu.Unlock()
		c.wg.Add(1)
		go func() {
			defer c.wg.Done()
			defer cancel()
			c.executeRun(runCtx, rec, parentSnap, nil)
		}()
		snap := rec.snapshot()
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(formatAsyncLaunchReceipt(snap))},
			Details: snap,
		}, nil
	}

	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	rec.mu.Lock()
	rec.cancel = cancel
	rec.mu.Unlock()

	c.executeRun(runCtx, rec, parentSnap, onUpdate)
	snap := rec.snapshot()
	isErr := snap.Status != StatusCompleted
	txt := snap.Output
	if txt == "" && snap.Error != "" {
		txt = "Subagent failed: " + snap.Error
	}
	return agent.ToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(txt)},
		Details: snap,
		IsError: isErr,
	}, nil
}

func parseChildSpec(m map[string]any, inheritedCtx ContextMode, hasInheritedCtx bool, inheritedWT bool, inheritedRef string) (childLaunchSpec, error) {
	ag := strings.TrimSpace(strParam(m, "agent"))
	tk := strings.TrimSpace(strParam(m, "task"))
	if ag == "" || tk == "" {
		return childLaunchSpec{}, errors.New("each subagent item requires non-empty 'agent' and 'task'")
	}
	ctxMode, hasCtx := parseContextParam(strParam(m, "context"))
	if !hasCtx && hasInheritedCtx {
		ctxMode = inheritedCtx
		hasCtx = true
	}
	wt := inheritedWT
	if _, explicitWT := m["worktree"]; explicitWT {
		wt = boolParam(m, "worktree", false)
	} else if iso := strParam(m, "isolation"); iso != "" {
		wt = strings.EqualFold(iso, "worktree")
	}
	ref := strParam(m, "baseRef")
	if ref == "" {
		ref = inheritedRef
	}
	return childLaunchSpec{
		agentName:  ag,
		task:       tk,
		label:      clipLabel(strParam(m, "label"), tk),
		context:    ctxMode,
		hasContext: hasCtx,
		model:      strings.TrimSpace(strParam(m, "model")),
		cwd:        strings.TrimSpace(strParam(m, "cwd")),
		output:     strings.TrimSpace(strParam(m, "output")),
		outputMode: strings.ToLower(strings.TrimSpace(strParam(m, "outputMode"))),
		worktree:   wt,
		baseRef:    ref,
		gate:       strings.TrimSpace(strParam(m, "gate")),
		maxTurns:   intParam(m, "maxTurns", 0),
	}, nil
}

func parseContextParam(raw string) (ContextMode, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "fork":
		return ContextFork, true
	case "fresh":
		return ContextFresh, true
	default:
		return "", false
	}
}

func (c *Controller) createRunRecord(mode string, isAsync bool, runLabel string, specs []childLaunchSpec, profiles []AgentProfile, parent parentEnvSnapshot) *runRecord {
	seq := c.seq.Add(1)
	runID := fmt.Sprintf("sa_%d", seq)
	now := ai.NowMillis()
	if runLabel == "" && len(specs) > 0 {
		runLabel = specs[0].label
	}

	children := make([]*childState, len(specs))
	for i, sp := range specs {
		prof := profiles[i]
		childID := fmt.Sprintf("%s.%d", runID, i+1)
		if len(specs) == 1 {
			childID = runID
		}
		effCtx := prof.DefaultContext
		if c.opts.DefaultContext != "" {
			effCtx = c.opts.DefaultContext
		}
		if sp.hasContext {
			effCtx = sp.context
		}
		if effCtx == "" {
			effCtx = ContextFresh
		}
		// Implicit fork falls back to fresh when parent has no conversation messages yet (matching pi-subagents)
		if effCtx == ContextFork && !sp.hasContext && len(parent.forkPrefix) <= 1 {
			effCtx = ContextFresh
		}

		effCwd := parent.cwd
		if sp.cwd != "" {
			effCwd = tools.ResolvePath(sp.cwd, parent.cwd)
		}
		outPath := sp.output
		if outPath == "" && prof.Output != "" {
			outPath = prof.Output
		}
		if outPath != "" {
			outPath = tools.ResolvePath(outPath, effCwd)
		}
		outMode := sp.outputMode
		if outMode == "" {
			outMode = "inline"
		}

		allowed, excluded := resolveChildToolLists(prof, c.depth+1 >= c.opts.MaxDepth)

		children[i] = &childState{
			id:            childID,
			parentRunID:   runID,
			profile:       prof,
			task:          sp.task,
			allowedTools:  allowed,
			excludedTools: excluded,
			activeSteps:   make(map[string]activeStepMeta),
			snap: ChildRunSnapshot{
				ID:          childID,
				ParentRunID: runID,
				Index:       i,
				Label:       sp.label,
				Agent:       prof.Name,
				AgentSource: prof.Source,
				ContextMode: effCtx,
				Status:      StatusQueued,
				Cwd:         effCwd,
				OutputFile:  outPath,
				OutputMode:  outMode,
				Depth:       c.depth + 1,
				GateCommand: sp.gate,
				CreatedAtMs: now,
			},
		}
		children[i].snap.Model = sp.model
		if sp.maxTurns > 0 {
			children[i].profile.MaxTurns = sp.maxTurns
		} else if sp.maxTurns < 0 {
			children[i].profile.MaxTurns = 0
		}
		if sp.worktree {
			children[i].snap.Worktree = &WorktreeInfo{BaseRef: nonEmpty(sp.baseRef, "HEAD")}
		}
	}

	rec := &runRecord{
		id:       runID,
		mode:     mode,
		isAsync:  isAsync,
		doneCh:   make(chan struct{}),
		children: children,
		snap: RunSnapshot{
			ID:          runID,
			Mode:        mode,
			Async:       isAsync,
			Label:       runLabel,
			Status:      StatusQueued,
			Depth:       c.depth + 1,
			CreatedAtMs: now,
		},
	}

	c.mu.Lock()
	c.runs[runID] = rec
	c.order = append(c.order, runID)
	c.mu.Unlock()
	return rec
}

func resolveChildToolLists(prof AgentProfile, blockNestedSubagent bool) (allowed []string, excluded []string) {
	excluded = slices.Clone(prof.ExcludeTools)
	if blockNestedSubagent && !slices.Contains(excluded, ToolName) {
		excluded = append(excluded, ToolName)
	}
	if !prof.InheritTools && len(prof.Tools) > 0 {
		for _, t := range prof.Tools {
			if blockNestedSubagent && t == ToolName {
				continue
			}
			if !slices.Contains(excluded, t) {
				allowed = append(allowed, t)
			}
		}
	}
	return allowed, excluded
}

func (c *Controller) artifactRoot(cwd string) string {
	if c.opts.ArtifactDir != "" {
		return c.opts.ArtifactDir
	}
	return filepath.Join(cwd, ".pi", "subagents")
}

func (c *Controller) executeRun(ctx context.Context, rec *runRecord, parent parentEnvSnapshot, onUpdate agent.ToolUpdateCallback) {
	now := ai.NowMillis()
	rec.mu.Lock()
	rec.snap.Status = StatusRunning
	rec.snap.StartedAtMs = now
	mode := rec.snap.Mode
	children := slices.Clone(rec.children)
	rec.mu.Unlock()

	defer func() {
		rec.mu.Lock()
		ch := rec.doneCh
		rec.doneCh = nil
		finishFn := rec.onFinish
		rec.onFinish = nil
		rec.mu.Unlock()
		if finishFn != nil {
			finishFn()
		}
		if ch != nil {
			close(ch)
		}
	}()

	c.emitEvent(Event{Type: EventStarted, Reason: mode, Snapshot: rec.snapshot()})
	publishToolUpdate := func() {
		if onUpdate == nil {
			return
		}
		snap := rec.snapshot()
		onUpdate(agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(formatLiveProgressSummary(snap))},
			Details: snap,
		})
	}
	publishToolUpdate()

	switch mode {
	case "parallel":
		var wg sync.WaitGroup
		for _, child := range children {
			wg.Add(1)
			go func(ch *childState) {
				defer wg.Done()
				c.runSingleChild(ctx, rec, ch, parent, publishToolUpdate, false)
			}(child)
		}
		wg.Wait()

	case "chain":
		prevOut := ""
		prevAgent := ""
		failedStep := -1
		for idx, ch := range children {
			if idx > 0 {
				ch.mu.Lock()
				if strings.Contains(ch.task, "{previous}") {
					ch.task = strings.ReplaceAll(ch.task, "{previous}", nonEmpty(prevOut, "(no output from previous step)"))
				} else if prevOut != "" {
					ch.task = fmt.Sprintf("%s\n\n---\nPrevious step (%s) output:\n%s", ch.task, prevAgent, prevOut)
				}
				ch.mu.Unlock()
			}
			c.runSingleChild(ctx, rec, ch, parent, publishToolUpdate, false)
			cs := ch.snapshot(ai.NowMillis())
			if cs.Status != StatusCompleted {
				failedStep = idx
				break
			}
			prevOut = cs.Output
			prevAgent = cs.Agent
		}
		if failedStep >= 0 {
			for idx := failedStep + 1; idx < len(children); idx++ {
				children[idx].mu.Lock()
				children[idx].snap.Status = StatusStopped
				children[idx].snap.Error = fmt.Sprintf("skipped after step %d (%s) failed", failedStep+1, children[failedStep].snap.Agent)
				children[idx].mu.Unlock()
			}
		}

	default:
		if len(children) > 0 {
			c.runSingleChild(ctx, rec, children[0], parent, publishToolUpdate, rec.mode == "resume")
		}
	}

	c.finalizeRun(rec)
}

func (c *Controller) runSingleChild(
	ctx context.Context,
	rec *runRecord,
	ch *childState,
	parent parentEnvSnapshot,
	onChildProgress func(),
	isResume bool,
) {
	childCtx, cancelChild := context.WithCancel(ctx)
	ch.mu.Lock()
	ch.cancel = cancelChild
	ch.mu.Unlock()
	defer func() {
		cancelChild()
		ch.mu.Lock()
		ch.childRT = nil
		ch.cancel = nil
		ch.mu.Unlock()
	}()

	// Acquire concurrency slot
	select {
	case c.sem <- struct{}{}:
		defer func() { <-c.sem }()
	case <-childCtx.Done():
		c.markChildTerminal(ch, StatusStopped, "", "cancelled while queued")
		return
	}
	if childCtx.Err() != nil {
		c.markChildTerminal(ch, StatusStopped, "", "cancelled before start")
		return
	}

	ch.mu.Lock()
	prof := ch.profile
	taskText := ch.task
	ctxMode := ch.snap.ContextMode
	reqModelSpec := ch.snap.Model
	effCwd := ch.snap.Cwd
	wtReq := ch.snap.Worktree
	outFile := ch.snap.OutputFile
	outMode := ch.snap.OutputMode
	existingSessionFile := ch.snap.SessionFile
	allowedTools := slices.Clone(ch.allowedTools)
	excludedTools := slices.Clone(ch.excludedTools)
	storedForkShared := ch.snap.ForkCacheShared
	storedPinnedSys := ch.forkPinnedSys
	storedMirroredTools := slices.Clone(ch.forkMirroredTools)
	gateCmd := ch.snap.GateCommand
	childID := ch.id
	runID := ch.parentRunID
	ch.mu.Unlock()

	artRoot := c.artifactRoot(parent.cwd)
	runDir := filepath.Join(artRoot, "runs", runID)
	_ = os.MkdirAll(runDir, 0o755)

	// 1. Optional Git Worktree Isolation
	if wtReq != nil && wtReq.Path == "" {
		wtInfo, wtErr := allocateWorktree(childCtx, effCwd, filepath.Join(artRoot, "worktrees"), strings.ReplaceAll(childID, ".", "_"), wtReq.BaseRef)
		if wtErr != nil {
			c.markChildTerminal(ch, StatusFailed, "", wtErr.Error())
			return
		}
		effCwd = wtInfo.Path
		ch.mu.Lock()
		ch.snap.Cwd = effCwd
		ch.snap.Worktree = wtInfo
		ch.mu.Unlock()
	}

	// 2. Resolve effective model & thinking
	prov, modelID, thinking := c.resolveChildModel(prof, reqModelSpec, ctxMode, parent)

	sameModelAsParent := parent.model != nil &&
		(prov == "" || strings.EqualFold(prov, parent.model.Provider)) &&
		(modelID == "" || strings.EqualFold(modelID, parent.model.ID))

	// Explicit fork fails fast if parent has no conversation history to fork
	if !isResume && ctxMode == ContextFork && len(parent.forkPrefix) == 0 {
		c.markChildTerminal(ch, StatusFailed, "", "context='fork' requested, but parent session has no conversation history yet")
		return
	}

	// Determine whether we can perform verbatim 100% Parent Prefix KV-Cache Sharing!
	verbatimForkCache := (!isResume &&
		ctxMode == ContextFork &&
		sameModelAsParent &&
		len(parent.forkPrefix) > 0 &&
		parent.forkPrefix[0].Role == ai.RoleSystem &&
		len(parent.mirroredTools) > 0) ||
		(isResume && storedForkShared && storedPinnedSys != nil && len(storedMirroredTools) > 0)

	var pinnedPrefix []ai.Message
	var mirroredSourceTools []agent.Tool
	if verbatimForkCache {
		if isResume {
			pinnedPrefix = []ai.Message{storedPinnedSys.Clone()}
			mirroredSourceTools = storedMirroredTools
		} else {
			pinnedPrefix = parent.forkPrefix
			mirroredSourceTools = parent.mirroredTools
			sysCopy := parent.forkPrefix[0].Clone()
			ch.mu.Lock()
			ch.forkPinnedSys = &sysCopy
			ch.forkMirroredTools = slices.Clone(parent.mirroredTools)
			ch.mu.Unlock()
		}
	}

	// 3. Assemble Child Extensions (shared ChildExtensions + recursive subagent if depth allows + guard/turn-limit hook)
	childExts := slices.Clone(c.opts.ChildExtensions)
	var nestedCtrl *Controller
	if c.depth+1 < c.opts.MaxDepth {
		var nestedExt extensions.InlineExtension
		nestedExt, nestedCtrl = newWithControllerAtDepth(c.opts, c.depth+1, c.spawnCounter)
		childExts = append(childExts, nestedExt)
	}

	guardExt, exceededMaxTurns := c.buildChildGuardExtension(prof, allowedTools, excludedTools, verbatimForkCache, pinnedPrefix, cancelChild)
	childExts = append(childExts, guardExt)
	canWrite := canChildWriteFiles(allowedTools, excludedTools)
	baseStream := c.opts.StreamFn
	if baseStream == nil && parent.registry != nil {
		reg := parent.registry
		apiKey := c.opts.APIKey
		baseStream = func(sCtx context.Context, m ai.Model, tx ai.TranscriptContext, sOpts ai.StreamOptions) *ai.EventStream {
			if apiKey != "" && sOpts.APIKey == "" {
				sOpts.APIKey = apiKey
			}
			return reg.Stream(sCtx, m, tx, sOpts)
		}
	}
	childStreamFn := wrapStreamFnWithContextCheck(baseStream, c.opts.RateLimitBackoffs)

	// 4. Construct runtime.Options
	sessFile := existingSessionFile
	if sessFile == "" {
		sessFile = filepath.Join(runDir, fmt.Sprintf("child_%d.jsonl", ch.snap.Index+1))
	}

	var rtOpts runtime.Options
	var promptToSend string

	if verbatimForkCache {
		// Verbatim Parent Prefix KV-Cache Fork (both initial fork and resumed fork!):
		// - Keep exact parent `tools` declarations (backed by childCwd tool implementations!)
		// - Keep exact `RoleSystem` message (pinned via guardExt OnContext)
		// - Inject specialist instructions in `<subagent_instructions>` on initial fork, or send plain follow-up on resume!
		mirroredForChild := c.rebindToolsToChildCwd(effCwd, mirroredSourceTools, nestedCtrl)
		noAutoCM := false
		rtOpts = runtime.Options{
			Cwd:                effCwd,
			AgentDir:           c.opts.AgentDir,
			SessionDir:         runDir,
			Provider:           prov,
			Model:              modelID,
			APIKey:             c.opts.APIKey,
			ThinkingLevel:      thinking,
			NoBuiltinTools:     true,
			NoMCP:              true,
			NoContextFiles:     true,
			NoSkills:           true,
			AutoEnableCodemode: &noAutoCM,
			CustomTools:        mirroredForChild,
			DisabledBuiltinExtensions: []string{
				runtime.BuiltinMCPName,
				runtime.BuiltinCodemodeName,
				runtime.BuiltinToolSearchName,
			},
			Extensions: []extensions.InlineExtension{guardExt},
			StreamFn:   childStreamFn,
			Registry:   parent.registry,
			Env:        c.opts.Env,
		}
		if isResume {
			rtOpts.SessionFile = sessFile
			promptToSend = taskText
		} else {
			promptToSend = buildForkTaskWithInstructions(prof, allowedTools, excludedTools, outFile, taskText, canWrite)
		}
	} else if isResume {
		// Cold-resume of a fresh/non-verbatim child from persisted .jsonl session file (hits child's own session KV-Cache!)
		rtOpts = runtime.Options{
			Cwd:             effCwd,
			AgentDir:        c.opts.AgentDir,
			SessionDir:      runDir,
			SessionFile:     sessFile,
			Provider:        prov,
			Model:           modelID,
			APIKey:          c.opts.APIKey,
			ThinkingLevel:   thinking,
			NoContextFiles:  !prof.InheritProjectContext,
			NoSkills:        !prof.InheritSkills,
			AllowedTools:    allowedTools,
			ExcludedTools:   excludedTools,
			NoMCP:           len(c.opts.ExtraMCPEntries) == 0,
			ExtraMCPEntries: slices.Clone(c.opts.ExtraMCPEntries),
			CustomTools:     slices.Clone(c.opts.CustomTools),
			NoExtensions:    false,
			Extensions:      childExts,
			StreamFn:        childStreamFn,
			Registry:        parent.registry,
			Env:             c.opts.Env,
		}
		if prof.SystemPromptMode == PromptReplace && prof.SystemPrompt != "" {
			rtOpts.SystemPrompt = buildFreshRoleSystemPrompt(prof, outFile, canWrite)
			rtOpts.HasSystemPromptFlag = true
		} else if prof.SystemPrompt != "" {
			rtOpts.AppendSystemPrompts = []string{buildFreshRoleSystemPrompt(prof, outFile, canWrite)}
		}
		promptToSend = taskText
	} else {
		// Fresh specialist context (or cross-model fork)
		rtOpts = runtime.Options{
			Cwd:             effCwd,
			AgentDir:        c.opts.AgentDir,
			SessionDir:      runDir,
			Provider:        prov,
			Model:           modelID,
			APIKey:          c.opts.APIKey,
			ThinkingLevel:   thinking,
			NoContextFiles:  !prof.InheritProjectContext,
			NoSkills:        !prof.InheritSkills,
			AllowedTools:    allowedTools,
			ExcludedTools:   excludedTools,
			NoMCP:           len(c.opts.ExtraMCPEntries) == 0,
			ExtraMCPEntries: slices.Clone(c.opts.ExtraMCPEntries),
			CustomTools:     slices.Clone(c.opts.CustomTools),
			Extensions:      childExts,
			StreamFn:        childStreamFn,
			Registry:        parent.registry,
			Env:             c.opts.Env,
		}
		roleSys := buildFreshRoleSystemPrompt(prof, outFile, canWrite)
		if prof.SystemPromptMode == PromptReplace && roleSys != "" {
			rtOpts.SystemPrompt = roleSys
			rtOpts.HasSystemPromptFlag = true
		} else if roleSys != "" {
			rtOpts.AppendSystemPrompts = []string{roleSys}
		}
		if ctxMode == ContextFork {
			promptToSend = buildForkTaskWithInstructions(prof, allowedTools, excludedTools, outFile, taskText, canWrite)
		} else {
			promptToSend = buildFreshTaskPrompt(outFile, taskText)
		}
	}

	childRT, err := runtime.New(childCtx, rtOpts)
	if err != nil {
		c.markChildTerminal(ch, StatusFailed, "", err.Error())
		return
	}
	defer childRT.Close()

	// Seed forked transcript when not resuming an existing child session file
	if !isResume && ctxMode == ContextFork && len(parent.forkPrefix) > 0 {
		seedMsgs := cloneTranscriptForChild(parent.forkPrefix, sameModelAsParent)
		if !verbatimForkCache && len(seedMsgs) > 0 && seedMsgs[0].Role == ai.RoleSystem {
			// Cross-model fork: drop parent's system message so child builds its own clean system prompt
			seedMsgs = seedMsgs[1:]
		}
		if len(seedMsgs) > 0 {
			childRT.Agent().ReplaceMessages(seedMsgs)
			for _, m := range seedMsgs {
				_, _ = childRT.SessionManager().AppendMessage(m)
			}
		}
	}

	activeModel := childRT.Agent().Model()
	nowStart := ai.NowMillis()
	actualSessionFile := childRT.SessionManager().SessionFile()
	ch.mu.Lock()
	ch.childRT = childRT
	ch.snap.Status = StatusRunning
	ch.snap.ForkCacheShared = verbatimForkCache
	ch.snap.Provider = activeModel.Provider
	ch.snap.Model = activeModel.ID
	ch.snap.Thinking = string(childRT.Agent().ThinkingLevel())
	ch.snap.SessionFile = actualSessionFile
	ch.snap.StartedAtMs = nowStart
	ch.snap.LastActivityAtMs = nowStart
	pendingFU := slices.Clone(ch.queuedFollowUps)
	ch.queuedFollowUps = nil
	ch.mu.Unlock()

	for _, fu := range pendingFU {
		childRT.FollowUp(fu, nil)
	}

	if onChildProgress != nil {
		onChildProgress()
	}

	// Idle-aware stall watchdog
	stopWatchdog := make(chan struct{})
	defer close(stopWatchdog)
	if !c.opts.DisableWatchdog && c.opts.StallTimeout > 0 {
		go c.runChildStallWatchdog(childCtx, stopWatchdog, rec, ch)
	}

	throttleMs := c.opts.ProgressThrottle.Milliseconds()
	unsub := childRT.Subscribe(func(ev runtime.SessionEvent) {
		if ev.AgentEvent == nil {
			return
		}
		aev := ev.AgentEvent
		now := ai.NowMillis()
		var (
			shouldEmit  bool
			anomalyText string
		)

		ch.mu.Lock()
		ch.snap.LastActivityAtMs = now
		if ch.stallAlerted {
			ch.stallAlerted = false
			if strings.HasPrefix(ch.snap.Anomaly, "stalled:") {
				ch.snap.Anomaly = ""
			}
		}

		switch aev.Type {
		case agent.EventTurnStart:
			ch.snap.TurnCount++

		case agent.EventMessageEnd:
			if aev.Message != nil && aev.Message.Role == ai.RoleAssistant {
				if note := cleanOneLine(aev.Message.TextContent(), 220); note != "" {
					ch.snap.LastNote = note
					shouldEmit = true
				}
			}

		case agent.EventToolExecutionStart:
			ch.snap.ToolCallCount++
			act := summarizeToolCall(aev.ToolName, aev.Args)
			ch.snap.ActiveTool = aev.ToolName
			ch.snap.ActiveAction = act
			ch.activeSteps[aev.ToolCallID] = activeStepMeta{action: act, startedAt: now}
			shouldEmit = true

		case agent.EventToolExecutionUpdate:
			if aev.PartialResult != nil {
				if tail := extractContentTail(aev.PartialResult.Content, 5, 400); tail != "" {
					ch.snap.LiveOutputTail = tail
					if now-ch.lastStreamEmitMs >= throttleMs {
						ch.lastStreamEmitMs = now
						shouldEmit = true
					}
				}
			}

		case agent.EventToolExecutionEnd:
			meta, ok := ch.activeSteps[aev.ToolCallID]
			delete(ch.activeSteps, aev.ToolCallID)
			act := meta.action
			if !ok || act == "" {
				act = aev.ToolName
			}
			var dur int64
			if aev.DurationMs != nil {
				dur = *aev.DurationMs
			} else if meta.startedAt > 0 {
				dur = max(0, now-meta.startedAt)
			}
			resTxt := ""
			if aev.Result != nil {
				resTxt = extractContentText(aev.Result.Content)
				if tail := extractContentTail(aev.Result.Content, 5, 400); tail != "" {
					ch.snap.LiveOutputTail = tail
				}
			}
			step := StepRecord{
				Tool:       aev.ToolName,
				Action:     act,
				StartedAt:  meta.startedAt,
				DurationMs: dur,
				IsError:    aev.IsError,
			}
			if aev.IsError {
				step.ErrorHint = cleanOneLine(resTxt, 160)
				ch.snap.ConsecutiveErrors++
				if !c.opts.DisableWatchdog && c.opts.MaxErrorStreak > 0 &&
					ch.snap.ConsecutiveErrors >= c.opts.MaxErrorStreak && !ch.errorAlerted {
					ch.errorAlerted = true
					ch.snap.Anomaly = fmt.Sprintf("error_streak: %d consecutive failed tool calls (latest: %s -> %s)",
						ch.snap.ConsecutiveErrors, act, nonEmpty(step.ErrorHint, "error"))
					anomalyText = ch.snap.Anomaly
				}
			} else {
				ch.snap.ConsecutiveErrors = 0
				ch.errorAlerted = false
			}
			ch.snap.RecentSteps = append(ch.snap.RecentSteps, step)
			if len(ch.snap.RecentSteps) > MaxRecentSteps {
				ch.snap.RecentSteps = slices.Clone(ch.snap.RecentSteps[len(ch.snap.RecentSteps)-MaxRecentSteps:])
			}
			if ch.snap.ActiveTool == aev.ToolName {
				ch.snap.ActiveTool = ""
				ch.snap.ActiveAction = ""
			}
			shouldEmit = true
		}
		ch.mu.Unlock()

		if anomalyText != "" {
			c.emitEvent(Event{Type: EventAnomaly, Reason: "error_streak", Snapshot: rec.snapshot()})
			if rec.isAsync {
				c.notifyParentAnomaly(rec.snapshot(), childID, anomalyText)
			}
		} else if shouldEmit {
			c.emitEvent(Event{Type: EventProgress, Reason: string(aev.Type), Snapshot: rec.snapshot()})
		}
		if shouldEmit && onChildProgress != nil {
			onChildProgress()
		}
	})
	defer unsub()

	// 5. Execute Prompt! (Record prePromptEntries so usage & cache metrics measure ONLY this child's own LLM requests,
	// never double-counting seeded parent fork messages or prior resumed turns!)
	var preOutMod time.Time
	var preOutSize int64
	var hadPreOut bool
	if outFile != "" {
		if preInfo, stErr := os.Stat(outFile); stErr == nil {
			hadPreOut = true
			preOutMod = preInfo.ModTime()
			preOutSize = preInfo.Size()
		}
	}

	prePromptEntries := len(childRT.SessionManager().Entries())
	_, runErr := childRT.Prompt(childCtx, promptToSend, runtime.PromptOptions{Source: "extension"})

	finalText := ""
	if p := childRT.GetLastAssistantText(); p != nil {
		finalText = strings.TrimSpace(*p)
	}

	// Reconcile child KV-Cache & Usage metrics exclusively across newly appended entries
	allChildEntries := childRT.SessionManager().Entries()
	newChildEntries := allChildEntries
	if prePromptEntries >= 0 && prePromptEntries <= len(allChildEntries) {
		newChildEntries = allChildEntries[prePromptEntries:]
	}
	cacheMetrics := ComputeCacheMetrics(newChildEntries)

	// Record out-of-turn usage onto parent session stats (Pi 1.9.0 pi.AppendUsage)
	recUsage := true
	if c.opts.RecordParentUsage != nil {
		recUsage = *c.opts.RecordParentUsage
	}
	if recUsage && c.pi != nil && !c.shutting.Load() && (cacheMetrics.PromptTokens > 0 || cacheMetrics.OutputTokens > 0) {
		c.pi.AppendUsage(extensions.UsageRecord{
			Kind:     UsageRecordKind,
			Provider: activeModel.Provider,
			Model:    activeModel.ID,
			Usage: ai.Usage{
				Input:       cacheMetrics.InputTokens,
				Output:      cacheMetrics.OutputTokens,
				CacheRead:   cacheMetrics.CacheReadTokens,
				CacheWrite:  cacheMetrics.CacheWriteTokens,
				TotalTokens: cacheMetrics.TotalTokens,
				Cost:        ai.UsageCost{Total: cacheMetrics.Cost},
			},
			Note: fmt.Sprintf("subagent:%s (%s)", prof.Name, childID),
		})
	}

	// Update worktree git diff summary if worktree isolation was active
	ch.mu.Lock()
	ch.snap.Cache = cacheMetrics
	if ch.snap.SessionFile == "" {
		ch.snap.SessionFile = childRT.SessionManager().SessionFile()
	}
	wtPtr := ch.snap.Worktree
	ch.mu.Unlock()
	if wtPtr != nil {
		inspectWorktree(context.Background(), wtPtr)
		ch.mu.Lock()
		ch.snap.Worktree = wtPtr
		ch.mu.Unlock()
	}

	// Persist explicit output file if requested and not written/modified by the child itself during this run
	if outFile != "" && finalText != "" {
		postInfo, postErr := os.Stat(outFile)
		childWroteFile := postErr == nil && (!hadPreOut || !postInfo.ModTime().Equal(preOutMod) || postInfo.Size() != preOutSize)
		if !childWroteFile {
			_ = os.MkdirAll(filepath.Dir(outFile), 0o755)
			_ = os.WriteFile(outFile, []byte(finalText+"\n"), 0o644)
		}
	}

	if exceededMaxTurns.Load() {
		c.markChildTerminal(ch, StatusFailed, finalText, fmt.Sprintf("exceeded maxTurns (%d)", prof.MaxTurns))
		return
	}

	// Check cancellation / runtime errors / assistant stopReason == error
	if childCtx.Err() != nil {
		if errors.Is(childCtx.Err(), context.DeadlineExceeded) {
			c.markChildTerminal(ch, StatusFailed, finalText, "subagent timed out")
		} else {
			c.markChildTerminal(ch, StatusStopped, finalText, "stopped")
		}
		return
	}
	if runErr != nil {
		c.markChildTerminal(ch, StatusFailed, finalText, runErr.Error())
		return
	}
	msgs := childRT.Agent().Messages()
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == ai.RoleAssistant {
			if msgs[i].StopReason == ai.StopError {
				c.markChildTerminal(ch, StatusFailed, finalText, nonEmpty(msgs[i].ErrorMessage, "subagent model error"))
				return
			}
			if msgs[i].StopReason == ai.StopAborted {
				c.markChildTerminal(ch, StatusStopped, finalText, "aborted")
				return
			}
			break
		}
	}

	// 6. Optional Host Verification Gate (`gate: "go test ./..."`)
	if gateCmd != "" {
		passed, gateOut := c.runHostVerificationGate(childCtx, effCwd, gateCmd)
		ch.mu.Lock()
		ch.snap.GatePassed = &passed
		ch.snap.GateOutput = gateOut
		ch.mu.Unlock()
		if !passed {
			c.markChildTerminal(ch, StatusFailed, finalText, fmt.Sprintf("verification gate failed (%s):\n%s", gateCmd, gateOut))
			return
		}
	}

	// Format output according to outputMode ("file-only" vs bounded 50KB inline)
	presented := formatChildFinalOutput(finalText, outFile, outMode)
	c.markChildTerminal(ch, StatusCompleted, presented, "")
}

func (c *Controller) markChildTerminal(ch *childState, st RunStatus, output, errMsg string) {
	now := ai.NowMillis()
	ch.mu.Lock()
	ch.snap.Status = st
	ch.snap.ActiveTool = ""
	ch.snap.ActiveAction = ""
	ch.snap.EndedAtMs = now
	if ch.snap.StartedAtMs > 0 {
		ch.snap.ElapsedMs = max(0, now-ch.snap.StartedAtMs)
	}
	ch.snap.Output = output
	ch.snap.Error = errMsg
	if st == StatusCompleted {
		ch.snap.Anomaly = ""
	}
	if ch.snap.SessionFile != "" && st != StatusStopped {
		if _, err := os.Stat(ch.snap.SessionFile); err == nil {
			ch.snap.Resumable = true
		}
	}
	ch.mu.Unlock()
}

func (c *Controller) finalizeRun(rec *runRecord) {
	now := ai.NowMillis()
	snap := rec.snapshot()

	finalStatus := StatusCompleted
	var errs []string
	for _, cs := range snap.Children {
		switch cs.Status {
		case StatusFailed:
			finalStatus = StatusFailed
			if cs.Error != "" {
				errs = append(errs, fmt.Sprintf("%s (%s): %s", cs.Agent, cs.ID, cs.Error))
			}
		case StatusStopped:
			if finalStatus != StatusFailed {
				finalStatus = StatusStopped
			}
			if cs.Error != "" {
				errs = append(errs, fmt.Sprintf("%s (%s): %s", cs.Agent, cs.ID, cs.Error))
			}
		}
	}

	combinedOut := renderCombinedRunOutput(snap, finalStatus)
	combinedErr := strings.Join(errs, "; ")

	rec.mu.Lock()
	rec.snap.Status = finalStatus
	rec.snap.EndedAtMs = now
	if rec.snap.StartedAtMs > 0 {
		rec.snap.ElapsedMs = max(0, now-rec.snap.StartedAtMs)
	}
	rec.snap.Output = combinedOut
	rec.snap.Error = combinedErr
	isAsync := rec.snap.Async
	suppress := rec.suppressNot
	rec.mu.Unlock()

	finalSnap := rec.snapshot()
	if c.pi != nil && !c.shutting.Load() {
		c.pi.AppendEntry(LedgerEntryType, finalSnap)
		if c.pi.Events() != nil {
			c.pi.Events().Emit("subagent:completed", finalSnap)
		}
	}
	c.emitEvent(Event{Type: EventCompleted, Reason: string(finalStatus), Snapshot: finalSnap})

	if !isAsync || suppress || c.pi == nil || c.shutting.Load() {
		return
	}
	autoWake := true
	if c.opts.AutoWakeup != nil {
		autoWake = *c.opts.AutoWakeup
	}
	if !autoWake {
		return
	}

	// Append-only FollowUp completion wakeup -> 100% parent Prefix KV-Cache preserved!
	c.pi.SendMessage(extensions.CustomMessage{
		CustomType: NotificationType,
		Content:    formatAsyncCompletionWakeup(finalSnap),
		Display:    true,
		Details:    finalSnap,
	}, &extensions.SendMessageOptions{
		TriggerTurn: extensions.BoolPtr(true),
		DeliverAs:   extensions.DeliverFollowUp,
	})
}

func isTransientRateLimitOrTPMError(errMsg string) bool {
	if errMsg == "" {
		return false
	}
	low := strings.ToLower(errMsg)
	for _, perm := range []string{
		"401", "402", "403", "unauthorized", "invalid api key", "authentication",
		"insufficient_quota", "insufficient balance", "available balance", "billing",
		"monthly usage limit", "out of budget",
	} {
		if strings.Contains(low, perm) {
			return false
		}
	}
	for _, transient := range []string{
		"429", "tpm", "tokens per minute", "rate limit", "rate_limit", "rate-limit",
		"too many requests", "throttl", "overloaded", "529", "503", "server_busy",
		"reduce the request frequency",
	} {
		if strings.Contains(low, transient) {
			return true
		}
	}
	return false
}

func wrapStreamFnWithContextCheck(base ai.StreamFn, rateLimitBackoffs []time.Duration) ai.StreamFn {
	if base == nil {
		return nil
	}
	makeAborted := func(m ai.Model, err error) ai.Message {
		msg := "aborted"
		if err != nil {
			msg = err.Error()
		}
		return ai.Message{
			Role:         ai.RoleAssistant,
			Provider:     m.Provider,
			Model:        m.ID,
			StopReason:   ai.StopAborted,
			ErrorMessage: msg,
			Timestamp:    ai.NowMillis(),
		}
	}
	return func(sCtx context.Context, m ai.Model, tx ai.TranscriptContext, sOpts ai.StreamOptions) *ai.EventStream {
		if err := sCtx.Err(); err != nil {
			s := ai.NewEventStream(2)
			abortedMsg := makeAborted(m, err)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventError, Reason: ai.StopAborted, Error: &abortedMsg})
			s.End(&abortedMsg)
			return s
		}
		out := ai.NewEventStream(64)
		go func() {
			attempt := 0
			for {
				inner := base(sCtx, m, tx, sOpts)
				evCh := inner.Events()
				ctxDone := sCtx.Done()
				var cancelGrace <-chan time.Time
				var graceTimer *time.Timer
				stopGrace := func() {
					if graceTimer != nil {
						graceTimer.Stop()
						graceTimer = nil
					}
				}

				emittedDelta := false
				var bufferedStart []ai.AssistantMessageEvent
				retryableErr := false

			streamLoop:
				for {
					select {
					case ev, ok := <-evCh:
						if !ok {
							stopGrace()
							res := inner.Result()
							if !emittedDelta && res.StopReason == ai.StopError &&
								attempt < len(rateLimitBackoffs) &&
								sCtx.Err() == nil &&
								isTransientRateLimitOrTPMError(res.ErrorMessage) {
								retryableErr = true
								break streamLoop
							}
							for _, bEv := range bufferedStart {
								out.Push(bEv)
							}
							out.End(&res)
							return
						}
						if !emittedDelta {
							switch ev.Type {
							case ai.AssistantEventStart:
								bufferedStart = append(bufferedStart, ev)
								continue
							case ai.AssistantEventError:
								if ev.Error != nil && attempt < len(rateLimitBackoffs) &&
									sCtx.Err() == nil &&
									isTransientRateLimitOrTPMError(ev.Error.ErrorMessage) {
									// Defer error push until channel closes so we can cleanly retry admission 429/TPM!
									bufferedStart = append(bufferedStart, ev)
									continue
								}
							}
							for _, bEv := range bufferedStart {
								out.Push(bEv)
							}
							bufferedStart = nil
							emittedDelta = true
						}
						out.Push(ev)

					case <-ctxDone:
						ctxDone = nil
						graceTimer = time.NewTimer(100 * time.Millisecond)
						cancelGrace = graceTimer.C

					case <-cancelGrace:
						stopGrace()
						abortedMsg := makeAborted(m, sCtx.Err())
						out.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventError, Reason: ai.StopAborted, Error: &abortedMsg})
						out.End(&abortedMsg)
						return
					}
				}

				if !retryableErr {
					return
				}
				delay := rateLimitBackoffs[attempt]
				attempt++
				waitTimer := time.NewTimer(delay)
				select {
				case <-waitTimer.C:
				case <-sCtx.Done():
					waitTimer.Stop()
					abortedMsg := makeAborted(m, sCtx.Err())
					out.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventError, Reason: ai.StopAborted, Error: &abortedMsg})
					out.End(&abortedMsg)
					return
				}
			}
		}()
		return out
	}
}

func (c *Controller) buildChildGuardExtension(
	prof AgentProfile,
	allowedTools []string,
	excludedTools []string,
	pinParentSystem bool,
	forkPrefix []ai.Message,
	cancelChild context.CancelFunc,
) (extensions.InlineExtension, *atomic.Bool) {
	var allowedSet map[string]bool
	if len(allowedTools) > 0 {
		allowedSet = make(map[string]bool, len(allowedTools))
		for _, n := range allowedTools {
			allowedSet[n] = true
		}
	}
	excludedSet := make(map[string]bool, len(excludedTools))
	for _, n := range excludedTools {
		excludedSet[n] = true
	}

	var pinnedSys *ai.Message
	if pinParentSystem && len(forkPrefix) > 0 && forkPrefix[0].Role == ai.RoleSystem {
		cp := forkPrefix[0].Clone()
		pinnedSys = &cp
	}

	var turns atomic.Int32
	exceededMaxTurns := &atomic.Bool{}

	ext := extensions.NewExtension("subagent-guard", func(pi extensions.API) error {
		pi.OnToolCall(func(_ extensions.Context, ev extensions.ToolCallEvent) (*extensions.ToolCallResult, error) {
			if excludedSet[ev.ToolName] {
				return &extensions.ToolCallResult{
					Block:  true,
					Reason: fmt.Sprintf("Tool %q is disabled inside subagent %q", ev.ToolName, prof.Name),
				}, nil
			}
			if allowedSet != nil && !allowedSet[ev.ToolName] {
				return &extensions.ToolCallResult{
					Block:  true,
					Reason: fmt.Sprintf("Tool %q is not permitted for subagent %q (allowed tools: %s)", ev.ToolName, prof.Name, strings.Join(allowedTools, ", ")),
				}, nil
			}
			if prof.MaxTurns > 0 {
				cur := int(turns.Load())
				if cur > prof.MaxTurns {
					if cur > prof.MaxTurns+1 {
						exceededMaxTurns.Store(true)
						if cancelChild != nil {
							cancelChild()
						}
					}
					return &extensions.ToolCallResult{
						Block:  true,
						Reason: fmt.Sprintf("Turn budget (%d) reached for subagent %q: do not call more tools; provide your final synthesis now.", prof.MaxTurns, prof.Name),
					}, nil
				}
			}
			return nil, nil
		})

		if pinnedSys != nil {
			pi.OnContext(func(_ extensions.Context, ev extensions.ContextEvent) ([]ai.Message, error) {
				if len(ev.Messages) == 0 {
					return ev.Messages, nil
				}
				out := make([]ai.Message, 0, len(ev.Messages))
				out = append(out, pinnedSys.Clone())
				for i, m := range ev.Messages {
					if i == 0 && m.Role == ai.RoleSystem {
						continue
					}
					// Drop any mid-conversation RoleSystem delta so messages[0..K] stay 100% byte-identical to parent!
					if m.Role == ai.RoleSystem {
						continue
					}
					out = append(out, m)
				}
				return out, nil
			})
		}

		if prof.MaxTurns > 0 {
			pi.OnTurnStart(func(_ extensions.Context, _ extensions.TurnStartEvent) error {
				cur := int(turns.Add(1))
				if cur > prof.MaxTurns+2 {
					exceededMaxTurns.Store(true)
					if cancelChild != nil {
						cancelChild()
					}
				}
				return nil
			})
			pi.OnToolResult(func(_ extensions.Context, ev extensions.ToolResultEvent) (*extensions.ToolResultPatch, error) {
				if int(turns.Load()) == prof.MaxTurns {
					note := fmt.Sprintf("\n\n[System Note: Maximum turn budget (%d/%d) reached for subagent %q. Do NOT call any more tools — synthesize and return your complete final response now.]",
						prof.MaxTurns, prof.MaxTurns, prof.Name)
					patched := make([]ai.ContentBlock, len(ev.Content)+1)
					copy(patched, ev.Content)
					patched[len(ev.Content)] = ai.TextBlock(note)
					return &extensions.ToolResultPatch{Content: patched}, nil
				}
				return nil, nil
			})
		}
		return nil
	})
	return ext, exceededMaxTurns
}

// rebindToolsToChildCwd keeps the exact Name, Description, and Parameters of parentTools (preserving
// 100% of the parent's `tools` JSON schema hash on `fork`) while binding built-in file/shell tools
// (`read`, `write`, `edit`, `bash`, `grep`, `find`, `ls`, `powershell`) to childCwd!
func (c *Controller) rebindToolsToChildCwd(childCwd string, parentTools []agent.Tool, nestedCtrl *Controller) []agent.Tool {
	freshBuiltins := make(map[string]agent.Tool)
	for _, bt := range tools.AllBuiltinTools(childCwd) {
		freshBuiltins[bt.Name] = bt
	}
	for _, ct := range c.opts.CustomTools {
		freshBuiltins[ct.Name] = ct
	}

	out := make([]agent.Tool, len(parentTools))
	for i, pt := range parentTools {
		mirrored := agent.Tool{
			Name:         pt.Name,
			Label:        pt.Label,
			Description:  pt.Description,
			Parameters:   pt.Parameters,
			OutputSchema: pt.OutputSchema,
			Exposure:     agent.ExposureDirect,
		}
		if impl, ok := freshBuiltins[pt.Name]; ok && impl.Execute != nil {
			execFn := impl.Execute
			mirrored.Execute = execFn
		} else if pt.Name == ToolName && nestedCtrl != nil {
			mirrored.Execute = func(ctx context.Context, tcID string, params map[string]any, onUpd agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
				return nestedCtrl.executeTool(ctx, tcID, params, onUpd, nil)
			}
		} else if pt.Execute != nil && pt.Name != ToolName {
			mirrored.Execute = pt.Execute
		} else {
			nameCopy := pt.Name
			mirrored.Execute = func(_ context.Context, _ string, _ map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
				return errorToolResult(fmt.Sprintf("Tool %q is unavailable in forked subagent", nameCopy)), nil
			}
		}
		out[i] = mirrored
	}
	return out
}

func (c *Controller) resolveChildModel(prof AgentProfile, callSpec string, ctxMode ContextMode, parent parentEnvSnapshot) (provider, modelID string, thinking ai.ThinkingLevel) {
	spec := strings.TrimSpace(callSpec)
	if spec == "" {
		spec = strings.TrimSpace(prof.Model)
	}
	if spec == "" {
		spec = strings.TrimSpace(c.opts.DefaultModel)
	}

	var specThinking ai.ThinkingLevel
	if colon := strings.LastIndexByte(spec, ':'); colon >= 0 {
		cand := ai.ThinkingLevel(spec[colon+1:])
		if ai.IsValidThinkingLevel(string(cand)) {
			specThinking = cand
			spec = spec[:colon]
		}
	}

	if spec != "" {
		provider = c.opts.DefaultProvider
		modelID = spec
		if slash := strings.IndexByte(spec, '/'); slash > 0 && parent.registry != nil {
			if _, hasProv := parent.registry.Provider(spec[:slash]); hasProv {
				provider = spec[:slash]
				modelID = spec[slash+1:]
			}
		}
	} else if c.opts.DefaultProvider != "" {
		provider = c.opts.DefaultProvider
	} else if parent.model != nil {
		provider = parent.model.Provider
		modelID = parent.model.ID
	}

	// Thinking precedence: `:thinking` suffix -> (on same-model fork, preserve parent thinking to match chat-template prefix!) -> prof.Thinking -> opts.DefaultThinking -> parent.thinking
	switch {
	case specThinking != "":
		thinking = specThinking
	case ctxMode == ContextFork && spec == "" && parent.thinking != "":
		thinking = parent.thinking
	case prof.Thinking != "":
		thinking = prof.Thinking
	case c.opts.DefaultThinking != "":
		thinking = c.opts.DefaultThinking
	default:
		thinking = parent.thinking
	}
	return provider, modelID, thinking
}

func cloneTranscriptForChild(msgs []ai.Message, sameModel bool) []ai.Message {
	out := make([]ai.Message, 0, len(msgs))
	for _, m := range msgs {
		cp := m.Clone()
		if !sameModel && cp.Role == ai.RoleAssistant && len(cp.Content) > 0 {
			// When switching models across providers on fork, convert signed/provider-specific thinking blocks to plain text
			converted := make([]ai.ContentBlock, 0, len(cp.Content))
			for _, b := range cp.Content {
				if b.Type == ai.ContentThinking {
					if strings.TrimSpace(b.Thinking) != "" {
						converted = append(converted, ai.TextBlock("<inherited_thinking>\n"+b.Thinking+"\n</inherited_thinking>"))
					}
					continue
				}
				converted = append(converted, b)
			}
			cp.Content = converted
		}
		out = append(out, cp)
	}
	return out
}

func canChildWriteFiles(allowedTools, excludedTools []string) bool {
	if slices.Contains(excludedTools, "write") {
		return false
	}
	if len(allowedTools) == 0 {
		return true
	}
	return slices.Contains(allowedTools, "write")
}

func buildFreshRoleSystemPrompt(prof AgentProfile, outputFile string, canWrite bool) string {
	var sb strings.Builder
	if strings.TrimSpace(prof.SystemPrompt) != "" {
		sb.WriteString(strings.TrimSpace(prof.SystemPrompt))
		sb.WriteString("\n\n")
	}
	sb.WriteString("Subagent execution contract:\n")
	sb.WriteString("- Work autonomously within your assigned scope; do not ask interactive user questions unless genuinely blocked.\n")
	if outputFile != "" {
		if canWrite {
			fmt.Fprintf(&sb, "- Save your complete deliverable to %s (or return it completely in your final response so the host saves it).\n", outputFile)
		} else {
			fmt.Fprintf(&sb, "- Return your complete deliverable in your final response (do not attempt to write files directly; the host will persist your response to %s).\n", outputFile)
		}
	}
	return strings.TrimSpace(sb.String())
}

func buildFreshTaskPrompt(outputFile, task string) string {
	if outputFile == "" {
		return task
	}
	return fmt.Sprintf("%s\n\n[Deliverable path: %s]", task, outputFile)
}

func buildForkTaskWithInstructions(prof AgentProfile, allowedTools, excludedTools []string, outputFile, task string, canWrite bool) string {
	var sb strings.Builder
	sb.WriteString("<subagent_instructions>\n")
	fmt.Fprintf(&sb, "You are running as a forked `%s` subagent with read access to the inherited parent conversation above.\n", prof.Name)
	if len(allowedTools) > 0 {
		fmt.Fprintf(&sb, "Permitted tools for this subagent: %s (do NOT call any other declared tools).\n", strings.Join(allowedTools, ", "))
	} else if len(excludedTools) > 0 {
		fmt.Fprintf(&sb, "Excluded tools: %s.\n", strings.Join(excludedTools, ", "))
	}
	if outputFile != "" {
		if canWrite {
			fmt.Fprintf(&sb, "Deliverable file: %s (write it directly or return the complete report in your final response).\n", outputFile)
		} else {
			fmt.Fprintf(&sb, "Deliverable file: %s (read-only profile: return the complete report in your final response and the host will save it).\n", outputFile)
		}
	}
	if strings.TrimSpace(prof.SystemPrompt) != "" {
		sb.WriteString("\n")
		sb.WriteString(strings.TrimSpace(prof.SystemPrompt))
		sb.WriteString("\n")
	}
	sb.WriteString("</subagent_instructions>\n\n")
	sb.WriteString(task)
	return sb.String()
}

func (c *Controller) runHostVerificationGate(ctx context.Context, cwd, gateCmd string) (bool, string) {
	gateTimeout := c.opts.GateTimeout
	if gateTimeout <= 0 {
		gateTimeout = DefaultGateTimeout
	}
	shellKind := "bash"
	if stdruntime.GOOS == "windows" {
		shellKind = "powershell"
	}
	res, _, err := tools.ExecuteShellCommand(ctx, shellKind, gateCmd, cwd, nil, gateTimeout.Seconds(), nil)
	trunc := tools.TruncateTail(strings.TrimSpace(res.Output), 8*1024, 200)
	if err != nil {
		if strings.HasPrefix(err.Error(), "timeout:") {
			msg := fmt.Sprintf("gate command timed out after %v", gateTimeout)
			if trunc.Content != "" {
				msg = trunc.Content + "\n\n" + msg
			}
			return false, msg
		}
		if trunc.Content != "" {
			return false, trunc.Content + "\n" + err.Error()
		}
		return false, err.Error()
	}
	if res.Cancelled {
		return false, nonEmpty(trunc.Content, "gate cancelled")
	}
	if res.ExitCode != nil && *res.ExitCode != 0 {
		if trunc.Content == "" {
			return false, fmt.Sprintf("exit code %d", *res.ExitCode)
		}
		return false, trunc.Content
	}
	return true, trunc.Content
}

func (c *Controller) runChildStallWatchdog(ctx context.Context, stop <-chan struct{}, rec *runRecord, ch *childState) {
	tickDur := c.opts.StallTimeout / 3
	if tickDur < 25*time.Millisecond {
		tickDur = 25 * time.Millisecond
	}
	if tickDur > 5*time.Second {
		tickDur = 5 * time.Second
	}
	ticker := time.NewTicker(tickDur)
	defer ticker.Stop()
	stallMs := max(int64(1), c.opts.StallTimeout.Milliseconds())

	for {
		select {
		case <-stop:
			return
		case <-ctx.Done():
			return
		case <-ticker.C:
			now := ai.NowMillis()
			var anomaly string
			var childID string
			ch.mu.Lock()
			if ch.snap.Status == StatusRunning && !ch.stallAlerted && ch.snap.LastActivityAtMs > 0 {
				idle := now - ch.snap.LastActivityAtMs
				if idle >= stallMs {
					ch.stallAlerted = true
					act := nonEmpty(ch.snap.ActiveAction, nonEmpty(ch.snap.ActiveTool, "awaiting model stream"))
					anomaly = fmt.Sprintf("stalled: no token or tool output for %dms (active: %s)", idle, act)
					ch.snap.Anomaly = anomaly
					childID = ch.id
				}
			}
			ch.mu.Unlock()
			if anomaly != "" {
				snap := rec.snapshot()
				c.emitEvent(Event{Type: EventAnomaly, Reason: "stall", Snapshot: snap})
				if snap.Async {
					c.notifyParentAnomaly(snap, childID, anomaly)
				}
			}
		}
	}
}

func (c *Controller) notifyParentAnomaly(snap RunSnapshot, childID, anomaly string) {
	if c.pi == nil || c.shutting.Load() {
		return
	}
	autoWake := true
	if c.opts.AutoWakeup != nil {
		autoWake = *c.opts.AutoWakeup
	}
	if !autoWake {
		return
	}
	msg := fmt.Sprintf("[Subagent %s ANOMALY] (%s)\n%s\nUse subagent({ action: 'status', id: %q }), subagent({ action: 'steer', id: %q, message: '...' }), or subagent({ action: 'stop', id: %q }).",
		childID, snap.Mode, anomaly, snap.ID, childID, snap.ID)
	c.pi.SendMessage(extensions.CustomMessage{
		CustomType: AnomalyNotificationType,
		Content:    msg,
		Display:    true,
		Details:    snap,
	}, &extensions.SendMessageOptions{
		TriggerTurn: extensions.BoolPtr(true),
		DeliverAs:   extensions.DeliverFollowUp,
	})
}

// --- Management & Lifecycle Actions ---

func (c *Controller) handleAction(ctx context.Context, action string, params map[string]any, onUpdate agent.ToolUpdateCallback, parent parentEnvSnapshot) (agent.ToolResult, error) {
	switch action {
	case "list":
		scope := AgentScope(strParam(params, "agentScope"))
		search := strings.ToLower(strings.TrimSpace(strParam(params, "search")))
		profiles := c.Agents(parent.cwd, scope)
		var matched []AgentProfile
		for _, p := range profiles {
			if search == "" ||
				strings.Contains(strings.ToLower(p.Name), search) ||
				strings.Contains(strings.ToLower(p.Description), search) ||
				slices.ContainsFunc(p.Aliases, func(a string) bool { return strings.Contains(strings.ToLower(a), search) }) {
				matched = append(matched, p)
			}
		}
		var sb strings.Builder
		fmt.Fprintf(&sb, "Available subagents (%d):\n", len(matched))
		for _, p := range matched {
			aliasPart := ""
			if len(p.Aliases) > 0 {
				aliasPart = fmt.Sprintf(" [aliases: %s]", strings.Join(p.Aliases, ", "))
			}
			toolsDesc := "inherit"
			if !p.InheritTools && len(p.Tools) > 0 {
				toolsDesc = strings.Join(p.Tools, ",")
			}
			fmt.Fprintf(&sb, "- %s (%s, context=%s, tools=%s)%s: %s\n",
				p.Name, p.Source, p.DefaultContext, toolsDesc, aliasPart, p.Description)
		}
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(strings.TrimSpace(sb.String()))},
			Details: map[string]any{"agents": matched},
		}, nil

	case "get":
		name := strParam(params, "agent")
		if name == "" {
			return errorToolResult("action='get' requires 'agent'."), nil
		}
		profiles := c.Agents(parent.cwd, AgentScope(strParam(params, "agentScope")))
		prof, ok, suggestions := ResolveAgent(profiles, name)
		if !ok {
			return errorToolResult(fmt.Sprintf("Subagent %q not found. Available: %s", name, strings.Join(suggestions, ", "))), nil
		}
		raw, _ := json.MarshalIndent(prof, "", "  ")
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(string(raw))},
			Details: prof,
		}, nil

	case "status":
		targetID := strings.TrimSpace(strParam(params, "id"))
		view := strings.ToLower(strings.TrimSpace(strParam(params, "view")))
		lines := intParam(params, "lines", 80)
		if lines <= 0 {
			lines = 80
		}
		if lines > 500 {
			lines = 500
		}
		if targetID == "" {
			runs := c.ListRuns()
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(formatFleetTable(runs))},
				Details: map[string]any{"runs": runs},
			}, nil
		}
		rec, child := c.resolveRunAndChild(targetID, intParam(params, "index", -1))
		if rec == nil {
			return errorToolResult(fmt.Sprintf("Run %q not found.", targetID)), nil
		}
		snap := rec.snapshot()
		if view == "transcript" && child != nil {
			txText := readChildTranscriptTail(child.snapshot(ai.NowMillis()), lines)
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(txText)},
				Details: snap,
			}, nil
		}
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(formatDetailedRunStatus(snap))},
			Details: snap,
		}, nil

	case "wait":
		var targetIDs []string
		if singleID := strings.TrimSpace(strParam(params, "id")); singleID != "" {
			targetIDs = append(targetIDs, singleID)
		}
		for _, extraID := range stringListParam(params, "ids") {
			if trimmed := strings.TrimSpace(extraID); trimmed != "" && !slices.Contains(targetIDs, trimmed) {
				targetIDs = append(targetIDs, trimmed)
			}
		}
		waitMode := strings.ToLower(strings.TrimSpace(strParam(params, "waitMode")))
		if waitMode != "" && waitMode != "all" && waitMode != "any" {
			return errorToolResult(fmt.Sprintf("Invalid waitMode %q (expected 'all' or 'any').", waitMode)), nil
		}
		waitDur := DefaultWaitTimeout
		if tms := intParam(params, "timeoutMs", 0); tms > 0 {
			waitDur = time.Duration(tms) * time.Millisecond
		}
		return c.waitAction(ctx, targetIDs, waitMode, waitDur)

	case "steer":
		targetID := strings.TrimSpace(strParam(params, "id"))
		msg := strings.TrimSpace(strParam(params, "message"))
		if targetID == "" || msg == "" {
			return errorToolResult("action='steer' requires both 'id' and 'message'."), nil
		}
		mode := strings.ToLower(strings.TrimSpace(strParam(params, "mode")))
		if mode == "" {
			mode = "steer"
		}
		rec, ch := c.resolveRunAndChild(targetID, intParam(params, "index", -1))
		if rec == nil || ch == nil {
			return errorToolResult(fmt.Sprintf("Subagent target %q not found.", targetID)), nil
		}
		ch.mu.Lock()
		rt := ch.childRT
		st := ch.snap.Status
		resumable := ch.snap.Resumable
		if rt == nil && mode == "follow_up" && (st == StatusQueued || resumable) {
			ch.queuedFollowUps = append(ch.queuedFollowUps, msg)
			ch.mu.Unlock()
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("Queued follow_up message for subagent %s.", ch.id))},
				Details: map[string]any{"id": ch.id, "deliveryStatus": "queued"},
			}, nil
		}
		ch.mu.Unlock()
		if rt == nil || st != StatusRunning {
			if resumable {
				return errorToolResult(fmt.Sprintf("Subagent %s is already %s (resumable); use action='resume' with id=%q and message=... to continue it.", ch.id, st, ch.id)), nil
			}
			return errorToolResult(fmt.Sprintf("Subagent %s is not currently running (status=%s).", ch.id, st)), nil
		}
		delivery := "delivered"
		if mode == "follow_up" {
			rt.FollowUp(msg, nil)
			delivery = "queued"
		} else {
			rt.Steer(msg, nil)
		}
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("Steer (%s) %s to running subagent %s.", mode, delivery, ch.id))},
			Details: map[string]any{"id": ch.id, "mode": mode, "deliveryStatus": delivery},
		}, nil

	case "resume":
		targetID := strings.TrimSpace(strParam(params, "id"))
		msg := strings.TrimSpace(strParam(params, "message"))
		if targetID == "" || msg == "" {
			return errorToolResult("action='resume' requires both 'id' and 'message'."), nil
		}
		isAsync := boolParam(params, "async", false) || boolParam(params, "background", false)
		timeout := c.opts.DefaultTimeout
		if tms := intParam(params, "timeoutMs", intParam(params, "maxRuntimeMs", 0)); tms > 0 {
			timeout = time.Duration(tms) * time.Millisecond
		}
		return c.resumeChildAction(ctx, targetID, intParam(params, "index", -1), msg, isAsync, timeout, onUpdate, parent)

	case "stop", "interrupt":
		targetID := strings.TrimSpace(strParam(params, "id"))
		if targetID == "" {
			return errorToolResult(fmt.Sprintf("action=%q requires 'id' (or id='all').", action)), nil
		}
		txt, count := c.stopRun(targetID)
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(txt)},
			Details: map[string]any{"stoppedCount": count, "target": targetID},
		}, nil

	case "worktree.cleanup":
		targetID := strings.TrimSpace(strParam(params, "id"))
		force := boolParam(params, "force", false)
		if targetID == "" {
			return errorToolResult("action='worktree.cleanup' requires 'id'."), nil
		}
		rec, ch := c.resolveRunAndChild(targetID, intParam(params, "index", -1))
		if rec == nil || ch == nil {
			return errorToolResult(fmt.Sprintf("Run %q not found.", targetID)), nil
		}
		ch.mu.Lock()
		st := ch.snap.Status
		wt := ch.snap.Worktree
		ch.mu.Unlock()
		if st == StatusRunning || st == StatusQueued {
			return errorToolResult(fmt.Sprintf("Cannot clean up worktree while subagent %s is %s.", ch.id, st)), nil
		}
		if err := removeWorktree(ctx, wt, force); err != nil {
			return errorToolResult(err.Error()), nil
		}
		ch.mu.Lock()
		ch.snap.Worktree = wt
		ch.snap.Resumable = false
		ch.mu.Unlock()
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("Cleaned up worktree for %s (%s).", ch.id, wt.Path))},
			Details: rec.snapshot(),
		}, nil

	default:
		return errorToolResult(fmt.Sprintf("Unknown action %q. Valid actions: list, get, status, wait, steer, resume, stop, interrupt, worktree.cleanup.", action)), nil
	}
}

func (c *Controller) waitAction(ctx context.Context, targetIDs []string, waitMode string, timeout time.Duration) (agent.ToolResult, error) {
	waitCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	waitChannels := func(channels []<-chan struct{}, mode string) {
		if len(channels) == 0 {
			return
		}
		if mode == "all" {
			for _, dc := range channels {
				select {
				case <-dc:
				case <-waitCtx.Done():
					return
				}
			}
			return
		}
		anyDone := make(chan struct{})
		var once sync.Once
		for _, dc := range channels {
			go func(ch <-chan struct{}) {
				select {
				case <-ch:
					once.Do(func() { close(anyDone) })
				case <-waitCtx.Done():
				}
			}(dc)
		}
		select {
		case <-anyDone:
		case <-waitCtx.Done():
		}
	}

	if len(targetIDs) > 0 {
		if waitMode == "" {
			waitMode = "all"
		}
		recs := make([]*runRecord, 0, len(targetIDs))
		var activeChannels []<-chan struct{}
		alreadyDone := false
		for _, tid := range targetIDs {
			rec, _ := c.resolveRunAndChild(tid, -1)
			if rec == nil {
				return errorToolResult(fmt.Sprintf("Run %q not found.", tid)), nil
			}
			if !slices.Contains(recs, rec) {
				recs = append(recs, rec)
				rec.mu.Lock()
				ch := rec.doneCh
				rec.mu.Unlock()
				if ch != nil {
					activeChannels = append(activeChannels, ch)
				} else {
					alreadyDone = true
				}
			}
		}
		if !(waitMode == "any" && alreadyDone) {
			waitChannels(activeChannels, waitMode)
		}
		if len(recs) == 1 {
			snap := recs[0].snapshot()
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(formatDetailedRunStatus(snap))},
				Details: snap,
			}, nil
		}
		snaps := make([]RunSnapshot, len(recs))
		var blocks []string
		for i, r := range recs {
			snaps[i] = r.snapshot()
			blocks = append(blocks, formatDetailedRunStatus(snaps[i]))
		}
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(strings.Join(blocks, "\n\n---\n\n"))},
			Details: map[string]any{"runs": snaps, "waitMode": waitMode},
		}, nil
	}

	if waitMode == "" {
		waitMode = "any"
	}
	c.mu.RLock()
	var channels []<-chan struct{}
	for _, id := range c.order {
		if r := c.runs[id]; r != nil {
			r.mu.Lock()
			if r.doneCh != nil {
				channels = append(channels, r.doneCh)
			}
			r.mu.Unlock()
		}
	}
	c.mu.RUnlock()

	waitChannels(channels, waitMode)
	runs := c.ListRuns()
	return agent.ToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(formatFleetTable(runs))},
		Details: map[string]any{"runs": runs, "waitMode": waitMode},
	}, nil
}

func (c *Controller) resumeChildAction(
	ctx context.Context,
	targetID string,
	childIdx int,
	message string,
	isAsync bool,
	timeout time.Duration,
	onUpdate agent.ToolUpdateCallback,
	parent parentEnvSnapshot,
) (agent.ToolResult, error) {
	srcRec, srcChild := c.resolveRunAndChild(targetID, childIdx)
	if srcRec == nil || srcChild == nil {
		return errorToolResult(fmt.Sprintf("Subagent %q not found.", targetID)), nil
	}
	srcSnap := srcChild.snapshot(ai.NowMillis())
	if srcSnap.Status == StatusRunning || srcSnap.Status == StatusQueued {
		return errorToolResult(fmt.Sprintf("Subagent %s is still %s; use action='steer' instead of 'resume'.", srcChild.id, srcSnap.Status)), nil
	}
	if !srcSnap.Resumable || srcSnap.SessionFile == "" {
		return errorToolResult(fmt.Sprintf("Subagent %s is not resumable (status=%s).", srcChild.id, srcSnap.Status)), nil
	}
	if _, err := os.Stat(srcSnap.SessionFile); err != nil {
		return errorToolResult(fmt.Sprintf("Stored session file for %s is missing (%s).", srcChild.id, srcSnap.SessionFile)), nil
	}

	// Atomically check exclusive revival lease under srcChild.mu to prevent concurrent duplicate resumes
	srcChild.mu.Lock()
	if srcChild.activeRevivalID != "" {
		activeID := srcChild.activeRevivalID
		srcChild.mu.Unlock()
		return errorToolResult(fmt.Sprintf("Subagent %s already has an active resumed run (%s) in flight; wait for or steer %s instead.", srcChild.id, activeID, activeID)), nil
	}
	if srcChild.snap.Status == StatusRunning || srcChild.snap.Status == StatusQueued || !srcChild.snap.Resumable {
		st := srcChild.snap.Status
		srcChild.mu.Unlock()
		return errorToolResult(fmt.Sprintf("Subagent %s cannot be resumed right now (status=%s).", srcChild.id, st)), nil
	}

	newTotal := c.spawnCounter.Add(1)
	if int(newTotal) > c.opts.MaxSpawnsPerSession {
		c.spawnCounter.Add(-1)
		srcChild.mu.Unlock()
		return errorToolResult(fmt.Sprintf("Subagent spawn budget exceeded (%d > max %d per session).", newTotal, c.opts.MaxSpawnsPerSession)), nil
	}

	seq := c.seq.Add(1)
	newRunID := fmt.Sprintf("sa_%d", seq)
	srcChild.activeRevivalID = newRunID

	prof := srcChild.profile
	allowed := slices.Clone(srcChild.allowedTools)
	excluded := slices.Clone(srcChild.excludedTools)
	forkPinnedSys := srcChild.forkPinnedSys
	forkMirroredTools := slices.Clone(srcChild.forkMirroredTools)
	queued := slices.Clone(srcChild.queuedFollowUps)
	srcChild.queuedFollowUps = nil
	srcChild.mu.Unlock()

	releaseRevivalLease := func() {
		srcChild.mu.Lock()
		if srcChild.activeRevivalID == newRunID {
			srcChild.activeRevivalID = ""
		}
		srcChild.mu.Unlock()
	}

	if len(queued) > 0 {
		message = strings.Join(queued, "\n\n") + "\n\n" + message
	}
	now := ai.NowMillis()

	// Copy the prior session JSONL into the revived run directory so the original run's session stays immutable!
	revivedDir := filepath.Join(c.artifactRoot(parent.cwd), "runs", newRunID)
	_ = os.MkdirAll(revivedDir, 0o755)
	revivedSessionFile := filepath.Join(revivedDir, "child_1.jsonl")
	if rawBytes, rErr := os.ReadFile(srcSnap.SessionFile); rErr == nil {
		_ = os.WriteFile(revivedSessionFile, rawBytes, 0o644)
	} else {
		c.spawnCounter.Add(-1)
		releaseRevivalLease()
		return errorToolResult(fmt.Sprintf("Failed to read stored session %s: %v", srcSnap.SessionFile, rErr)), nil
	}

	revivedChild := &childState{
		id:                newRunID,
		parentRunID:       newRunID,
		profile:           prof,
		task:              message,
		allowedTools:      allowed,
		excludedTools:     excluded,
		forkPinnedSys:     forkPinnedSys,
		forkMirroredTools: forkMirroredTools,
		activeSteps:       make(map[string]activeStepMeta),
		snap: ChildRunSnapshot{
			ID:              newRunID,
			ParentRunID:     newRunID,
			Index:           0,
			Label:           "resume:" + srcSnap.Agent,
			Agent:           srcSnap.Agent,
			AgentSource:     srcSnap.AgentSource,
			ContextMode:     srcSnap.ContextMode,
			ForkCacheShared: srcSnap.ForkCacheShared,
			Status:          StatusQueued,
			Provider:        srcSnap.Provider,
			Model:           nonEmpty(fullModelSpec(srcSnap.Provider, srcSnap.Model), prof.Model),
			Thinking:        srcSnap.Thinking,
			Cwd:             srcSnap.Cwd,
			Worktree:        srcSnap.Worktree,
			SessionFile:     revivedSessionFile,
			ResumedFrom:     srcChild.id,
			Depth:           c.depth + 1,
			CreatedAtMs:     now,
		},
	}

	revivedRec := &runRecord{
		id:       newRunID,
		mode:     "resume",
		isAsync:  isAsync,
		doneCh:   make(chan struct{}),
		onFinish: releaseRevivalLease,
		children: []*childState{revivedChild},
		snap: RunSnapshot{
			ID:          newRunID,
			Mode:        "resume",
			Async:       isAsync,
			Label:       "resume:" + srcChild.id,
			Status:      StatusQueued,
			Depth:       c.depth + 1,
			CreatedAtMs: now,
		},
	}

	c.mu.Lock()
	c.runs[newRunID] = revivedRec
	c.order = append(c.order, newRunID)
	c.mu.Unlock()

	if timeout <= 0 {
		timeout = c.opts.DefaultTimeout
	}
	if isAsync {
		runCtx, cancel := context.WithTimeout(context.Background(), timeout)
		revivedRec.mu.Lock()
		revivedRec.cancel = cancel
		revivedRec.mu.Unlock()
		c.wg.Add(1)
		go func() {
			defer c.wg.Done()
			defer cancel()
			c.executeRun(runCtx, revivedRec, parent, nil)
		}()
		snap := revivedRec.snapshot()
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(formatAsyncLaunchReceipt(snap))},
			Details: snap,
		}, nil
	}

	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	revivedRec.mu.Lock()
	revivedRec.cancel = cancel
	revivedRec.mu.Unlock()

	c.executeRun(runCtx, revivedRec, parent, onUpdate)
	snap := revivedRec.snapshot()
	txt := snap.Output
	if txt == "" && snap.Error != "" {
		txt = "Subagent failed: " + snap.Error
	}
	return agent.ToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(txt)},
		Details: snap,
		IsError: snap.Status != StatusCompleted,
	}, nil
}

func (c *Controller) stopRun(targetID string) (string, int) {
	c.mu.RLock()
	var targets []*runRecord
	if targetID == "all" {
		for _, id := range c.order {
			if r := c.runs[id]; r != nil {
				targets = append(targets, r)
			}
		}
	} else {
		c.mu.RUnlock()
		rec, ch := c.resolveRunAndChild(targetID, -1)
		if rec == nil {
			return fmt.Sprintf("Run %q not found.", targetID), 0
		}
		rec.mu.Lock()
		numChildren := len(rec.children)
		rec.mu.Unlock()
		if ch != nil && numChildren > 1 && targetID != rec.id {
			ch.mu.Lock()
			cancelFn := ch.cancel
			st := ch.snap.Status
			ch.snap.Resumable = false
			ch.mu.Unlock()
			if (st == StatusRunning || st == StatusQueued) && cancelFn != nil {
				cancelFn()
				return fmt.Sprintf("Stopped child %s.", ch.id), 1
			}
			return fmt.Sprintf("Child %s is already %s.", ch.id, st), 0
		}
		c.mu.RLock()
		targets = []*runRecord{rec}
	}
	c.mu.RUnlock()

	stopped := 0
	for _, r := range targets {
		r.mu.Lock()
		st := r.snap.Status
		cancelFn := r.cancel
		if targetID == "all" && c.shutting.Load() {
			r.suppressNot = true
		}
		for _, ch := range r.children {
			ch.mu.Lock()
			if ch.snap.Status == StatusRunning || ch.snap.Status == StatusQueued {
				ch.snap.Resumable = false
			}
			ch.mu.Unlock()
		}
		r.mu.Unlock()
		if (st == StatusRunning || st == StatusQueued) && cancelFn != nil {
			cancelFn()
			stopped++
		}
	}
	if targetID == "all" {
		return fmt.Sprintf("Stopped %d active subagent run(s).", stopped), stopped
	}
	return fmt.Sprintf("Stopped subagent run %s.", targetID), stopped
}

func (c *Controller) resolveRunAndChild(id string, childIdx int) (*runRecord, *childState) {
	q := strings.TrimSpace(id)
	if q == "" {
		return nil, nil
	}
	c.mu.RLock()
	defer c.mu.RUnlock()

	// 1. Exact top-level run ID
	if rec := c.runs[q]; rec != nil {
		return rec, pickChild(rec, childIdx)
	}
	// 2. Exact child ID (e.g. "sa_2.1")
	for _, rid := range c.order {
		rec := c.runs[rid]
		if rec == nil {
			continue
		}
		rec.mu.Lock()
		children := slices.Clone(rec.children)
		rec.mu.Unlock()
		for _, ch := range children {
			if ch.id == q {
				return rec, ch
			}
		}
	}
	// 3. Unambiguous prefix match
	var matchedRec *runRecord
	var matchedChild *childState
	matches := 0
	for _, rid := range c.order {
		rec := c.runs[rid]
		if rec == nil {
			continue
		}
		if strings.HasPrefix(rid, q) {
			matchedRec = rec
			matchedChild = pickChild(rec, childIdx)
			matches++
		}
	}
	if matches == 1 {
		return matchedRec, matchedChild
	}
	return nil, nil
}

func pickChild(rec *runRecord, idx int) *childState {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	if len(rec.children) == 0 {
		return nil
	}
	if idx >= 0 && idx < len(rec.children) {
		return rec.children[idx]
	}
	return rec.children[0]
}

// --- Formatting & Presentation Helpers ---

func formatChildFinalOutput(raw, outputFile, outputMode string) string {
	if outputMode == "file-only" && outputFile != "" {
		if info, err := os.Stat(outputFile); err == nil {
			lines := strings.Count(raw, "\n") + 1
			return fmt.Sprintf("Output saved to: %s (%d bytes, %d lines). Read this file if needed.", outputFile, info.Size(), lines)
		}
	}
	trunc := tools.TruncateTail(raw, MaxOutputBytesPerTask, MaxOutputLinesPerTask)
	if !trunc.Truncated {
		return raw
	}
	if outputFile != "" {
		return fmt.Sprintf("[Truncated to last %d lines / %d KB; full output saved at %s]\n\n%s",
			trunc.OutputLines, MaxOutputBytesPerTask/1024, outputFile, trunc.Content)
	}
	return fmt.Sprintf("[Truncated to last %d of %d lines]\n\n%s", trunc.OutputLines, trunc.TotalLines, trunc.Content)
}

func renderCombinedRunOutput(snap RunSnapshot, finalStatus RunStatus) string {
	if len(snap.Children) == 1 {
		cs := snap.Children[0]
		var sb strings.Builder
		icon := statusIcon(cs.Status)
		fmt.Fprintf(&sb, "%s Subagent `%s` (%s", icon, cs.Agent, cs.ID)
		if cs.ForkCacheShared {
			sb.WriteString(", fork+cache")
		} else if cs.ContextMode == ContextFork {
			sb.WriteString(", fork")
		}
		fmt.Fprintf(&sb, ", %d turns, %d tools", cs.TurnCount, cs.ToolCallCount)
		if cs.Cache.PromptTokens > 0 {
			fmt.Fprintf(&sb, ", CH%.1f%%", cs.Cache.LatestHitRate)
		}
		sb.WriteString(")")
		if cs.Worktree != nil && cs.Worktree.Path != "" {
			fmt.Fprintf(&sb, "\nWorktree: %s (%d changed files)", cs.Worktree.Path, len(cs.Worktree.ChangedFiles))
		}
		if cs.OutputFile != "" {
			fmt.Fprintf(&sb, "\nArtifact: %s", cs.OutputFile)
		}
		sb.WriteString("\n\n")
		if cs.Output != "" {
			sb.WriteString(cs.Output)
		}
		if cs.Error != "" {
			if cs.Output != "" {
				sb.WriteString("\n\n")
			}
			sb.WriteString("Error: " + cs.Error)
		}
		return strings.TrimSpace(sb.String())
	}

	var sb strings.Builder
	doneCount := 0
	for _, cs := range snap.Children {
		if cs.Status == StatusCompleted {
			doneCount++
		}
	}
	fmt.Fprintf(&sb, "%s Subagent %s (%s: %d/%d completed)\n",
		statusIcon(finalStatus), snap.Mode, snap.ID, doneCount, len(snap.Children))

	if snap.Mode == "chain" {
		// For sequential chains, show compact step headers + the final completed step's full output
		lastCompletedIdx := -1
		for i, cs := range snap.Children {
			fmt.Fprintf(&sb, "- Step %d `%s` (%s): %s (%d turns, %d tools)\n",
				i+1, cs.Agent, cs.ID, cs.Status, cs.TurnCount, cs.ToolCallCount)
			if cs.Status == StatusCompleted {
				lastCompletedIdx = i
			} else if cs.Error != "" {
				fmt.Fprintf(&sb, "  Error: %s\n", cs.Error)
			}
		}
		if lastCompletedIdx >= 0 {
			sb.WriteString("\n")
			sb.WriteString(snap.Children[lastCompletedIdx].Output)
		}
		return strings.TrimSpace(sb.String())
	}

	// Parallel fan-out: include each task's section with its own 50KB budget
	for i, cs := range snap.Children {
		title := cs.Agent
		if cs.Label != "" {
			title = fmt.Sprintf("%s — %s", cs.Agent, cs.Label)
		}
		fmt.Fprintf(&sb, "\n### [%d/%d] %s %s (%s)\n", i+1, len(snap.Children), statusIcon(cs.Status), title, cs.ID)
		if cs.Worktree != nil && cs.Worktree.Path != "" {
			fmt.Fprintf(&sb, "Worktree: %s (%d changed files)\n", cs.Worktree.Path, len(cs.Worktree.ChangedFiles))
		}
		if cs.Output != "" {
			sb.WriteString(cs.Output)
			sb.WriteString("\n")
		}
		if cs.Error != "" {
			fmt.Fprintf(&sb, "Error: %s\n", cs.Error)
		}
	}
	return strings.TrimSpace(sb.String())
}

func formatLiveProgressSummary(snap RunSnapshot) string {
	var parts []string
	for i, cs := range snap.Children {
		act := nonEmpty(cs.ActiveAction, nonEmpty(cs.LastNote, string(cs.Status)))
		label := cs.Agent
		if cs.Label != "" {
			label += ":" + cs.Label
		}
		parts = append(parts, fmt.Sprintf("[%d/%d %s %s (%dt) %s]",
			i+1, len(snap.Children), statusIcon(cs.Status), label, cs.TurnCount, act))
	}
	return strings.Join(parts, " ")
}

func formatAsyncLaunchReceipt(snap RunSnapshot) string {
	var agents []string
	for _, cs := range snap.Children {
		agents = append(agents, fmt.Sprintf("%s(%s)", cs.Agent, cs.ID))
	}
	return fmt.Sprintf("Started async subagent run %s (%s: %s). Control returns immediately; completion will arrive as a follow-up notification, or check via subagent({ action: 'status', id: %q }) / subagent({ action: 'wait', id: %q }).",
		snap.ID, snap.Mode, strings.Join(agents, ", "), snap.ID, snap.ID)
}

func formatAsyncCompletionWakeup(snap RunSnapshot) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "[Async Subagent %s %s] (%s, elapsed: %dms)\n\n%s",
		snap.ID, strings.ToUpper(string(snap.Status)), snap.Mode, snap.ElapsedMs, snap.Output)
	return sb.String()
}

func formatFleetTable(runs []RunSnapshot) string {
	if len(runs) == 0 {
		return "No subagent runs in this session."
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "Subagent fleet (%d run(s)):\n", len(runs))
	for _, r := range runs {
		cacheStr := ""
		if r.Cache.PromptTokens > 0 {
			cacheStr = fmt.Sprintf(", prompt=%d, cacheRead=%d (cum=%.1f%%, latest=%.1f%%)",
				r.Cache.PromptTokens, r.Cache.CacheReadTokens, r.Cache.CumulativeHitRate, r.Cache.LatestHitRate)
		}
		fmt.Fprintf(&sb, "- %s %s [%s, async=%v, status=%s, elapsed=%dms%s]\n",
			statusIcon(r.Status), r.ID, r.Mode, r.Async, r.Status, r.ElapsedMs, cacheStr)
		for _, cs := range r.Children {
			resTag := ""
			if cs.Resumable {
				resTag = ", resumable"
			}
			act := ""
			if cs.ActiveAction != "" {
				act = " -> " + cs.ActiveAction
			}
			fmt.Fprintf(&sb, "    • %s (%s, %s, turns=%d, tools=%d%s)%s\n",
				cs.ID, cs.Agent, cs.Status, cs.TurnCount, cs.ToolCallCount, resTag, act)
		}
	}
	return strings.TrimSpace(sb.String())
}

func formatDetailedRunStatus(snap RunSnapshot) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Run %s (%s, async=%v, status=%s, elapsed=%dms)\n",
		snap.ID, snap.Mode, snap.Async, snap.Status, snap.ElapsedMs)
	if snap.Cache.PromptTokens > 0 {
		fmt.Fprintf(&sb, "KV-Cache & Tokens: prompt=%d (uncached=%d, cacheRead=%d), output=%d, cumulativeHit=%.1f%%, latestHit=%.1f%%\n",
			snap.Cache.PromptTokens, snap.Cache.InputTokens, snap.Cache.CacheReadTokens,
			snap.Cache.OutputTokens, snap.Cache.CumulativeHitRate, snap.Cache.LatestHitRate)
	}
	for _, cs := range snap.Children {
		fmt.Fprintf(&sb, "\nChild %s — agent=%s (%s), context=%s (forkCacheShared=%v), status=%s, resumable=%v\n",
			cs.ID, cs.Agent, cs.AgentSource, cs.ContextMode, cs.ForkCacheShared, cs.Status, cs.Resumable)
		if cs.Model != "" {
			fmt.Fprintf(&sb, "  Model: %s/%s (thinking=%s)\n", cs.Provider, cs.Model, cs.Thinking)
		}
		if cs.Worktree != nil && cs.Worktree.Path != "" {
			fmt.Fprintf(&sb, "  Worktree: %s (dirty=%v, cleaned=%v, changedFiles=%v)\n",
				cs.Worktree.Path, cs.Worktree.Dirty, cs.Worktree.Cleaned, cs.Worktree.ChangedFiles)
		}
		if cs.SessionFile != "" {
			fmt.Fprintf(&sb, "  Session: %s\n", cs.SessionFile)
		}
		if len(cs.RecentSteps) > 0 {
			sb.WriteString("  Recent steps:\n")
			for _, st := range cs.RecentSteps {
				mark := "✓"
				if st.IsError {
					mark = "✗"
				}
				fmt.Fprintf(&sb, "    %s %s (%dms)\n", mark, st.Action, st.DurationMs)
			}
		}
		if cs.Error != "" {
			fmt.Fprintf(&sb, "  Error: %s\n", cs.Error)
		}
	}
	return strings.TrimSpace(sb.String())
}

func readChildTranscriptTail(cs ChildRunSnapshot, maxLines int) string {
	if cs.SessionFile == "" {
		return fmt.Sprintf("No persisted transcript for %s.", cs.ID)
	}
	opened, err := session.Open(cs.SessionFile, filepath.Dir(cs.SessionFile), cs.Cwd)
	if err != nil {
		return fmt.Sprintf("Failed to open transcript %s: %v", cs.SessionFile, err)
	}
	var lines []string
	for _, e := range opened.Entries() {
		if e.Type != session.EntryTypeMessage || e.Message == nil {
			continue
		}
		m := e.Message
		if m.Role == ai.RoleSystem {
			continue
		}
		txt := cleanOneLine(m.TextContent(), 240)
		for _, tc := range m.ToolCalls() {
			txt += fmt.Sprintf(" [tool:%s]", tc.Name)
		}
		lines = append(lines, fmt.Sprintf("[%s] %s", m.Role, strings.TrimSpace(txt)))
	}
	if len(lines) > maxLines {
		lines = lines[len(lines)-maxLines:]
	}
	return fmt.Sprintf("Transcript tail for %s (%d entries shown):\n%s", cs.ID, len(lines), strings.Join(lines, "\n"))
}

func (c *Controller) formatFleetAndAgentsSummary(cwd string) string {
	profiles := c.Agents(cwd, "")
	var names []string
	for _, p := range profiles {
		names = append(names, p.Name)
	}
	return fmt.Sprintf("Agents (%d): %s\n\n%s", len(names), strings.Join(names, ", "), formatFleetTable(c.ListRuns()))
}

func statusIcon(st RunStatus) string {
	switch st {
	case StatusCompleted:
		return "✓"
	case StatusFailed, StatusStopped:
		return "✗"
	default:
		return "⏳"
	}
}

func errorToolResult(msg string) agent.ToolResult {
	return agent.ToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(msg)},
		IsError: true,
	}
}

func summarizeToolCall(toolName string, rawArgs any) string {
	m, _ := rawArgs.(map[string]any)
	switch toolName {
	case "read", "write", "edit":
		if p, _ := m["path"].(string); p != "" {
			return toolName + " " + p
		}
	case "bash":
		if cmd, _ := m["command"].(string); cmd != "" {
			return "$ " + cleanOneLine(cmd, 80)
		}
	case "grep", "find":
		if pat, _ := m["pattern"].(string); pat != "" {
			return toolName + " " + cleanOneLine(pat, 60)
		}
	}
	return toolName
}

func extractContentText(blocks []ai.ContentBlock) string {
	var sb strings.Builder
	for _, b := range blocks {
		if b.Type == ai.ContentText {
			if sb.Len() > 0 {
				sb.WriteByte('\n')
			}
			sb.WriteString(b.Text)
		}
	}
	return sb.String()
}

func extractContentTail(blocks []ai.ContentBlock, maxLines, maxRunes int) string {
	txt := strings.TrimSpace(strings.ToValidUTF8(extractContentText(blocks), ""))
	if txt == "" {
		return ""
	}
	lines := strings.Split(txt, "\n")
	if len(lines) > maxLines {
		lines = lines[len(lines)-maxLines:]
	}
	joined := strings.Join(lines, "\n")
	return truncateRunesTail(joined, maxRunes)
}

func cleanOneLine(s string, maxRunes int) string {
	flat := strings.Join(strings.Fields(strings.TrimSpace(strings.ToValidUTF8(s, ""))), " ")
	return truncateRunesHead(flat, maxRunes)
}

func clipLabel(explicit, task string) string {
	if l := strings.TrimSpace(strings.ToValidUTF8(explicit, "")); l != "" {
		return truncateRunesHead(l, 80)
	}
	words := strings.Fields(strings.ToValidUTF8(task, ""))
	if len(words) > 4 {
		words = words[:4]
	}
	return cleanOneLine(strings.Join(words, " "), 48)
}

func truncateRunesHead(s string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	runes := []rune(s)
	if len(runes) <= maxRunes {
		return s
	}
	if maxRunes == 1 {
		return "…"
	}
	return string(runes[:maxRunes-1]) + "…"
}

func truncateRunesTail(s string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	runes := []rune(s)
	if len(runes) <= maxRunes {
		return s
	}
	if maxRunes == 1 {
		return "…"
	}
	return "…" + string(runes[len(runes)-maxRunes+1:])
}

func fullModelSpec(provider, model string) string {
	if model == "" {
		return ""
	}
	if provider == "" {
		return model
	}
	return provider + "/" + model
}

func nonEmpty(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}

func strParam(m map[string]any, key string) string {
	v, ok := m[key]
	if !ok || v == nil {
		return ""
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprint(v)
}

func boolParam(m map[string]any, key string, def bool) bool {
	v, ok := m[key]
	if !ok || v == nil {
		return def
	}
	switch val := v.(type) {
	case bool:
		return val
	case string:
		switch strings.ToLower(strings.TrimSpace(val)) {
		case "true", "1", "yes":
			return true
		case "false", "0", "no":
			return false
		}
	}
	return def
}

func intParam(m map[string]any, key string, def int) int {
	v, ok := m[key]
	if !ok || v == nil {
		return def
	}
	switch val := v.(type) {
	case int:
		return val
	case float64:
		return int(val)
	case json.Number:
		if i, err := val.Int64(); err == nil {
			return int(i)
		}
	}
	return def
}

func parseTaskArrayParam(m map[string]any, key string) ([]map[string]any, bool, error) {
	v, ok := m[key]
	if !ok || v == nil {
		return nil, false, nil
	}
	switch arr := v.(type) {
	case []map[string]any:
		if len(arr) == 0 {
			return nil, true, fmt.Errorf("Invalid %q: must be a non-empty array of { agent, task } objects.", key)
		}
		return arr, true, nil
	case []any:
		if len(arr) == 0 {
			return nil, true, fmt.Errorf("Invalid %q: must be a non-empty array of { agent, task } objects.", key)
		}
		out := make([]map[string]any, 0, len(arr))
		for idx, item := range arr {
			mp, ok := item.(map[string]any)
			if !ok || mp == nil {
				return nil, true, fmt.Errorf("Invalid %q: %s[%d] must be an object with { agent, task }.", key, key, idx)
			}
			out = append(out, mp)
		}
		return out, true, nil
	default:
		return nil, true, fmt.Errorf("Invalid %q: expected an array of { agent, task } objects.", key)
	}
}

func stringListParam(m map[string]any, key string) []string {
	v, ok := m[key]
	if !ok || v == nil {
		return nil
	}
	switch arr := v.(type) {
	case []string:
		return slices.Clone(arr)
	case []any:
		out := make([]string, 0, len(arr))
		for _, item := range arr {
			if s, ok := item.(string); ok {
				out = append(out, s)
			} else if item != nil {
				out = append(out, fmt.Sprint(item))
			}
		}
		return out
	}
	return nil
}

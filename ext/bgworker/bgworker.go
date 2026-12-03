// Package bgworker implements a non-blocking Background Worker / Subagent pool
// purely on top of pi-go's 1:1 upstream Extension API (`pkg/extensions`).
//
// Designed for Personal Agents and responsive coding assistants:
//   - Main session acts as a fast, non-blocking receptionist that stays responsive to user chat.
//   - Long-running tasks are delegated via `bg_task_dispatch` (`fresh` or `fork` context mode)
//     to isolated background `runtime.SessionRuntime` goroutines with explicit file contracts.
//   - Live inspection (`bg_task_status`), mid-flight steering (`bg_task_steer`), and cancellation
//     (`bg_task_cancel` / `/tasks`) are exposed as standard extension tools & slash commands.
//   - Upon completion, workers wake up an idle main session (`TriggerTurn: true`) or queue
//     non-disruptively behind active user chat (`DeliverAs: DeliverFollowUp`) via `pi.SendMessage`.
package bgworker

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/mcp"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
)

const (
	ExtensionName        = "bgworker"
	LedgerEntryType      = "bgworker.task"
	NotificationType     = "bgworker.notification"
	EventTaskStarted     = "bgworker:started"
	EventTaskCompleted   = "bgworker:completed"
	DefaultMaxConcurrent = 4
	DefaultTaskTimeout   = 15 * time.Minute
)

// TaskStatus describes the lifecycle state of a background task.
type TaskStatus string

const (
	StatusQueued    TaskStatus = "queued"
	StatusRunning   TaskStatus = "running"
	StatusCompleted TaskStatus = "completed"
	StatusFailed    TaskStatus = "failed"
	StatusCancelled TaskStatus = "cancelled"
)

// ContextMode controls whether a worker starts with a clean slate or a snapshot of main history.
type ContextMode string

const (
	ModeFresh ContextMode = "fresh"
	ModeFork  ContextMode = "fork"
)

// TaskSnapshot is a serializable point-in-time view of a background task.
type TaskSnapshot struct {
	ID            string     `json:"id"`
	Title         string     `json:"title"`
	Mode          ContextMode `json:"mode"`
	Status        TaskStatus `json:"status"`
	Model         string     `json:"model,omitempty"`
	OutputFile    string     `json:"outputFile"`
	SessionFile   string     `json:"sessionFile,omitempty"`
	ActiveTool    string     `json:"activeTool,omitempty"`
	ToolCallCount int        `json:"toolCallCount"`
	TurnCount     int        `json:"turnCount"`
	TotalTokens   int        `json:"totalTokens"`
	CreatedAtMs   int64      `json:"createdAtMs"`
	StartedAtMs   int64      `json:"startedAtMs,omitempty"`
	EndedAtMs     int64      `json:"endedAtMs,omitempty"`
	ElapsedMs     int64      `json:"elapsedMs"`
	Summary       string     `json:"summary,omitempty"`
	Error         string     `json:"error,omitempty"`
}

// Options configures the Background Worker extension.
type Options struct {
	// MaxConcurrency bounds the number of simultaneously executing worker runtimes (default: 4).
	MaxConcurrency int
	// DefaultTimeout bounds each background worker execution (default: 15m).
	DefaultTimeout time.Duration
	// ArtifactDir overrides the root directory for task workspaces & child session files
	// (defaults to <cwd>/.pi/bgworker).
	ArtifactDir string
	// WorkerProvider / WorkerModel / WorkerThinking optionally override the model used by workers
	// when the caller does not pass an explicit `model` argument to `bg_task_dispatch`.
	// If empty, workers inherit the main session's active model and thinking level.
	WorkerProvider string
	WorkerModel    string
	WorkerThinking ai.ThinkingLevel
	// APIKey / Env passed to worker runtimes.
	APIKey string
	Env    map[string]string
	// EnableBuiltinTools controls whether background workers have built-in coding/file tools
	// (`read`, `write`, `edit`, `bash`). Defaults to true when nil.
	EnableBuiltinTools *bool
	// NoMCP disables MCP server connections inside background workers (default: true for fast startup
	// unless ExtraMCPEntries is provided or NoMCP is explicitly set to false).
	NoMCP           *bool
	ExtraMCPEntries []mcp.ServerEntry
	CustomTools     []agent.Tool
	// StreamFn optionally overrides the LLM stream function for deterministic testing.
	StreamFn ai.StreamFn
	// AutoWakeup controls whether completed tasks automatically trigger/followUp the main session
	// via pi.SendMessage(..., { TriggerTurn: true, DeliverAs: FollowUp }). Defaults to true when nil.
	AutoWakeup *bool
}

type taskRecord struct {
	mu          sync.Mutex
	snap        TaskSnapshot
	prompt      string
	workerRT    *runtime.SessionRuntime
	cancel      context.CancelFunc
	doneCh      chan struct{}
	suppressNot bool
}

func (r *taskRecord) snapshot() TaskSnapshot {
	r.mu.Lock()
	defer r.mu.Unlock()
	cp := r.snap
	now := ai.NowMillis()
	switch {
	case cp.StartedAtMs > 0 && cp.EndedAtMs > 0:
		cp.ElapsedMs = cp.EndedAtMs - cp.StartedAtMs
	case cp.StartedAtMs > 0:
		cp.ElapsedMs = now - cp.StartedAtMs
	}
	return cp
}

// Controller exposes programmatic host access to the background task pool in addition to LLM tools.
type Controller struct {
	opts      Options
	pi        extensions.API
	sem       chan struct{}
	seq       atomic.Uint64
	shutting  atomic.Bool
	wg        sync.WaitGroup

	mu    sync.RWMutex
	tasks map[string]*taskRecord
	order []string
}

// New creates a standard `extensions.InlineExtension` registering the Background Worker suite.
func New(opts Options) extensions.InlineExtension {
	ext, _ := NewWithController(opts)
	return ext
}

// NewWithController creates both the `extensions.InlineExtension` and its `*Controller` handle
// so host applications (such as desktop UIs) can also inspect or cancel tasks directly in Go.
func NewWithController(opts Options) (extensions.InlineExtension, *Controller) {
	maxConc := opts.MaxConcurrency
	if maxConc <= 0 {
		maxConc = DefaultMaxConcurrent
	}
	if opts.DefaultTimeout <= 0 {
		opts.DefaultTimeout = DefaultTaskTimeout
	}
	ctrl := &Controller{
		opts:  opts,
		sem:   make(chan struct{}, maxConc),
		tasks: make(map[string]*taskRecord),
	}

	ext := extensions.NewExtension(ExtensionName, func(pi extensions.API) error {
		ctrl.pi = pi
		ctrl.registerTools(pi)
		ctrl.registerCommands(pi)
		ctrl.registerHooks(pi)
		return nil
	})
	return ext, ctrl
}

// Snapshots returns point-in-time snapshots of all tasks in creation order.
func (c *Controller) Snapshots() []TaskSnapshot {
	c.mu.RLock()
	recs := make([]*taskRecord, 0, len(c.order))
	for _, id := range c.order {
		if r, ok := c.tasks[id]; ok {
			recs = append(recs, r)
		}
	}
	c.mu.RUnlock()

	out := make([]TaskSnapshot, len(recs))
	for i, r := range recs {
		out[i] = r.snapshot()
	}
	return out
}

// Snapshot returns a single task's snapshot by ID.
func (c *Controller) Snapshot(taskID string) (TaskSnapshot, bool) {
	c.mu.RLock()
	r, ok := c.tasks[taskID]
	c.mu.RUnlock()
	if !ok {
		return TaskSnapshot{}, false
	}
	return r.snapshot(), true
}

// WaitAll blocks until all currently dispatched background tasks finish or ctx expires.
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

func (c *Controller) registerTools(pi extensions.API) {
	// 1. bg_task_dispatch
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          "bg_task_dispatch",
			Label:         "bg_task_dispatch",
			Description:   "Dispatch a long-running research, coding, or analysis task to an isolated background worker session so the main conversation stays immediately responsive. Returns a task_id and output_file path right away; you will receive an automatic notification message when the worker finishes.",
			PromptSnippet: "Delegate long-running work to a non-blocking background worker",
			PromptGuidelines: []string{
				"When a user asks for a heavy multi-step task while chatting (or wants work done in the background), dispatch it with bg_task_dispatch and reply concisely without blocking.",
				"Specify a clear output_file contract or use the returned outputFile to inspect detailed deliverables once notified.",
			},
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"title": map[string]any{
						"type":        "string",
						"description": "Short human-readable title for the background task (3-8 words)",
					},
					"prompt": map[string]any{
						"type":        "string",
						"description": "Self-contained instructions, context, and acceptance criteria for the background worker",
					},
					"mode": map[string]any{
						"type":        "string",
						"enum":        []any{"fresh", "fork"},
						"description": "Context mode: 'fresh' (default, clean isolated context) or 'fork' (clones main session history snapshot)",
					},
					"output_file": map[string]any{
						"type":        "string",
						"description": "Optional file path where the worker must write its detailed deliverable (relative to cwd or absolute)",
					},
					"model": map[string]any{
						"type":        "string",
						"description": "Optional model override for this worker (e.g. 'deepseek/deepseek-reasoner')",
					},
					"thinking": map[string]any{
						"type":        "string",
						"description": "Optional thinking level override ('off', 'low', 'medium', 'high')",
					},
					"tools": map[string]any{
						"type":        "array",
						"items":       map[string]any{"type": "string"},
						"description": "Optional tool allowlist for the worker (e.g. ['read', 'bash'])",
					},
				},
				"required": []any{"title", "prompt"},
			},
		},
		ExecuteWithContext: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, extCtx extensions.ToolContext) (agent.ToolResult, error) {
			title, _ := params["title"].(string)
			prompt, _ := params["prompt"].(string)
			if strings.TrimSpace(title) == "" || strings.TrimSpace(prompt) == "" {
				return agent.ToolResult{}, errors.New("both title and prompt are required")
			}
			modeStr, _ := params["mode"].(string)
			mode := ModeFresh
			if modeStr == string(ModeFork) {
				mode = ModeFork
			}
			outFile, _ := params["output_file"].(string)
			modelSpec, _ := params["model"].(string)
			thinkingSpec, _ := params["thinking"].(string)
			var allowedTools []string
			if rawTools, ok := params["tools"].([]any); ok {
				for _, item := range rawTools {
					if s, ok := item.(string); ok && strings.TrimSpace(s) != "" {
						allowedTools = append(allowedTools, strings.TrimSpace(s))
					}
				}
			}

			snap, err := c.dispatch(extCtx, dispatchRequest{
				title:        strings.TrimSpace(title),
				prompt:       prompt,
				mode:         mode,
				outputFile:   strings.TrimSpace(outFile),
				modelSpec:    strings.TrimSpace(modelSpec),
				thinkingSpec: strings.TrimSpace(thinkingSpec),
				allowedTools: allowedTools,
			})
			if err != nil {
				return agent.ToolResult{}, err
			}

			summary := fmt.Sprintf("Dispatched background task %s (%q) [mode=%s, status=%s].\nDeliverable path: %s\nYou can continue chatting with the user; an automatic notification will arrive when %s finishes.",
				snap.ID, snap.Title, snap.Mode, snap.Status, snap.OutputFile, snap.ID)
			return agent.ToolResult{
				Content:           []ai.ContentBlock{ai.TextBlock(summary)},
				Details:           snap,
				StructuredContent: snap,
			}, nil
		},
	})

	// 2. bg_task_status
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          "bg_task_status",
			Label:         "bg_task_status",
			Description:   "Check the live status, active tool, token usage, elapsed time, and deliverable path of one or all background tasks.",
			PromptSnippet: "Inspect live status of background tasks",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"task_id": map[string]any{
						"type":        "string",
						"description": "Optional task ID (e.g. 'bg-1'). Omit to list all tasks.",
					},
				},
			},
		},
		ExecuteWithContext: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ extensions.ToolContext) (agent.ToolResult, error) {
			taskID, _ := params["task_id"].(string)
			taskID = strings.TrimSpace(taskID)
			if taskID != "" {
				snap, ok := c.Snapshot(taskID)
				if !ok {
					return agent.ToolResult{}, fmt.Errorf("background task %q not found", taskID)
				}
				b, _ := json.MarshalIndent(snap, "", "  ")
				return agent.ToolResult{
					Content:           []ai.ContentBlock{ai.TextBlock(string(b))},
					Details:           snap,
					StructuredContent: snap,
				}, nil
			}
			snaps := c.Snapshots()
			if len(snaps) == 0 {
				return agent.TextToolResult("No background tasks have been dispatched in this session."), nil
			}
			b, _ := json.MarshalIndent(snaps, "", "  ")
			return agent.ToolResult{
				Content:           []ai.ContentBlock{ai.TextBlock(string(b))},
				Details:           map[string]any{"tasks": snaps},
				StructuredContent: snaps,
			}, nil
		},
	})

	// 3. bg_task_steer
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          "bg_task_steer",
			Label:         "bg_task_steer",
			Description:   "Send mid-flight steering or follow-up instructions to a running background task without cancelling its progress.",
			PromptSnippet: "Steer a running background worker mid-flight",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"task_id": map[string]any{
						"type":        "string",
						"description": "ID of the running background task (e.g. 'bg-1')",
					},
					"message": map[string]any{
						"type":        "string",
						"description": "Updated guidance or constraint to inject into the worker",
					},
					"delivery": map[string]any{
						"type":        "string",
						"enum":        []any{"steer", "followUp"},
						"description": "Delivery mode: 'steer' (after current tool call) or 'followUp' (before worker finishes)",
					},
				},
				"required": []any{"task_id", "message"},
			},
		},
		ExecuteWithContext: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ extensions.ToolContext) (agent.ToolResult, error) {
			taskID, _ := params["task_id"].(string)
			msg, _ := params["message"].(string)
			delivery, _ := params["delivery"].(string)
			if err := c.SteerTask(strings.TrimSpace(taskID), msg, delivery); err != nil {
				return agent.ToolResult{}, err
			}
			return agent.TextToolResult(fmt.Sprintf("Delivered %s guidance to background task %s.", nonEmpty(delivery, "steer"), taskID)), nil
		},
	})

	// 4. bg_task_cancel
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          "bg_task_cancel",
			Label:         "bg_task_cancel",
			Description:   "Cancel a specific background task by task_id, or cancel all active background tasks.",
			PromptSnippet: "Cancel running background tasks",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"task_id": map[string]any{
						"type":        "string",
						"description": "Task ID to cancel (e.g. 'bg-1')",
					},
					"all": map[string]any{
						"type":        "boolean",
						"description": "Set true to cancel all queued/running background tasks",
					},
				},
			},
		},
		ExecuteWithContext: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ extensions.ToolContext) (agent.ToolResult, error) {
			cancelAll, _ := params["all"].(bool)
			taskID, _ := params["task_id"].(string)
			cancelled := c.Cancel(strings.TrimSpace(taskID), cancelAll, false)
			if len(cancelled) == 0 {
				return agent.TextToolResult("No active matching background tasks to cancel."), nil
			}
			return agent.TextToolResult(fmt.Sprintf("Cancelled background task(s): %s", strings.Join(cancelled, ", "))), nil
		},
	})
}

func (c *Controller) registerCommands(pi extensions.API) {
	pi.RegisterCommand("tasks", extensions.CommandDefinition{
		Description:  "List or cancel background worker tasks (/tasks or /tasks cancel <id|all>)",
		ArgumentHint: "[cancel <id|all>]",
		Handler: func(ctx extensions.CommandContext, args string) error {
			fields := strings.Fields(strings.TrimSpace(args))
			if len(fields) >= 1 && fields[0] == "cancel" {
				target := "all"
				if len(fields) >= 2 {
					target = fields[1]
				}
				cancelled := c.Cancel(target, target == "all", false)
				ctx.UI().Notify(fmt.Sprintf("Cancelled background tasks: %v", cancelled), "info")
				return nil
			}
			snaps := c.Snapshots()
			if len(snaps) == 0 {
				ctx.UI().Notify("No background tasks in this session.", "info")
				return nil
			}
			var lines []string
			for _, s := range snaps {
				lines = append(lines, fmt.Sprintf("%s [%s] %s (%dms) -> %s", s.ID, s.Status, s.Title, s.ElapsedMs, s.OutputFile))
			}
			ctx.UI().Notify(strings.Join(lines, "\n"), "info")
			return nil
		},
	})
}

func (c *Controller) registerHooks(pi extensions.API) {
	restoreLedger := func(ctx extensions.Context) {
		sm := ctx.SessionManager()
		if sm == nil {
			return
		}
		for _, entry := range sm.GetBranch("") {
			if entry.Type != session.EntryTypeCustom || entry.CustomType != LedgerEntryType || entry.Data == nil {
				continue
			}
			b, err := json.Marshal(entry.Data)
			if err != nil {
				continue
			}
			var snap TaskSnapshot
			if json.Unmarshal(b, &snap) != nil || snap.ID == "" {
				continue
			}
			// Any task persisted as running/queued from a dead process is marked interrupted on reload
			if snap.Status == StatusRunning || snap.Status == StatusQueued {
				snap.Status = StatusCancelled
				if snap.Error == "" {
					snap.Error = "interrupted by previous session exit"
				}
			}
			c.mu.Lock()
			if existing, exists := c.tasks[snap.ID]; exists {
				existing.mu.Lock()
				// Only overwrite if not currently live in memory
				if existing.doneCh == nil {
					existing.snap = snap
				}
				existing.mu.Unlock()
			} else {
				c.tasks[snap.ID] = &taskRecord{snap: snap}
				c.order = append(c.order, snap.ID)
			}
			c.mu.Unlock()
		}
	}

	pi.OnSessionStart(func(ctx extensions.Context, _ extensions.SessionStartEvent) error {
		c.shutting.Store(false)
		restoreLedger(ctx)
		return nil
	})

	pi.OnSessionSwitch(func(ctx extensions.Context, _ extensions.SessionSwitchEvent) error {
		c.Cancel("", true, true)
		c.mu.Lock()
		c.tasks = make(map[string]*taskRecord)
		c.order = nil
		c.mu.Unlock()
		restoreLedger(ctx)
		return nil
	})

	pi.OnBeforeAgentStart(func(_ extensions.Context, ev extensions.BeforeAgentStartEvent) (*extensions.BeforeAgentStartResult, error) {
		if ev.SystemPromptOptions == nil {
			return nil, nil
		}
		snaps := c.Snapshots()
		if len(snaps) == 0 {
			return nil, nil
		}
		var lines []string
		lines = append(lines, "Current background tasks in this session:")
		for _, s := range snaps {
			line := fmt.Sprintf("- %s [%s] %q -> output: %s", s.ID, s.Status, s.Title, s.OutputFile)
			if s.Status == StatusRunning && s.ActiveTool != "" {
				line += fmt.Sprintf(" (running tool: %s)", s.ActiveTool)
			}
			lines = append(lines, line)
		}
		if ev.SystemPromptOptions.CustomSections == nil {
			ev.SystemPromptOptions.CustomSections = make(map[string]string)
		}
		ev.SystemPromptOptions.CustomSections["background_tasks"] = strings.Join(lines, "\n")
		return nil, nil
	})

	pi.OnSessionShutdown(func(_ extensions.Context, _ extensions.SessionShutdownEvent) error {
		c.shutting.Store(true)
		c.Cancel("", true, true)
		waitCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = c.WaitAll(waitCtx)
		return nil
	})
}

type dispatchRequest struct {
	title        string
	prompt       string
	mode         ContextMode
	outputFile   string
	modelSpec    string
	thinkingSpec string
	allowedTools []string
}

func (c *Controller) dispatch(extCtx extensions.Context, req dispatchRequest) (TaskSnapshot, error) {
	if c.shutting.Load() {
		return TaskSnapshot{}, errors.New("session is shutting down; cannot dispatch new background tasks")
	}

	seq := c.seq.Add(1)
	taskID := fmt.Sprintf("bg-%d", seq)
	cwd := extCtx.Cwd()
	if cwd == "" {
		cwd, _ = os.Getwd()
	}

	artifactRoot := c.opts.ArtifactDir
	if artifactRoot == "" {
		artifactRoot = filepath.Join(cwd, ".pi", "bgworker")
	}
	taskDir := filepath.Join(artifactRoot, taskID)
	if err := os.MkdirAll(taskDir, 0o755); err != nil {
		return TaskSnapshot{}, fmt.Errorf("create task artifact dir: %w", err)
	}

	outputFile := req.outputFile
	if outputFile == "" {
		outputFile = filepath.Join(taskDir, "result.md")
	} else if !filepath.IsAbs(outputFile) {
		outputFile = filepath.Join(cwd, outputFile)
	}
	_ = os.MkdirAll(filepath.Dir(outputFile), 0o755)

	// Resolve worker model & thinking (explicit arg -> extension options -> main session active model)
	prov := c.opts.WorkerProvider
	modID := c.opts.WorkerModel
	thinking := c.opts.WorkerThinking

	if req.modelSpec != "" {
		if slash := strings.IndexByte(req.modelSpec, '/'); slash > 0 {
			candProv := req.modelSpec[:slash]
			if mainReg := extCtx.ModelRegistry(); mainReg != nil {
				if _, hasProv := mainReg.Provider(candProv); hasProv {
					prov = candProv
					modID = req.modelSpec[slash+1:]
				} else {
					modID = req.modelSpec
				}
			} else {
				prov = candProv
				modID = req.modelSpec[slash+1:]
			}
		} else {
			modID = req.modelSpec
		}
	}
	if prov == "" && modID == "" {
		if mainModel := extCtx.Model(); mainModel != nil {
			prov = mainModel.Provider
			modID = mainModel.ID
		}
	}
	if req.thinkingSpec != "" && ai.IsValidThinkingLevel(req.thinkingSpec) {
		thinking = ai.ThinkingLevel(req.thinkingSpec)
	} else if thinking == "" && c.pi != nil {
		thinking = c.pi.GetThinkingLevel()
	}

	// Capture fork snapshot from main SessionManager synchronously BEFORE spawning goroutine!
	var forkFile string
	var forkInMemoryMsgs []ai.Message
	if req.mode == ModeFork {
		if sm := extCtx.SessionManager(); sm != nil {
			if sf := sm.SessionFile(); sf != "" {
				forkFile = sf
			} else {
				// Main session is in-memory (--no-session): clone current context messages!
				built := sm.BuildContext()
				for _, m := range built.Messages {
					if m.Role != ai.RoleSystem {
						forkInMemoryMsgs = append(forkInMemoryMsgs, m.Clone())
					}
				}
			}
		}
	}

	var mainRegClone *ai.Registry
	if mr := extCtx.ModelRegistry(); mr != nil {
		mainRegClone = mr.Clone()
	}

	workerCtx, cancelWorker := context.WithTimeout(context.Background(), c.opts.DefaultTimeout)
	now := ai.NowMillis()
	modelLabel := modID
	if prov != "" && modID != "" {
		modelLabel = prov + "/" + modID
	}

	rec := &taskRecord{
		snap: TaskSnapshot{
			ID:          taskID,
			Title:       req.title,
			Mode:        req.mode,
			Status:      StatusQueued,
			Model:       modelLabel,
			OutputFile:  outputFile,
			CreatedAtMs: now,
		},
		prompt: req.prompt,
		cancel: cancelWorker,
		doneCh: make(chan struct{}),
	}

	c.mu.Lock()
	c.tasks[taskID] = rec
	c.order = append(c.order, taskID)
	c.mu.Unlock()

	initSnap := rec.snapshot()
	if c.pi != nil {
		c.pi.AppendEntry(LedgerEntryType, initSnap)
		c.pi.Events().Emit(EventTaskStarted, initSnap)
	}

	c.wg.Add(1)
	go c.runWorker(workerCtx, rec, workerSpawnSpec{
		cwd:              cwd,
		taskDir:          taskDir,
		outputFile:       outputFile,
		provider:         prov,
		model:            modID,
		thinking:         thinking,
		allowedTools:     req.allowedTools,
		forkFile:         forkFile,
		forkInMemoryMsgs: forkInMemoryMsgs,
		registry:         mainRegClone,
	})

	return rec.snapshot(), nil
}

type workerSpawnSpec struct {
	cwd              string
	taskDir          string
	outputFile       string
	provider         string
	model            string
	thinking         ai.ThinkingLevel
	allowedTools     []string
	forkFile         string
	forkInMemoryMsgs []ai.Message
	registry         *ai.Registry
}

func (c *Controller) runWorker(ctx context.Context, rec *taskRecord, spec workerSpawnSpec) {
	defer c.wg.Done()
	defer func() {
		rec.cancel()
		rec.mu.Lock()
		ch := rec.doneCh
		rec.doneCh = nil
		rec.mu.Unlock()
		if ch != nil {
			close(ch)
		}
	}()

	// Acquire worker concurrency slot
	select {
	case c.sem <- struct{}{}:
		defer func() { <-c.sem }()
	case <-ctx.Done():
		c.finalizeTask(rec, StatusCancelled, "", "cancelled while queued")
		return
	}

	if ctx.Err() != nil {
		c.finalizeTask(rec, StatusCancelled, "", "cancelled before start")
		return
	}

	enableBuiltin := true
	if c.opts.EnableBuiltinTools != nil {
		enableBuiltin = *c.opts.EnableBuiltinTools
	}
	noMCP := len(c.opts.ExtraMCPEntries) == 0
	if c.opts.NoMCP != nil {
		noMCP = *c.opts.NoMCP
	}

	workerAddendum := fmt.Sprintf(
		"You are running as an autonomous background worker (%s: %q).\n"+
			"- Complete the assigned task thoroughly without asking interactive clarifying questions.\n"+
			"- Deliverable contract: write your complete output/report to %s if file-writing tools are available, and provide a concise executive summary in your final assistant response.",
		rec.snap.ID, rec.snap.Title, spec.outputFile,
	)

	rtOpts := runtime.Options{
		Cwd:                 spec.cwd,
		SessionDir:          spec.taskDir,
		ForkFrom:            spec.forkFile,
		Provider:            spec.provider,
		Model:               spec.model,
		APIKey:              c.opts.APIKey,
		ThinkingLevel:       spec.thinking,
		AppendSystemPrompts: []string{workerAddendum},
		NoBuiltinTools:      !enableBuiltin,
		AllowedTools:        spec.allowedTools,
		NoMCP:               noMCP,
		ExtraMCPEntries:     slices.Clone(c.opts.ExtraMCPEntries),
		CustomTools:         slices.Clone(c.opts.CustomTools),
		NoExtensions:        true, // Prevent recursive bgworker nesting inside workers by default
		StreamFn:            c.opts.StreamFn,
		Registry:            spec.registry,
		Env:                 c.opts.Env,
	}

	workerRT, err := runtime.New(ctx, rtOpts)
	if err != nil {
		c.finalizeTask(rec, StatusFailed, "", err.Error())
		return
	}
	defer workerRT.Close()

	if len(spec.forkInMemoryMsgs) > 0 {
		workerRT.Agent().ReplaceMessages(spec.forkInMemoryMsgs)
		for _, m := range spec.forkInMemoryMsgs {
			_, _ = workerRT.SessionManager().AppendMessage(m)
		}
	}

	sessFile := workerRT.SessionManager().SessionFile()
	rec.mu.Lock()
	rec.workerRT = workerRT
	rec.snap.Status = StatusRunning
	rec.snap.StartedAtMs = ai.NowMillis()
	rec.snap.SessionFile = sessFile
	rec.mu.Unlock()

	unsub := workerRT.Subscribe(func(ev runtime.SessionEvent) {
		if ev.AgentEvent == nil {
			return
		}
		aev := ev.AgentEvent
		rec.mu.Lock()
		switch aev.Type {
		case agent.EventTurnStart:
			rec.snap.TurnCount++
		case agent.EventToolExecutionStart:
			rec.snap.ActiveTool = aev.ToolName
			rec.snap.ToolCallCount++
		case agent.EventToolExecutionEnd:
			if rec.snap.ActiveTool == aev.ToolName {
				rec.snap.ActiveTool = ""
			}
		case agent.EventMessageEnd:
			if aev.Message != nil && aev.Message.Usage != nil {
				rec.snap.TotalTokens += aev.Message.Usage.TotalTokens
			}
		}
		rec.mu.Unlock()
	})
	defer unsub()

	_, runErr := workerRT.Prompt(ctx, rec.prompt, runtime.PromptOptions{Source: "extension"})
	finalText := ""
	if txtPtr := workerRT.GetLastAssistantText(); txtPtr != nil {
		finalText = strings.TrimSpace(*txtPtr)
	}

	// Ensure explicit file contract exists on disk even when worker had NoBuiltinTools!
	if finalText != "" {
		if _, statErr := os.Stat(spec.outputFile); os.IsNotExist(statErr) {
			_ = os.MkdirAll(filepath.Dir(spec.outputFile), 0o755)
			_ = os.WriteFile(spec.outputFile, []byte(finalText+"\n"), 0o644)
		}
	}

	rec.mu.Lock()
	rec.workerRT = nil
	rec.mu.Unlock()

	if ctx.Err() != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			c.finalizeTask(rec, StatusFailed, finalText, fmt.Sprintf("background task timed out after %s", c.opts.DefaultTimeout))
		} else {
			c.finalizeTask(rec, StatusCancelled, finalText, "cancelled")
		}
		return
	}
	if runErr != nil {
		c.finalizeTask(rec, StatusFailed, finalText, runErr.Error())
		return
	}

	// Check if worker ended with an assistant error stopReason
	msgs := workerRT.Agent().Messages()
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == ai.RoleAssistant {
			if msgs[i].StopReason == ai.StopError {
				c.finalizeTask(rec, StatusFailed, finalText, nonEmpty(msgs[i].ErrorMessage, "worker model returned error"))
				return
			}
			if msgs[i].StopReason == ai.StopAborted {
				c.finalizeTask(rec, StatusCancelled, finalText, "aborted")
				return
			}
			break
		}
	}

	c.finalizeTask(rec, StatusCompleted, clipSummary(finalText, 1200), "")
}

func (c *Controller) finalizeTask(rec *taskRecord, status TaskStatus, summary, errMsg string) {
	rec.mu.Lock()
	rec.snap.Status = status
	rec.snap.ActiveTool = ""
	rec.snap.EndedAtMs = ai.NowMillis()
	if rec.snap.StartedAtMs > 0 {
		rec.snap.ElapsedMs = rec.snap.EndedAtMs - rec.snap.StartedAtMs
	}
	rec.snap.Summary = summary
	rec.snap.Error = errMsg
	suppress := rec.suppressNot
	snap := rec.snap
	rec.mu.Unlock()

	if c.pi == nil || c.shutting.Load() {
		return
	}

	c.pi.AppendEntry(LedgerEntryType, snap)
	c.pi.Events().Emit(EventTaskCompleted, snap)

	autoWake := true
	if c.opts.AutoWakeup != nil {
		autoWake = *c.opts.AutoWakeup
	}
	if !autoWake || suppress {
		return
	}

	var receipt strings.Builder
	fmt.Fprintf(&receipt, "[Background Task %s %s] %q (elapsed: %dms)\n", snap.ID, strings.ToUpper(string(snap.Status)), snap.Title, snap.ElapsedMs)
	fmt.Fprintf(&receipt, "Deliverable file: %s\n", snap.OutputFile)
	if snap.SessionFile != "" {
		fmt.Fprintf(&receipt, "Worker session: %s\n", snap.SessionFile)
	}
	if snap.Error != "" {
		fmt.Fprintf(&receipt, "Error: %s\n", snap.Error)
	}
	if snap.Summary != "" {
		fmt.Fprintf(&receipt, "\nWorker Executive Summary:\n%s", snap.Summary)
	}

	// Reactive Inbox Wakeup:
	// - If main receptionist session is Idle -> TriggerTurn: true starts a new turn immediately!
	// - If main receptionist session is Busy -> DeliverAs: DeliverFollowUp queues non-disruptively!
	c.pi.SendMessage(extensions.CustomMessage{
		CustomType: NotificationType,
		Content:    receipt.String(),
		Display:    true,
		Details:    snap,
	}, &extensions.SendMessageOptions{
		TriggerTurn: extensions.BoolPtr(true),
		DeliverAs:   extensions.DeliverFollowUp,
	})
}

// SteerTask injects mid-flight steering or follow-up guidance into a running worker.
func (c *Controller) SteerTask(taskID, message, delivery string) error {
	c.mu.RLock()
	rec, ok := c.tasks[taskID]
	c.mu.RUnlock()
	if !ok {
		return fmt.Errorf("background task %q not found", taskID)
	}
	rec.mu.Lock()
	wrt := rec.workerRT
	st := rec.snap.Status
	rec.mu.Unlock()

	if wrt == nil || st != StatusRunning {
		return fmt.Errorf("background task %q is not currently running (status=%s)", taskID, st)
	}
	if delivery == "followUp" {
		wrt.FollowUp(message, nil)
	} else {
		wrt.Steer(message, nil)
	}
	return nil
}

// Cancel cancels one or all active background tasks and returns the cancelled task IDs.
func (c *Controller) Cancel(taskID string, all bool, suppressNotification bool) []string {
	c.mu.RLock()
	var targets []*taskRecord
	for _, id := range c.order {
		if all || id == taskID {
			if r, ok := c.tasks[id]; ok {
				targets = append(targets, r)
			}
		}
	}
	c.mu.RUnlock()

	var cancelled []string
	for _, r := range targets {
		r.mu.Lock()
		st := r.snap.Status
		if st != StatusQueued && st != StatusRunning {
			r.mu.Unlock()
			continue
		}
		id := r.snap.ID
		if suppressNotification {
			r.suppressNot = true
		}
		cancelFn := r.cancel
		wrt := r.workerRT
		r.mu.Unlock()

		if cancelFn != nil {
			cancelFn()
		}
		if wrt != nil {
			go wrt.Abort(context.Background())
		}
		cancelled = append(cancelled, id)
	}
	sort.Strings(cancelled)
	return cancelled
}

func clipSummary(s string, maxRunes int) string {
	r := []rune(s)
	if len(r) <= maxRunes {
		return s
	}
	return string(r[:maxRunes]) + "…"
}

func nonEmpty(a, fallback string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return fallback
}

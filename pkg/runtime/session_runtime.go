package runtime

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/ai/acp"
	"pi-go/pkg/ai/builtins"
	"pi-go/pkg/ai/deepseek"
	"pi-go/pkg/codemode"
	"pi-go/pkg/compaction"
	"pi-go/pkg/extensions"
	"pi-go/pkg/mcp"
	"pi-go/pkg/session"
	"pi-go/pkg/skills"
	"pi-go/pkg/tools"
)

// PromptDisposition describes how Prompt() handled the input.
type PromptDisposition string

const (
	DispositionStarted        PromptDisposition = "started"
	DispositionQueuedSteer    PromptDisposition = "queued_steer"
	DispositionQueuedFollowUp PromptDisposition = "queued_follow_up"
	DispositionHandled        PromptDisposition = "handled"
)

// SessionEventType extends agent.EventType with session-level lifecycle events.
type SessionEventType string

const (
	EventAutoRetryStart  SessionEventType = "auto_retry_start"
	EventAutoRetryEnd    SessionEventType = "auto_retry_end"
	EventCompactionStart SessionEventType = "compaction_start"
	EventCompactionEnd   SessionEventType = "compaction_end"
	EventQueueUpdate     SessionEventType = "queue_update"
	EventEntryAppended   SessionEventType = "entry_appended"
	EventAgentSettled    SessionEventType = "agent_settled"
)

// SessionEvent wraps either an underlying agent.Event or a session-level lifecycle event.
type SessionEvent struct {
	Type string
	// Populated when Type is an agent.EventType
	AgentEvent *agent.Event

	// auto_retry_start / auto_retry_end
	Attempt      int
	MaxAttempts  int
	DelayMs      int64
	ErrorMessage string
	Success      bool
	FinalError   string

	// compaction_start / compaction_end
	Reason           string // "manual", "threshold", "overflow"
	CompactionResult *compaction.Result
	Aborted          bool
	WillRetry        bool

	// queue_update
	Steering []string
	FollowUp []string

	// entry_appended
	Entry *session.Entry
}

// ToWireMap converts s into the JSON object emitted in `--mode json` and `--mode rpc`
// (matching Pi 1.7.0 modes/json-event.js).
func (s SessionEvent) ToWireMap() map[string]any {
	if s.AgentEvent != nil {
		ev := s.AgentEvent
		switch ev.Type {
		case agent.EventAgentStart, agent.EventTurnStart:
			return map[string]any{"type": string(ev.Type)}
		case agent.EventAgentEnd:
			out := map[string]any{
				"type":     string(ev.Type),
				"messages": ev.Messages,
			}
			if s.WillRetry {
				out["willRetry"] = true
			}
			return out
		case agent.EventTurnEnd:
			return map[string]any{
				"type":        string(ev.Type),
				"message":     ev.Message,
				"toolResults": ev.ToolResults,
			}
		case agent.EventMessageStart, agent.EventMessageEnd:
			return map[string]any{
				"type":    string(ev.Type),
				"message": ev.Message,
			}
		case agent.EventMessageUpdate:
			ameMap := map[string]any{}
			if ev.AssistantMessageEvent != nil {
				ame := ev.AssistantMessageEvent
				ameMap["type"] = string(ame.Type)
				if ame.Type != ai.AssistantEventStart && ame.Type != ai.AssistantEventDone && ame.Type != ai.AssistantEventError {
					ameMap["contentIndex"] = ame.ContentIndex
				}
				if ame.Delta != "" {
					ameMap["delta"] = ame.Delta
				}
				if ame.Content != "" {
					ameMap["content"] = ame.Content
				}
				if ame.ToolCall != nil {
					ameMap["toolCall"] = ame.ToolCall
				}
				if ame.Reason != "" {
					ameMap["reason"] = string(ame.Reason)
				}
				if ame.Type == ai.AssistantEventToolCallStart && ev.Message != nil && ame.ContentIndex >= 0 && ame.ContentIndex < len(ev.Message.Content) {
					tc := ev.Message.Content[ame.ContentIndex]
					if tc.Type == ai.ContentToolCall {
						ameMap["id"] = tc.ID
						ameMap["toolName"] = tc.Name
					}
				}
			}
			out := map[string]any{
				"type":                  "message_update",
				"assistantMessageEvent": ameMap,
			}
			if ev.Message != nil && ev.Message.Usage != nil {
				out["usage"] = ev.Message.Usage
			}
			return out
		case agent.EventToolExecutionStart:
			out := map[string]any{
				"type":       string(ev.Type),
				"toolCallId": ev.ToolCallID,
				"toolName":   ev.ToolName,
				"args":       ev.Args,
			}
			if ev.ParentToolCallID != "" {
				out["parentToolCallId"] = ev.ParentToolCallID
			}
			return out
		case agent.EventToolExecutionUpdate:
			out := map[string]any{
				"type":          string(ev.Type),
				"toolCallId":    ev.ToolCallID,
				"toolName":      ev.ToolName,
				"args":          ev.Args,
				"partialResult": ev.PartialResult,
			}
			if ev.ParentToolCallID != "" {
				out["parentToolCallId"] = ev.ParentToolCallID
			}
			return out
		case agent.EventToolExecutionEnd:
			out := map[string]any{
				"type":       string(ev.Type),
				"toolCallId": ev.ToolCallID,
				"toolName":   ev.ToolName,
				"result":     ev.Result,
				"isError":    ev.IsError,
			}
			if ev.ParentToolCallID != "" {
				out["parentToolCallId"] = ev.ParentToolCallID
			}
			if ev.DurationMs != nil {
				out["durationMs"] = *ev.DurationMs
			}
			return out
		}
	}

	switch SessionEventType(s.Type) {
	case EventAutoRetryStart:
		return map[string]any{
			"type":         s.Type,
			"attempt":      s.Attempt,
			"maxAttempts":  s.MaxAttempts,
			"delayMs":      s.DelayMs,
			"errorMessage": s.ErrorMessage,
		}
	case EventAutoRetryEnd:
		out := map[string]any{
			"type":    s.Type,
			"success": s.Success,
			"attempt": s.Attempt,
		}
		if s.FinalError != "" {
			out["finalError"] = s.FinalError
		}
		return out
	case EventCompactionStart:
		return map[string]any{
			"type":   s.Type,
			"reason": s.Reason,
		}
	case EventCompactionEnd:
		out := map[string]any{
			"type":      s.Type,
			"reason":    s.Reason,
			"result":    s.CompactionResult,
			"aborted":   s.Aborted,
			"willRetry": s.WillRetry,
		}
		if s.ErrorMessage != "" {
			out["errorMessage"] = s.ErrorMessage
		}
		return out
	case EventQueueUpdate:
		st := s.Steering
		if st == nil {
			st = []string{}
		}
		fu := s.FollowUp
		if fu == nil {
			fu = []string{}
		}
		return map[string]any{
			"type":     s.Type,
			"steering": st,
			"followUp": fu,
		}
	case EventEntryAppended:
		return map[string]any{
			"type":  s.Type,
			"entry": s.Entry,
		}
	case EventAgentSettled:
		return map[string]any{
			"type":    s.Type,
			"aborted": s.Aborted,
		}
	default:
		return map[string]any{"type": s.Type}
	}
}

// RetrySettings configures session-level automatic retry on transient errors.
type RetrySettings struct {
	Enabled    bool  `json:"enabled"`
	MaxRetries int   `json:"maxRetries"`
	BaseDelay  int64 `json:"baseDelayMs"`
	MaxDelay   int64 `json:"maxDelayMs"`
}

// DefaultRetrySettings matches Pi's DEFAULT_RETRY_SETTINGS.
var DefaultRetrySettings = RetrySettings{
	Enabled:    true,
	MaxRetries: 3,
	BaseDelay:  2000,
	MaxDelay:   60000,
}

// BashResult matches Pi's RPC BashResult shape.
type BashResult struct {
	Output         string `json:"output"`
	ExitCode       *int   `json:"exitCode"`
	Cancelled      bool   `json:"cancelled"`
	Truncated      bool   `json:"truncated"`
	FullOutputPath string `json:"fullOutputPath,omitempty"`
}

// SessionStats reports aggregate message/token/cost metrics for the active session.
type SessionStats struct {
	SessionFile       string  `json:"sessionFile,omitempty"`
	SessionID         string  `json:"sessionId"`
	UserMessages      int     `json:"userMessages"`
	AssistantMessages int     `json:"assistantMessages"`
	ToolCalls         int     `json:"toolCalls"`
	ToolResults       int     `json:"toolResults"`
	TotalMessages     int     `json:"totalMessages"`
	Tokens            struct {
		Input      int `json:"input"`
		Output     int `json:"output"`
		CacheRead  int `json:"cacheRead"`
		CacheWrite int `json:"cacheWrite"`
		Total      int `json:"total"`
	} `json:"tokens"`
	Cost float64 `json:"cost"`
}

// StateSnapshot matches Pi's RpcSessionState.
type StateSnapshot struct {
	Model                 *ai.Model           `json:"model,omitempty"`
	ThinkingLevel         ai.ThinkingLevel    `json:"thinkingLevel"`
	IsStreaming           bool                `json:"isStreaming"`
	IsCompacting          bool                `json:"isCompacting"`
	SteeringMode          agent.QueueMode     `json:"steeringMode"`
	FollowUpMode          agent.QueueMode     `json:"followUpMode"`
	SessionFile           string              `json:"sessionFile,omitempty"`
	SessionID             string              `json:"sessionId"`
	SessionName           string              `json:"sessionName,omitempty"`
	AutoCompactionEnabled bool                `json:"autoCompactionEnabled"`
	MessageCount          int                 `json:"messageCount"`
	PendingMessageCount   int                 `json:"pendingMessageCount"`
	Diagnostics           []skills.Diagnostic `json:"diagnostics,omitempty"`
}

// PromptOptions configures a single SessionRuntime.Prompt invocation.
type PromptOptions struct {
	Images                []ai.ContentBlock
	StreamingBehavior     string // "" | "steer" | "followUp"
	ExpandPromptTemplates *bool  // Defaults to true when nil
	Source                string // "interactive" | "rpc" | "extension"
	OnPreflight           func(disposition PromptDisposition)
}

// Options configures a new SessionRuntime.
type Options struct {
	Cwd                       string
	AgentDir                  string
	SessionDir                string
	SessionFile               string
	SessionID                 string
	SessionName               string
	ContinueRecent            bool
	ForkFrom                  string
	NoSession                 bool
	Provider                  string
	Model                     string
	APIKey                    string
	ThinkingLevel             ai.ThinkingLevel
	SystemPrompt              string
	HasSystemPromptFlag       bool
	AppendSystemPrompts       []string
	NoContextFiles            bool
	NoTools                   bool
	NoBuiltinTools            bool
	AllowedTools              []string
	ExcludedTools             []string
	NoMCP                     bool
	CustomTools               []agent.Tool
	ExtraMCPEntries           []mcp.ServerEntry
	AutoEnableCodemode        *bool
	CodemodeMode              string // "on" (default) or "only"
	CodemodeInlineBudget      *int   // defaults to 0 (outline + api() lookup)
	AutoCompaction            *bool
	CompactionSettings        *compaction.Settings
	AutoRetry                 *bool
	RetrySettings             *RetrySettings
	AutoResizeImages          *bool
	Extensions                []extensions.InlineExtension
	NoExtensions              bool
	DisabledBuiltinExtensions []string
	EventBus                  *extensions.EventBus
	NoSkills                  bool
	SkillPaths                []string
	NoPromptTemplates         bool
	PromptPaths               []string
	StreamFn                  ai.StreamFn
	Registry                  *ai.Registry
	SkipRemainingToolsOnSteer bool
	MaxTurns                  int
	Env                       map[string]string
}

// DefaultRegistry returns a fresh Registry with every built-in driver, provider and OAuth token
// refresher registered: DeepSeek, OpenAI, Codex and Antigravity first, then the providers in
// builtins.RegisterExtended.
func DefaultRegistry() *ai.Registry {
	reg := ai.NewRegistry()
	builtins.RegisterCore(reg)
	acp.Register(reg)
	builtins.RegisterExtended(reg)
	return reg
}

// ResolveAgentDir returns optsAgentDir, $PI_CODING_AGENT_DIR, or ~/.pi/agent.
func ResolveAgentDir(optsAgentDir string, env map[string]string) string {
	if optsAgentDir != "" {
		return optsAgentDir
	}
	if env != nil {
		if v := env["PI_CODING_AGENT_DIR"]; v != "" {
			return v
		}
	}
	if v := os.Getenv("PI_CODING_AGENT_DIR"); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".pi", "agent")
}

// SessionRuntime ties together Agent, SessionManager, ResourceLoader, Extensions, MCP,
// Built-in Tools, Codemode, Tool Search, Skills, Prompts, Compaction, and Retry.
type SessionRuntime struct {
	mu sync.Mutex

	opts               Options
	cwd                string
	agentDir           string
	registry           *ai.Registry
	sessionMgr         *session.Manager
	resourceLoader     *ResourceLoader
	extRunner          *extensions.Runner
	mcpMgr             *mcp.Manager
	agent              *agent.Agent
	unsubAgent         func()
	compactionSettings   compaction.Settings
	retrySettings        RetrySettings
	autoResizeImages     bool
	codemodeMode         string
	codemodeInlineBudget int
	diagnostics          []skills.Diagnostic
	mcpDiagnostics       []skills.Diagnostic

	allTools             []agent.Tool
	toolSources          map[string]skills.SourceInfo
	activeToolNames      map[string]bool
	activatedOnReg       map[string]bool
	promptOpts           SystemPromptOptions
	pendingCustomMsgs    []ai.Message
	pendingNextTurnMsgs  []ai.Message
	shutdownHandler      func()
	turnCounter          int
	promptPreflightCount int

	authEnv                   map[string]string
	earlyPersistedToolResults map[string]bool
	thresholdCompactFails     int
	pendingNamespaces         map[string]<-chan error

	isRunning      bool
	isCompacting   bool
	abortRequested atomic.Bool
	cancelOuterRun context.CancelFunc
	cancelRetry    context.CancelFunc
	cancelBash     context.CancelFunc
	settledCh      chan struct{}

	steeringTexts []string
	followUpTexts []string

	nextSubID   int
	subscribers map[int]func(SessionEvent)
}

// New creates and initializes a SessionRuntime.
func New(ctx context.Context, opts Options) (*SessionRuntime, error) {
	cwd := opts.Cwd
	if cwd == "" {
		var err error
		cwd, err = os.Getwd()
		if err != nil {
			cwd = "."
		}
	}
	if abs, err := filepath.Abs(cwd); err == nil {
		cwd = abs
	}
	agentDir := ResolveAgentDir(opts.AgentDir, opts.Env)

	var reg *ai.Registry
	var loadDiags []skills.Diagnostic
	authLoadFailed := false
	if opts.Registry != nil {
		reg = opts.Registry.Clone()
		if agentDir != "" && reg.AuthStorage() == nil {
			authPath := filepath.Join(agentDir, "auth.json")
			if authStore, authErr := ai.LoadAuthStorage(authPath); authErr == nil {
				reg.SetAuthStorage(authStore)
			} else {
				authLoadFailed = true
				loadDiags = append(loadDiags, skills.Diagnostic{
					Type:    "warning",
					Message: authErr.Error(),
					Path:    authPath,
				})
			}
		}
	} else {
		reg = DefaultRegistry()
		if agentDir != "" {
			modelsPath := filepath.Join(agentDir, "models.json")
			if err := reg.LoadModelsJSON(modelsPath); err != nil {
				loadDiags = append(loadDiags, skills.Diagnostic{
					Type:    "warning",
					Message: err.Error(),
					Path:    modelsPath,
				})
			}
			authPath := filepath.Join(agentDir, "auth.json")
			if authStore, authErr := ai.LoadAuthStorage(authPath); authErr == nil {
				reg.SetAuthStorage(authStore)
			} else {
				authLoadFailed = true
				loadDiags = append(loadDiags, skills.Diagnostic{
					Type:    "warning",
					Message: authErr.Error(),
					Path:    authPath,
				})
			}
		}
	}

	authEnv := make(map[string]string)
	envAuthDiags := loadAuthJSONIntoEnv(agentDir, reg, authEnv)
	if !authLoadFailed {
		loadDiags = append(loadDiags, envAuthDiags...)
	}
	toolEnv := make(map[string]string, len(opts.Env)+1)
	for k, v := range opts.Env {
		toolEnv[k] = v
	}
	if toolEnv["PI_ACP_CWD"] == "" && cwd != "" {
		toolEnv["PI_ACP_CWD"] = cwd
	}
	mergedInitEnv := make(map[string]string, len(authEnv)+len(toolEnv))
	for k, v := range authEnv {
		mergedInitEnv[k] = v
	}
	for k, v := range toolEnv {
		mergedInitEnv[k] = v
	}

	userSettings, settingsDiags := LoadUserSettings(agentDir, cwd)
	loadDiags = append(loadDiags, settingsDiags...)
	if opts.SessionDir == "" && userSettings.SessionDir != "" {
		opts.SessionDir = tools.ResolvePath(userSettings.SessionDir, cwd)
	}

	sessMgr, err := initSessionManager(cwd, agentDir, opts)
	if err != nil {
		return nil, err
	}
	if opts.SessionName != "" {
		_, _ = sessMgr.AppendSessionInfo(strings.TrimSpace(opts.SessionName))
	}

	compSettings := userSettings.Compaction
	if opts.CompactionSettings != nil {
		compSettings = *opts.CompactionSettings
	}
	if opts.AutoCompaction != nil {
		compSettings.Enabled = *opts.AutoCompaction
	}

	retSettings := userSettings.Retry
	if opts.RetrySettings != nil {
		retSettings = *opts.RetrySettings
	}
	if opts.AutoRetry != nil {
		retSettings.Enabled = *opts.AutoRetry
	}

	autoResize := userSettings.AutoResizeImages
	if opts.AutoResizeImages != nil {
		autoResize = *opts.AutoResizeImages
	}

	cmMode := userSettings.CodemodeMode
	if opts.CodemodeMode == "only" || opts.CodemodeMode == "on" {
		cmMode = opts.CodemodeMode
	}
	if cmMode != "only" {
		cmMode = "on"
	}
	cmBudget := userSettings.CodemodeInlineBudget
	if opts.CodemodeInlineBudget != nil && *opts.CodemodeInlineBudget >= 0 {
		cmBudget = *opts.CodemodeInlineBudget
	}

	rt := &SessionRuntime{
		opts:                      opts,
		cwd:                       cwd,
		agentDir:                  agentDir,
		registry:                  reg,
		sessionMgr:                sessMgr,
		compactionSettings:        compSettings,
		retrySettings:             retSettings,
		autoResizeImages:          autoResize,
		codemodeMode:              cmMode,
		codemodeInlineBudget:      cmBudget,
		diagnostics:               loadDiags,
		toolSources:               make(map[string]skills.SourceInfo),
		activeToolNames:           make(map[string]bool),
		activatedOnReg:            make(map[string]bool),
		authEnv:                   authEnv,
		earlyPersistedToolResults: make(map[string]bool),
		pendingNamespaces:         make(map[string]<-chan error),
		subscribers:               make(map[int]func(SessionEvent)),
	}
	rt.opts.Env = toolEnv

	disabledBuiltins := slices.Clone(opts.DisabledBuiltinExtensions)
	if opts.NoMCP && !slices.Contains(disabledBuiltins, BuiltinMCPName) {
		disabledBuiltins = append(disabledBuiltins, BuiltinMCPName)
	}

	mergedSkills := append(slices.Clone(userSettings.Skills), opts.SkillPaths...)
	mergedPrompts := append(slices.Clone(userSettings.Prompts), opts.PromptPaths...)
	isDefAgent := opts.AgentDir == "" && isDefaultAgentDirPath(agentDir)

	rt.resourceLoader = NewResourceLoader(ctx, ResourceLoaderOptions{
		Cwd:                       cwd,
		AgentDir:                  agentDir,
		IsDefaultAgentDir:         isDefAgent,
		NoExtensions:              opts.NoExtensions,
		DisabledBuiltinExtensions: disabledBuiltins,
		Extensions:                opts.Extensions,
		BuiltinFactory: func(bCtx context.Context) []extensions.InlineExtension {
			return []extensions.InlineExtension{
				BuiltinToolSearchExtension(rt),
				BuiltinCodemodeExtension(rt),
				BuiltinMCPExtension(bCtx, rt),
			}
		},
		EventBus:            opts.EventBus,
		NoSkills:            opts.NoSkills,
		SkillPaths:          mergedSkills,
		NoPromptTemplates:   opts.NoPromptTemplates,
		PromptPaths:         mergedPrompts,
		NoContextFiles:      opts.NoContextFiles,
		HasSystemPromptFlag: opts.HasSystemPromptFlag,
		SystemPromptFlag:    opts.SystemPrompt,
		AppendSystemPrompts: opts.AppendSystemPrompts,
	})
	rt.extRunner = rt.resourceLoader.Runner()
	rt.bindExtensionRunner()

	// Resolve initial model & thinking level (CLI flags -> restored session -> settings.json -> builtin/extension default)
	restoredCtx := sessMgr.BuildContext()
	model, thinking, err := rt.resolveInitialModelAndThinking(opts, restoredCtx, userSettings)
	if err != nil {
		return nil, err
	}

	// Build tool loadout (built-ins + custom + extension tools including MCP, codemode, tool_search)
	rt.mu.Lock()
	rt.assembleToolsLocked()
	rt.mu.Unlock()
	rt.activateIndirectHelpersIfNeeded()

	rt.mu.Lock()
	rt.promptOpts = rt.buildPromptOptionsLocked()
	activeTools := rt.computeActiveToolsLocked()
	rt.mu.Unlock()

	initMsgs := restoredCtx.Messages
	if initMsgs == nil {
		initMsgs = []ai.Message{}
	}

	streamFn := opts.StreamFn
	if streamFn == nil {
		streamFn = func(sCtx context.Context, m ai.Model, tx ai.TranscriptContext, sOpts ai.StreamOptions) *ai.EventStream {
			if opts.APIKey != "" && sOpts.APIKey == "" {
				sOpts.APIKey = opts.APIKey
			}
			return rt.registry.Stream(sCtx, m, tx, sOpts)
		}
	}

	beforeToolHook := func(hookCtx context.Context, bctx agent.BeforeToolCallContext) *agent.BeforeToolCallResult {
		if rt.extRunner == nil {
			return nil
		}
		// The hook runs under the tool call's context, so an abort is not held up by a tool_call
		// handler that is still waiting (on a confirmation dialog, for example).
		res, err := rt.extRunner.EmitToolCallContext(hookCtx, extensions.ToolCallEvent{
			ToolCallID: bctx.ToolCall.ID,
			ToolName:   bctx.ToolCall.Name,
			Input:      bctx.Args,
		})
		if err != nil && hookCtx != nil && hookCtx.Err() != nil {
			return &agent.BeforeToolCallResult{Block: true, Reason: "Operation aborted"}
		}
		if err != nil {
			return &agent.BeforeToolCallResult{Block: true, Reason: err.Error()}
		}
		if res != nil && res.Block {
			reason := strings.TrimSpace(res.Reason)
			if reason == "" {
				reason = "Tool execution was blocked by an extension"
			}
			return &agent.BeforeToolCallResult{Block: true, Reason: reason}
		}
		return nil
	}

	afterToolHook := func(_ context.Context, actx agent.AfterToolCallContext) *agent.AfterToolCallResult {
		content := actx.Result.Content
		details := actx.Result.Details
		isErr := actx.IsError
		changed := false

		if rt.extRunner != nil {
			patch := rt.extRunner.EmitToolResult(extensions.ToolResultEvent{
				ToolCallID: actx.ToolCall.ID,
				ToolName:   actx.ToolCall.Name,
				Input:      actx.Args,
				Content:    content,
				Details:    details,
				IsError:    isErr,
			})
			if patch != nil {
				if patch.Content != nil {
					content = patch.Content
					changed = true
				}
				if patch.Details != nil {
					details = patch.Details
					changed = true
				}
				if patch.IsError != nil {
					isErr = *patch.IsError
					changed = true
				}
			}
		}

		normContent := tools.NormalizeToolResultImages(content, rt.autoResizeImages, nil)
		if !slices.EqualFunc(normContent, content, func(a, b ai.ContentBlock) bool {
			return a.Type == b.Type && a.Text == b.Text && a.Data == b.Data && a.MimeType == b.MimeType
		}) {
			content = normContent
			changed = true
		}

		if !changed {
			return nil
		}
		errCopy := isErr
		return &agent.AfterToolCallResult{
			Content:    content,
			HasContent: true,
			Details:    details,
			HasDetails: true,
			IsError:    &errCopy,
		}
	}

	rt.agent = agent.New(agent.Options{
		InitialModel:    model,
		InitialThinking: thinking,
		InitialTools:    activeTools,
		InitialMessages: initMsgs,
		SteeringMode:    userSettings.SteeringMode,
		FollowUpMode:    userSettings.FollowUpMode,
		StreamFn:        streamFn,
		SessionID:       sessMgr.SessionID(),
		Env:             mergedInitEnv,
		MaxRetries:      -1, // Handled at SessionRuntime level with auto_retry_start/end events
		MaxTurns:        opts.MaxTurns,
		OnToolCallSettled: func(trMsg ai.Message) {
			if trMsg.ToolCallID == "" {
				return
			}
			// Persist finished tool results immediately so a crash mid-batch preserves completed sibling work.
			if _, appendErr := rt.sessionMgr.AppendMessage(trMsg); appendErr == nil {
				rt.mu.Lock()
				rt.earlyPersistedToolResults[trMsg.ToolCallID] = true
				rt.mu.Unlock()
			}
		},
		TransformContext: func(_ context.Context, messages []ai.Message) []ai.Message {
			if rt.extRunner == nil {
				return messages
			}
			return rt.extRunner.EmitContext(messages)
		},
		BeforeToolCall:            beforeToolHook,
		AfterToolCall:             afterToolHook,
		SkipRemainingToolsOnSteer: opts.SkipRemainingToolsOnSteer,
		ToolNotFoundMessage: func(toolName string) string {
			// Pi 1.11.0: while codemode is active, a direct call of a tool only scripts reach (an MCP
			// tool behind code mode, a codemode or deferred tool that is not loaded) says how to reach it.
			rt.mu.Lock()
			defer rt.mu.Unlock()
			if !rt.activeToolNames[codemode.ToolName] {
				return ""
			}
			for _, tl := range rt.callableToolsLocked() {
				if tl.Name == toolName {
					return fmt.Sprintf("Tool %s is not available as a direct tool call: call it from a codemode script, as await tools.%s(args)", toolName, codemode.ToIdentifier(toolName))
				}
			}
			return ""
		},
		FinishTurn: func(_ context.Context, turn agent.TurnContext) agent.TurnAction {
			rt.flushPendingCustomMessages()
			if rt.extRunner == nil {
				return agent.TurnActionDefault
			}
			rt.mu.Lock()
			tIdx := rt.turnCounter
			rt.turnCounter++
			rt.mu.Unlock()

			res := rt.extRunner.EmitTurnEnd(extensions.TurnEndEvent{
				TurnIndex:   tIdx,
				Message:     turn.Message,
				ToolResults: turn.ToolResults,
			})
			for _, entry := range res.Entries {
				if entry.Message != nil {
					rt.appendCustomMessageImmediate(customMessageToAIMessage(*entry.Message))
				} else if entry.CustomType != "" {
					if e, err := rt.sessionMgr.AppendCustomEntry(entry.CustomType, entry.CustomData); err == nil {
						eCopy := e
						rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
					}
				}
			}
			if res.Continue {
				return agent.TurnActionContinue
			}
			return agent.TurnActionDefault
		},
		GetAPIKey: func(_ context.Context, provider string) string {
			rt.mu.Lock()
			curEnv := rt.snapshotAuthEnvLocked()
			explicit := rt.opts.APIKey
			rt.mu.Unlock()
			if curModel := rt.agent.Model(); curModel.API == ai.VirtualModelAPI && curModel.Provider == provider {
				return explicit
			}
			return rt.registry.ResolveAPIKey(provider, explicit, curEnv)
		},
		MakeToolCallCtx: func(parentCallID string, current agent.AgentContext, curModel ai.Model, curThinking ai.ThinkingLevel) *agent.ToolCallContext {
			rt.mu.Lock()
			callable := rt.callableToolsLocked()
			sessID := rt.sessionMgr.SessionID()
			sessFile := rt.sessionMgr.SessionFile()
			toolEnv := rt.snapshotToolEnvLocked()
			rt.mu.Unlock()

			var nestedSeq atomic.Uint64
			var execNested agent.ExecuteNestedToolFn
			execNested = func(nCtx context.Context, name string, args map[string]any) (agent.ToolCallOutcome, error) {
				callID := fmt.Sprintf("%s/%d", parentCallID, nestedSeq.Add(1))
				tc := ai.ToolCallBlock(callID, name, args)
				nestedCfg := agent.LoopConfig{
					BeforeToolCall: beforeToolHook,
					AfterToolCall:  afterToolHook,
					MakeToolCallCtx: func(id string, _ agent.AgentContext, _ ai.Model, _ ai.ThinkingLevel) *agent.ToolCallContext {
						return &agent.ToolCallContext{
							Cwd:         rt.cwd,
							Env:         rt.snapshotToolEnv(),
							Model:       curModel,
							Thinking:    curThinking,
							SessionID:   sessID,
							SessionFile: sessFile,
							Caller:      "tools",
							Tools:       callable,
							ExecuteTool: execNested,
						}
					},
				}
				outcome := agent.RunNestedToolCall(
					nCtx,
					tc,
					callable,
					current,
					ai.Message{Role: ai.RoleAssistant},
					nestedCfg,
					parentCallID,
					func(ev agent.Event) {
						evCopy := ev
						rt.emit(SessionEvent{Type: string(ev.Type), AgentEvent: &evCopy})
					},
				)
				return outcome, nil
			}

			return &agent.ToolCallContext{
				Cwd:         rt.cwd,
				Env:         toolEnv,
				Model:       curModel,
				Thinking:    curThinking,
				SessionID:   sessID,
				SessionFile: sessFile,
				Caller:      "model",
				Tools:       callable,
				ExecuteTool: execNested,
			}
		},
	})

	rt.unsubAgent = rt.agent.Subscribe(rt.onAgentEvent)

	// Record initial model & thinking on new sessions when non-empty
	if len(restoredCtx.Messages) == 0 && model.ID != "" {
		_, _ = sessMgr.AppendModelChange(model.Provider, model.ID)
		if thinking != "" && thinking != ai.ThinkingOff {
			_, _ = sessMgr.AppendThinkingLevelChange(string(thinking))
		}
	}

	if rt.extRunner != nil {
		rt.extRunner.EmitSessionStart(extensions.SessionStartEvent{Reason: "startup"})
	}

	return rt, nil
}

func loadAuthJSONIntoEnv(agentDir string, reg *ai.Registry, env map[string]string) []skills.Diagnostic {
	if agentDir == "" {
		return nil
	}
	authPath := filepath.Join(agentDir, "auth.json")
	b, err := os.ReadFile(authPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return []skills.Diagnostic{{
			Type:    "warning",
			Message: fmt.Sprintf("failed to read auth.json: %v", err),
			Path:    authPath,
		}}
	}
	b = bytes.TrimPrefix(b, []byte("\xef\xbb\xbf"))
	cleaned := ai.StripJSONComments(b)
	if len(bytes.TrimSpace(cleaned)) == 0 {
		return nil
	}
	var raw map[string]any
	if err := json.Unmarshal(cleaned, &raw); err != nil {
		return []skills.Diagnostic{{
			Type:    "warning",
			Message: fmt.Sprintf("failed to parse auth.json: %v", err),
			Path:    authPath,
		}}
	}
	for provID, entry := range raw {
		var key string
		switch v := entry.(type) {
		case string:
			key = v
		case map[string]any:
			if k, ok := v["key"].(string); ok {
				key = k
			} else if k, ok := v["apiKey"].(string); ok {
				key = k
			}
		}
		if key == "" {
			continue
		}
		if prov, ok := reg.Provider(provID); ok && len(prov.EnvKeys) > 0 {
			if os.Getenv(prov.EnvKeys[0]) == "" {
				env[prov.EnvKeys[0]] = key
			}
		}
	}
	return nil
}

func initSessionManager(cwd, agentDir string, opts Options) (*session.Manager, error) {
	if opts.NoSession {
		return session.InMemory(cwd, &session.NewSessionOptions{ID: opts.SessionID}), nil
	}
	sessDir := opts.SessionDir
	if sessDir == "" {
		if opts.Env != nil && opts.Env["PI_SESSION_DIR"] != "" {
			sessDir = opts.Env["PI_SESSION_DIR"]
		} else if v := os.Getenv("PI_SESSION_DIR"); v != "" {
			sessDir = v
		} else {
			sessDir = session.DefaultSessionDir(cwd, agentDir)
		}
	}
	switch {
	case opts.ForkFrom != "":
		srcPath, err := resolveSessionTarget(opts.ForkFrom, sessDir)
		if err != nil {
			return nil, err
		}
		opened, err := session.Open(srcPath, sessDir, cwd)
		if err != nil {
			return nil, err
		}
		if leaf := opened.LeafID(); leaf != nil {
			if _, err := opened.CreateBranchedSession(*leaf); err != nil {
				return nil, err
			}
		} else {
			opened.NewSession(&session.NewSessionOptions{ParentSession: srcPath})
		}
		return opened, nil
	case opts.SessionFile != "":
		targetPath, err := resolveSessionTarget(opts.SessionFile, sessDir)
		if err != nil {
			return nil, err
		}
		return session.Open(targetPath, sessDir, cwd)
	case opts.SessionID != "":
		if err := session.ValidateSessionID(opts.SessionID); err != nil {
			return nil, err
		}
		if existing, err := resolveSessionTarget(opts.SessionID, sessDir); err == nil {
			return session.Open(existing, sessDir, cwd)
		}
		return session.Create(cwd, sessDir, &session.NewSessionOptions{ID: opts.SessionID})
	case opts.ContinueRecent:
		return session.ContinueRecent(cwd, sessDir)
	default:
		return session.Create(cwd, sessDir, nil)
	}
}

func resolveSessionTarget(pathOrID, sessDir string) (string, error) {
	if info, err := os.Stat(pathOrID); err == nil && !info.IsDir() {
		return pathOrID, nil
	}
	entries, err := os.ReadDir(sessDir)
	if err != nil {
		return "", fmt.Errorf("session %q not found", pathOrID)
	}
	for _, de := range entries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".jsonl") {
			continue
		}
		if strings.Contains(de.Name(), "_"+pathOrID) || strings.HasPrefix(de.Name(), pathOrID) {
			return filepath.Join(sessDir, de.Name()), nil
		}
	}
	return "", fmt.Errorf("session %q not found in %s", pathOrID, sessDir)
}

func mergeExtraMCPEntries(base, extra []mcp.ServerEntry) []mcp.ServerEntry {
	byName := make(map[string]int, len(base))
	out := slices.Clone(base)
	for i, e := range out {
		byName[e.Name] = i
	}
	for _, e := range extra {
		if idx, ok := byName[e.Name]; ok {
			out[idx] = e
		} else {
			byName[e.Name] = len(out)
			out = append(out, e)
		}
	}
	return out
}

func splitThinkingSuffix(spec string) (modelPart string, thinking ai.ThinkingLevel) {
	s := strings.TrimSpace(spec)
	if s == "" {
		return "", ""
	}
	if colon := strings.LastIndexByte(s, ':'); colon > 0 {
		cand := ai.ThinkingLevel(s[colon+1:])
		if ai.IsValidThinkingLevel(string(cand)) {
			return s[:colon], cand
		}
	}
	return s, ""
}

func (rt *SessionRuntime) lookupModelFlexible(explicitProvider, rawSpec string) (ai.Model, bool) {
	rawSpec = strings.TrimSpace(rawSpec)
	if explicitProvider != "" {
		// 1. Exact (provider, rawSpec) — preserves slash-containing IDs like "deepseek/deepseek-flash"
		if m, ok := rt.registry.ResolveModel(explicitProvider, rawSpec); ok {
			return m, true
		}
		// 2. Redundant "<provider>/<id>" passed alongside --provider <provider>
		if strings.HasPrefix(strings.ToLower(rawSpec), strings.ToLower(explicitProvider)+"/") {
			trimmed := rawSpec[len(explicitProvider)+1:]
			if m, ok := rt.registry.ResolveModel(explicitProvider, trimmed); ok {
				return m, true
			}
		}
		// 3. Case-insensitive / fuzzy fallback within explicitProvider (respecting Model.Label and Model.Rank)
		var provModels []ai.Model
		for _, m := range rt.registry.AllModels() {
			if strings.EqualFold(m.Provider, explicitProvider) {
				provModels = append(provModels, m)
			}
		}
		for _, m := range provModels {
			if strings.EqualFold(m.ID, rawSpec) {
				return m, true
			}
		}
		if m, ok := ai.BestFuzzyModelMatch(ai.FuzzyMatchModels(rawSpec, provModels)); ok {
			return m, true
		}
		return ai.Model{}, false
	}

	if rawSpec == "" {
		return ai.Model{}, false
	}
	// When no explicit --provider is given:
	// 1. Check "<provider>/<rest>" if <provider> is a registered provider ID
	if slash := strings.IndexByte(rawSpec, '/'); slash > 0 {
		candProv := rawSpec[:slash]
		candID := rawSpec[slash+1:]
		if _, hasProv := rt.registry.Provider(candProv); hasProv {
			if m, ok := rt.registry.ResolveModel(candProv, candID); ok {
				return m, true
			}
		}
	}
	// 2. Exact model ID across all providers (including slash IDs like "deepseek/deepseek-flash")
	if m, ok := rt.registry.ResolveModel("", rawSpec); ok {
		return m, true
	}
	// 3. Case-insensitive / fuzzy fallback across all providers (respecting Model.Label and Model.Rank)
	allModels := rt.registry.AllModels()
	for _, m := range allModels {
		if strings.EqualFold(m.ID, rawSpec) || strings.EqualFold(m.Provider+"/"+m.ID, rawSpec) {
			return m, true
		}
	}
	if m, ok := ai.BestFuzzyModelMatch(ai.FuzzyMatchModels(rawSpec, allModels)); ok {
		return m, true
	}
	return ai.Model{}, false
}

func hasThinkingEntry(entries []session.Entry) bool {
	for _, e := range entries {
		if e.Type == session.EntryTypeThinkingLevelChange {
			return true
		}
	}
	return false
}

func (rt *SessionRuntime) resolveInitialModelAndThinking(opts Options, restored session.SessionContext, userSettings UserSettings) (ai.Model, ai.ThinkingLevel, error) {
	rawSpec, specThinking := splitThinkingSuffix(opts.Model)
	thinking := opts.ThinkingLevel
	if thinking == "" && specThinking != "" {
		thinking = specThinking
	}
	if thinking == "" && (hasThinkingEntry(rt.sessionMgr.GetBranch("")) || len(restored.Messages) > 0) && restored.ThinkingLevel != "" {
		thinking = ai.ThinkingLevel(restored.ThinkingLevel)
	}
	if thinking == "" && userSettings.DefaultThinkingLevel != "" {
		thinking = userSettings.DefaultThinkingLevel
	}
	if thinking == "" {
		thinking = ai.ThinkingOff
	}

	if opts.Provider != "" || rawSpec != "" {
		if m, ok := rt.lookupModelFlexible(opts.Provider, rawSpec); ok {
			return m, clampThinkingForModel(m, thinking), nil
		}
		return ai.Model{}, "", fmt.Errorf("model not found: %s/%s", opts.Provider, rawSpec)
	}

	if restored.Model != nil {
		if m, ok := rt.lookupModelFlexible(restored.Model.Provider, restored.Model.ModelID); ok {
			return m, clampThinkingForModel(m, thinking), nil
		}
	}

	if userSettings.DefaultProvider != "" || userSettings.DefaultModel != "" {
		if m, ok := rt.lookupModelFlexible(userSettings.DefaultProvider, userSettings.DefaultModel); ok {
			return m, clampThinkingForModel(m, thinking), nil
		}
	}

	// Default: DeepSeek default model or first available model in registry
	if m, ok := rt.registry.ResolveModel(deepseek.ProviderID, deepseek.DefaultModelID); ok {
		return m, clampThinkingForModel(m, thinking), nil
	}
	all := rt.registry.AvailableModels(rt.opts.Env)
	if len(all) > 0 {
		return all[0], clampThinkingForModel(all[0], thinking), nil
	}
	return ai.Model{}, thinking, nil
}

func clampThinkingForModel(m ai.Model, lvl ai.ThinkingLevel) ai.ThinkingLevel {
	return ai.ClampThinkingLevel(m, lvl)
}

func matchesToolFilter(name string, patterns []string) bool {
	for _, p := range patterns {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if p == "*" || strings.EqualFold(p, name) {
			return true
		}
		if strings.HasSuffix(p, "*") && strings.HasPrefix(name, strings.TrimSuffix(p, "*")) {
			return true
		}
		if matched, err := filepath.Match(p, name); err == nil && matched {
			return true
		}
	}
	return false
}

func (rt *SessionRuntime) assembleToolsLocked() {
	opts := rt.opts
	var reg []agent.Tool
	srcs := make(map[string]skills.SourceInfo)
	active := make(map[string]bool)
	for k, v := range rt.activeToolNames {
		if v {
			active[k] = true
		}
	}
	if rt.activatedOnReg == nil {
		rt.activatedOnReg = make(map[string]bool)
	}

	hasAllowlist := len(opts.AllowedTools) > 0
	allowlistFiltersMCP := opts.NoTools || slices.ContainsFunc(opts.AllowedTools, func(p string) bool {
		return strings.HasPrefix(p, "mcp__")
	})

	isExcluded := func(name string) bool {
		return len(opts.ExcludedTools) > 0 && matchesToolFilter(name, opts.ExcludedTools)
	}

	byName := make(map[string]int)
	addTool := func(t agent.Tool, si skills.SourceInfo, defaultActive bool) {
		if idx, exists := byName[t.Name]; exists {
			reg[idx] = t
		} else {
			byName[t.Name] = len(reg)
			reg = append(reg, t)
		}
		srcs[t.Name] = si
		if !rt.activatedOnReg[t.Name] {
			rt.activatedOnReg[t.Name] = true
			if defaultActive {
				active[t.Name] = true
			}
		}
	}

	// 1. Built-in coding tools (in canonical deterministic order for KV-Cache prefix stability)
	if !opts.NoTools && !opts.NoBuiltinTools {
		allBuiltins := tools.OrderedBuiltinTools(rt.cwd)
		defaultActive := map[string]bool{"read": true, "bash": true, "edit": true, "write": true}
		for _, bt := range allBuiltins {
			if bt.Name == "read" {
				bt = tools.NewReadToolWithOptions(rt.cwd, rt.autoResizeImages)
			}
			if isExcluded(bt.Name) {
				continue
			}
			si := skills.CreateSyntheticSourceInfo(skills.BuiltinPathPrefix+bt.Name, "builtin", skills.ScopeTemporary, "")
			if hasAllowlist {
				if !matchesToolFilter(bt.Name, opts.AllowedTools) {
					continue
				}
				addTool(bt, si, true)
			} else if defaultActive[bt.Name] {
				addTool(bt, si, true)
			}
		}
	}

	// 2. Custom host tools
	if !opts.NoTools {
		for _, ct := range opts.CustomTools {
			if isExcluded(ct.Name) {
				continue
			}
			if hasAllowlist && !matchesToolFilter(ct.Name, opts.AllowedTools) {
				continue
			}
			exp := ct.Exposure
			defAct := exp == "" || exp == agent.ExposureDirect || exp == agent.ExposureModelOnly
			si := skills.CreateSyntheticSourceInfo("<sdk:"+ct.Name+">", "sdk", skills.ScopeTemporary, "")
			addTool(ct, si, defAct)
		}
	}

	// 3. Extension tools (including built-in mcp, codemode, tool-search, and user extensions)
	if rt.extRunner != nil {
		for _, rtool := range rt.extRunner.RegisteredTools() {
			def := rtool.Definition
			name := def.Name
			if isExcluded(name) {
				continue
			}
			isMCP := strings.HasPrefix(name, "mcp__")
			if isMCP {
				if allowlistFiltersMCP && (opts.NoTools || (hasAllowlist && !matchesToolFilter(name, opts.AllowedTools))) {
					continue
				}
			} else {
				if opts.NoTools {
					continue
				}
				if hasAllowlist && !matchesToolFilter(name, opts.AllowedTools) {
					// Keep inactive helper tools (codemode, tool_search) registered in allTools if indirect MCP needs them
					if def.DefaultActive == nil || *def.DefaultActive {
						continue
					}
				}
			}

			wrapped := rt.extRunner.WrapTool(def)
			exp := wrapped.Exposure
			defAct := exp == "" || exp == agent.ExposureDirect || exp == agent.ExposureModelOnly
			if def.DefaultActive != nil {
				defAct = *def.DefaultActive
			}
			if hasAllowlist && matchesToolFilter(name, opts.AllowedTools) {
				defAct = true
			}
			addTool(wrapped, rtool.SourceInfo, defAct)
		}
	}

	// Prune active flags for tools no longer present
	present := make(map[string]bool, len(reg))
	for _, t := range reg {
		present[t.Name] = true
	}
	for k := range active {
		if !present[k] {
			delete(active, k)
		}
	}

	rt.allTools = reg
	rt.toolSources = srcs
	rt.activeToolNames = active
}

func (rt *SessionRuntime) effectiveCodemodeMode() string {
	if rt.codemodeMode == "only" {
		return "only"
	}
	return "on"
}

func (rt *SessionRuntime) effectiveCodemodeBudget() int {
	if rt.codemodeInlineBudget > 0 {
		return rt.codemodeInlineBudget
	}
	return 0
}

func (rt *SessionRuntime) callableToolsLocked() []agent.Tool {
	var out []agent.Tool
	for _, tl := range rt.allTools {
		if tl.Name == codemode.ToolName || tl.Exposure == agent.ExposureModelOnly || tl.Exposure == agent.ExposureHidden {
			continue
		}
		exp := tl.Exposure
		if exp == "" {
			exp = agent.ExposureDirect
		}
		if exp == agent.ExposureDirect && !rt.activeToolNames[tl.Name] {
			continue
		}
		out = append(out, tl)
	}
	return out
}

func (rt *SessionRuntime) computeActiveToolsLocked() []agent.Tool {
	cmActive := rt.activeToolNames[codemode.ToolName]
	cmMode := rt.effectiveCodemodeMode()
	var out []agent.Tool
	for _, tl := range rt.allTools {
		if !rt.activeToolNames[tl.Name] {
			continue
		}
		exp := tl.Exposure
		if exp == "" {
			exp = agent.ExposureDirect
		}
		if cmActive && cmMode == "only" && exp == agent.ExposureDirect {
			continue
		}
		if cmActive && cmMode == "on" && tl.Name != codemode.ToolName && exp != agent.ExposureModelOnly {
			if desc := codemode.DescribeScriptCall(tl); desc != "" {
				tl.Description = desc
			}
		}
		out = append(out, tl)
	}
	return out
}

func (rt *SessionRuntime) buildPromptOptionsLocked() SystemPromptOptions {
	var customPrompt string
	var forcePrompt *string
	var appendPrompt string
	var ctxFiles []ContextFile
	var loadedSkills []skills.Skill

	if rt.resourceLoader != nil {
		rl := rt.resourceLoader
		rl.mu.RLock()
		customPrompt = rl.customPrompt
		if rl.forceSystemPrompt != nil {
			s := *rl.forceSystemPrompt
			forcePrompt = &s
		}
		appendPrompt = rl.appendSystemPrompt
		ctxFiles = slices.Clone(rl.contextFiles)
		loadedSkills = slices.Clone(rl.skills)
		rl.mu.RUnlock()
	}

	var selected []string
	snippets := make(map[string]string)
	guidelines := make(map[string][]string)
	for _, tl := range rt.allTools {
		if !rt.activeToolNames[tl.Name] {
			continue
		}
		selected = append(selected, tl.Name)
		if tl.PromptSnippet != "" {
			snippets[tl.Name] = tl.PromptSnippet
		}
		if len(tl.PromptGuidelines) > 0 {
			guidelines[tl.Name] = slices.Clone(tl.PromptGuidelines)
		}
	}

	return SystemPromptOptions{
		CustomPrompt:       customPrompt,
		ForceSystemPrompt:  forcePrompt,
		SelectedTools:      selected,
		ToolSnippets:       snippets,
		ToolGuidelines:     guidelines,
		AppendSystemPrompt: appendPrompt,
		Cwd:                rt.cwd,
		ContextFiles:       ctxFiles,
		Skills:             loadedSkills,
	}
}

// Subscribe registers an event listener and returns an unsubscribe function.
func (rt *SessionRuntime) Subscribe(fn func(SessionEvent)) func() {
	rt.mu.Lock()
	rt.nextSubID++
	id := rt.nextSubID
	rt.subscribers[id] = fn
	rt.mu.Unlock()
	return func() {
		rt.mu.Lock()
		delete(rt.subscribers, id)
		rt.mu.Unlock()
	}
}

func (rt *SessionRuntime) emit(ev SessionEvent) {
	rt.mu.Lock()
	subs := make([]func(SessionEvent), 0, len(rt.subscribers))
	for _, fn := range rt.subscribers {
		subs = append(subs, fn)
	}
	rt.mu.Unlock()
	for _, fn := range subs {
		fn(ev)
	}
}

func (rt *SessionRuntime) onAgentEvent(ev agent.Event) {
	if ev.Type == agent.EventMessageStart && ev.Message != nil && (ev.Message.Role == ai.RoleUser || ev.Message.Role == ai.RoleCustom) {
		txt := ev.Message.TextContent()
		rt.mu.Lock()
		changed := false
		if idx := slices.Index(rt.steeringTexts, txt); idx >= 0 {
			rt.steeringTexts = slices.Delete(rt.steeringTexts, idx, idx+1)
			changed = true
		} else if idx := slices.Index(rt.followUpTexts, txt); idx >= 0 {
			rt.followUpTexts = slices.Delete(rt.followUpTexts, idx, idx+1)
			changed = true
		}
		st := slices.Clone(rt.steeringTexts)
		fu := slices.Clone(rt.followUpTexts)
		rt.mu.Unlock()
		if changed {
			rt.emit(SessionEvent{Type: string(EventQueueUpdate), Steering: st, FollowUp: fu})
		}
	}

	// Allow message_end extension hooks to inspect/override messages before persistence
	if ev.Type == agent.EventMessageEnd && ev.Message != nil && rt.extRunner != nil {
		if modified := rt.extRunner.EmitMessageEnd(*ev.Message); modified != nil {
			ev.Message = modified
		}
	}

	willRetry := false
	if ev.Type == agent.EventAgentEnd && !rt.abortRequested.Load() {
		for i := len(ev.Messages) - 1; i >= 0; i-- {
			if ev.Messages[i].Role == ai.RoleAssistant {
				rt.mu.Lock()
				rs := rt.retrySettings
				rt.mu.Unlock()
				if rs.Enabled && ai.IsRetryableError(ev.Messages[i], rt.agent.Model().ContextWindow) {
					willRetry = true
				}
				break
			}
		}
	}

	// Persist completed messages to JSONL SessionManager BEFORE emitting UI/extension events.
	if ev.Type == agent.EventMessageEnd && ev.Message != nil {
		msg := *ev.Message
		alreadySaved := false
		if msg.Role == ai.RoleToolResult && msg.ToolCallID != "" {
			rt.mu.Lock()
			if rt.earlyPersistedToolResults[msg.ToolCallID] {
				delete(rt.earlyPersistedToolResults, msg.ToolCallID)
				alreadySaved = true
			}
			rt.mu.Unlock()
		}
		if !alreadySaved {
			switch msg.Role {
			case ai.RoleSystem, ai.RoleUser, ai.RoleAssistant, ai.RoleToolResult:
				_, _ = rt.sessionMgr.AppendMessage(msg)
			case ai.RoleCustom:
				disp := true
				if msg.Display != nil {
					disp = *msg.Display
				}
				var content any = msg.RawText
				if msg.ContentIsBlocks {
					content = msg.Content
				}
				_, _ = rt.sessionMgr.AppendCustomMessageEntry(msg.CustomType, content, disp, msg.Details)
			}
		}
	}

	evCopy := ev
	rt.emit(SessionEvent{
		Type:       string(ev.Type),
		AgentEvent: &evCopy,
		WillRetry:  willRetry,
	})

	// Dispatch agent events to ExtensionRunner hooks
	if rt.extRunner != nil {
		switch ev.Type {
		case agent.EventAgentStart:
			rt.extRunner.EmitAgentStart()
		case agent.EventTurnStart:
			rt.mu.Lock()
			tIdx := rt.turnCounter
			rt.mu.Unlock()
			rt.extRunner.EmitTurnStart(extensions.TurnStartEvent{
				TurnIndex: tIdx,
				Timestamp: ai.NowMillis(),
			})
		case agent.EventMessageStart:
			if ev.Message != nil {
				rt.extRunner.EmitMessageStart(*ev.Message)
			}
		case agent.EventMessageUpdate:
			if ev.Message != nil {
				rt.extRunner.EmitMessageUpdate(extensions.MessageUpdateEvent{
					Message:               *ev.Message,
					AssistantMessageEvent: ev.AssistantMessageEvent,
				})
			}
		case agent.EventToolExecutionStart:
			argsMap, _ := ev.Args.(map[string]any)
			rt.extRunner.EmitToolExecutionStart(extensions.ToolExecutionEvent{
				ToolCallID:       ev.ToolCallID,
				ToolName:         ev.ToolName,
				Args:             argsMap,
				ParentToolCallID: ev.ParentToolCallID,
			})
		case agent.EventToolExecutionUpdate:
			argsMap, _ := ev.Args.(map[string]any)
			rt.extRunner.EmitToolExecutionUpdate(extensions.ToolExecutionEvent{
				ToolCallID:       ev.ToolCallID,
				ToolName:         ev.ToolName,
				Args:             argsMap,
				PartialResult:    ev.PartialResult,
				ParentToolCallID: ev.ParentToolCallID,
			})
		case agent.EventToolExecutionEnd:
			argsMap, _ := ev.Args.(map[string]any)
			rt.extRunner.EmitToolExecutionEnd(extensions.ToolExecutionEvent{
				ToolCallID:       ev.ToolCallID,
				ToolName:         ev.ToolName,
				Args:             argsMap,
				Result:           ev.Result,
				IsError:          ev.IsError,
				ParentToolCallID: ev.ParentToolCallID,
			})
		case agent.EventAgentEnd:
			rt.extRunner.EmitAgentEnd(extensions.AgentEndEvent{Messages: ev.Messages})
		}
	}
}

// Agent returns the underlying *agent.Agent.
func (rt *SessionRuntime) Agent() *agent.Agent { return rt.agent }

// SessionManager returns the underlying *session.Manager.
func (rt *SessionRuntime) SessionManager() *session.Manager { return rt.sessionMgr }

// Registry returns the underlying *ai.Registry.
func (rt *SessionRuntime) Registry() *ai.Registry { return rt.registry }

// Diagnostics returns startup and resource-loading diagnostics (including non-fatal config and MCP warnings).
func (rt *SessionRuntime) Diagnostics() []skills.Diagnostic {
	rt.mu.Lock()
	out := make([]skills.Diagnostic, 0, len(rt.diagnostics)+len(rt.mcpDiagnostics))
	out = append(out, rt.diagnostics...)
	out = append(out, rt.mcpDiagnostics...)
	rt.mu.Unlock()
	if rt.resourceLoader != nil {
		out = append(out, rt.resourceLoader.Diagnostics()...)
	}
	return out
}

func (rt *SessionRuntime) setMCPDiagnostics(diags []skills.Diagnostic) {
	rt.mu.Lock()
	rt.mcpDiagnostics = slices.Clone(diags)
	rt.mu.Unlock()
}

func (rt *SessionRuntime) isPromptPreflight() bool {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.promptPreflightCount > 0
}

// IsStreaming reports whether a run (including auto-retry or overflow recovery) is active.
func (rt *SessionRuntime) IsStreaming() bool {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.isRunning || rt.agent.IsStreaming()
}

// WaitForIdle blocks until the runtime is completely idle.
func (rt *SessionRuntime) WaitForIdle(ctx context.Context) error {
	rt.mu.Lock()
	running := rt.isRunning
	ch := rt.settledCh
	rt.mu.Unlock()
	if !running || ch == nil {
		return rt.agent.WaitForIdle(ctx)
	}
	select {
	case <-ch:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func makeUserMessage(text string, images []ai.ContentBlock) ai.Message {
	blocks := make([]ai.ContentBlock, 0, 1+len(images))
	if text != "" || len(images) == 0 {
		blocks = append(blocks, ai.TextBlock(text))
	}
	blocks = append(blocks, images...)
	return ai.NewUserBlocksMessage(blocks)
}

func hasSystemMessage(msgs []ai.Message) bool {
	for _, m := range msgs {
		if m.Role == ai.RoleSystem {
			return true
		}
	}
	return false
}

// Prompt sends a user prompt (or executes slash commands / queues when StreamingBehavior is set while streaming).
func (rt *SessionRuntime) Prompt(ctx context.Context, text string, opts PromptOptions) (PromptDisposition, error) {
	expand := true
	if opts.ExpandPromptTemplates != nil {
		expand = *opts.ExpandPromptTemplates
	}
	source := opts.Source
	if source == "" {
		source = "interactive"
	}

	// 1. Extension slash commands execute immediately (even while streaming) and manage their own LLM interaction
	if expand && strings.HasPrefix(text, "/") {
		if rt.tryExecuteExtensionCommand(text) {
			if opts.OnPreflight != nil {
				opts.OnPreflight(DispositionHandled)
			}
			return DispositionHandled, nil
		}
	}

	// 2. Input event hooks (transform or handle short-circuit)
	rt.mu.Lock()
	rt.promptPreflightCount++
	rt.mu.Unlock()
	preflightDone := false
	finishPreflight := func() {
		if !preflightDone {
			preflightDone = true
			rt.mu.Lock()
			rt.promptPreflightCount--
			rt.mu.Unlock()
		}
	}
	defer finishPreflight()

	curText := text
	curImages := opts.Images
	if rt.extRunner != nil {
		inRes := rt.extRunner.EmitInput(extensions.InputEvent{
			Text:              curText,
			Images:            curImages,
			Source:            source,
			StreamingBehavior: opts.StreamingBehavior,
		})
		if inRes.Action == "handled" {
			finishPreflight()
			if opts.OnPreflight != nil {
				opts.OnPreflight(DispositionHandled)
			}
			return DispositionHandled, nil
		}
		curText = inRes.Text
		curImages = inRes.Images
	}

	// 3. Expand /skill:<name> and /<template>
	if expand {
		curText = rt.expandSkillAndPromptTemplate(curText)
	}

	rt.mu.Lock()
	if !preflightDone {
		preflightDone = true
		rt.promptPreflightCount--
	}
	if rt.isCompacting {
		behavior := opts.StreamingBehavior
		if behavior == "steer" || behavior == "followUp" {
			rt.mu.Unlock()
			if behavior == "steer" {
				rt.queueSteerExpanded(curText, curImages)
				if opts.OnPreflight != nil {
					opts.OnPreflight(DispositionQueuedSteer)
				}
				return DispositionQueuedSteer, nil
			}
			rt.queueFollowUpExpanded(curText, curImages)
			if opts.OnPreflight != nil {
				opts.OnPreflight(DispositionQueuedFollowUp)
			}
			return DispositionQueuedFollowUp, nil
		}
		rt.mu.Unlock()
		return "", errors.New("Cannot submit a prompt while compaction is in progress. Wait for compaction to finish and retry.")
	}
	if rt.isRunning || rt.agent.IsStreaming() {
		behavior := opts.StreamingBehavior
		rt.mu.Unlock()
		switch behavior {
		case "steer":
			rt.queueSteerExpanded(curText, curImages)
			if opts.OnPreflight != nil {
				opts.OnPreflight(DispositionQueuedSteer)
			}
			return DispositionQueuedSteer, nil
		case "followUp":
			rt.queueFollowUpExpanded(curText, curImages)
			if opts.OnPreflight != nil {
				opts.OnPreflight(DispositionQueuedFollowUp)
			}
			return DispositionQueuedFollowUp, nil
		default:
			return "", errors.New("Agent is already processing a prompt. Specify streamingBehavior ('steer' or 'followUp') to queue the message.")
		}
	}

	model := rt.agent.Model()
	if model.ID == "" {
		rt.mu.Unlock()
		return "", errors.New("no model selected")
	}

	outerCtx, cancelOuter := context.WithCancel(ctx)
	settledCh := make(chan struct{})
	rt.isRunning = true
	rt.abortRequested.Store(false)
	rt.cancelOuterRun = cancelOuter
	rt.settledCh = settledCh
	rt.mu.Unlock()

	if opts.OnPreflight != nil {
		opts.OnPreflight(DispositionStarted)
	}

	userMsg := makeUserMessage(curText, curImages)
	err := rt.executeClaimedRun(outerCtx, cancelOuter, settledCh, curText, curImages, &userMsg)
	return DispositionStarted, err
}

// Continue resumes an interrupted session branch whose tail ends with a RoleUser
// or RoleToolResult message without appending a duplicate user prompt.
func (rt *SessionRuntime) Continue(ctx context.Context, onPreflight func()) error {
	rt.mu.Lock()
	if rt.isRunning || rt.isCompacting {
		rt.mu.Unlock()
		return errors.New("agent is already running")
	}
	model := rt.agent.Model()
	if model.ID == "" {
		rt.mu.Unlock()
		return errors.New("no model selected")
	}
	outerCtx, cancelOuter := context.WithCancel(ctx)
	settledCh := make(chan struct{})
	rt.isRunning = true
	rt.abortRequested.Store(false)
	rt.cancelOuterRun = cancelOuter
	rt.settledCh = settledCh
	rt.mu.Unlock()

	if onPreflight != nil {
		onPreflight()
	}
	return rt.executeClaimedRun(outerCtx, cancelOuter, settledCh, "", nil, nil)
}

func (rt *SessionRuntime) executeClaimedRun(outerCtx context.Context, cancelOuter context.CancelFunc, settledCh chan struct{}, rawPrompt string, images []ai.ContentBlock, triggerMsg *ai.Message) error {
	aborted := false
	defer func() {
		cancelOuter()
		rt.flushPendingCustomMessages()
		rt.mu.Lock()
		rt.isRunning = false
		rt.cancelOuterRun = nil
		rt.cancelRetry = nil
		close(settledCh)
		rt.mu.Unlock()
		rt.emit(SessionEvent{
			Type:    string(EventAgentSettled),
			Aborted: aborted,
		})
		if rt.extRunner != nil {
			rt.extRunner.EmitAgentSettled(extensions.AgentSettledEvent{Aborted: aborted})
		}
	}()

	rt.flushPendingCustomMessages()

	rt.mu.Lock()
	basePO := CloneSystemPromptOptions(rt.promptOpts)
	nextTurnMsgs := rt.pendingNextTurnMsgs
	rt.pendingNextTurnMsgs = nil
	rt.mu.Unlock()

	effectivePO := basePO
	var injectedCustom []extensions.CustomMessage
	if rt.extRunner != nil {
		draft := toSystemPromptDraft(basePO)
		injectedCustom, draft = rt.extRunner.EmitBeforeAgentStart(rawPrompt, images, BuildSystemPrompt(basePO), draft)
		effectivePO = fromSystemPromptDraft(draft)
	}

	var prompts []ai.Message
	existingMsgs := rt.agent.Messages()
	if !hasSystemMessage(existingMsgs) {
		sysMsg := CreateStructuredSystemMessage(effectivePO, nil)
		if triggerMsg == nil {
			if _, sErr := rt.sessionMgr.AppendMessage(sysMsg); sErr == nil {
				prepended := make([]ai.Message, 0, len(existingMsgs)+1)
				prepended = append(prepended, sysMsg)
				prepended = append(prepended, existingMsgs...)
				rt.agent.ReplaceMessages(prepended)
				existingMsgs = prepended
			}
		} else {
			prompts = append(prompts, sysMsg)
		}
	} else if triggerMsg != nil {
		if sysDelta := buildSystemDeltaIfChanged(existingMsgs, effectivePO); sysDelta != nil {
			prompts = append(prompts, *sysDelta)
		}
	}
	var err error
	if triggerMsg != nil {
		prompts = append(prompts, nextTurnMsgs...)
		for _, cm := range injectedCustom {
			prompts = append(prompts, customMessageToAIMessage(cm))
		}
		prompts = append(prompts, *triggerMsg)
		_, err = rt.agent.Prompt(outerCtx, prompts...)
	} else {
		_, err = rt.agent.Continue(outerCtx)
	}
	if err != nil {
		if outerCtx.Err() != nil || rt.abortRequested.Load() {
			aborted = true
		}
		return err
	}

	retryAttempt := 0
	overflowAttempted := false

	for {
		if rt.abortRequested.Load() || outerCtx.Err() != nil {
			aborted = true
			break
		}
		lastAsst := rt.lastAssistantMessage()
		if lastAsst == nil {
			break
		}
		if lastAsst.StopReason == ai.StopAborted {
			aborted = true
			break
		}

		rt.mu.Lock()
		compCfg := rt.compactionSettings
		retryCfg := rt.retrySettings
		curModel := rt.agent.Model()
		rt.mu.Unlock()

		// 1. Context overflow recovery: auto-compact once and Continue!
		if lastAsst.StopReason == ai.StopError && compCfg.Enabled && !overflowAttempted &&
			ai.IsContextOverflow(*lastAsst, curModel.ContextWindow) {
			overflowAttempted = true
			rt.omitLatestAssistantEntry()
			if _, cErr := rt.runCompactionInternal(outerCtx, "overflow", "", true); cErr == nil {
				if _, contErr := rt.agent.Continue(outerCtx); contErr == nil {
					continue
				}
			}
			break
		}

		// 2. Transient error auto-retry with exponential backoff!
		if lastAsst.StopReason == ai.StopError && retryCfg.Enabled && ai.IsRetryableError(*lastAsst, curModel.ContextWindow) {
			if retryAttempt >= retryCfg.MaxRetries {
				rt.emit(SessionEvent{
					Type:       string(EventAutoRetryEnd),
					Success:    false,
					Attempt:    retryAttempt,
					FinalError: lastAsst.ErrorMessage,
				})
				break
			}
			retryAttempt++
			delayMs := retryCfg.BaseDelay * (int64(1) << (retryAttempt - 1))
			if delayMs > retryCfg.MaxDelay {
				delayMs = retryCfg.MaxDelay
			}
			rt.emit(SessionEvent{
				Type:         string(EventAutoRetryStart),
				Attempt:      retryAttempt,
				MaxAttempts:  retryCfg.MaxRetries,
				DelayMs:      delayMs,
				ErrorMessage: lastAsst.ErrorMessage,
			})

			retryCtx, cancelWait := context.WithCancel(outerCtx)
			rt.mu.Lock()
			rt.cancelRetry = cancelWait
			rt.mu.Unlock()

			timer := time.NewTimer(time.Duration(delayMs) * time.Millisecond)
			select {
			case <-timer.C:
				cancelWait()
			case <-retryCtx.Done():
				timer.Stop()
				cancelWait()
				if rt.abortRequested.Load() || outerCtx.Err() != nil {
					aborted = true
				}
				rt.emit(SessionEvent{
					Type:       string(EventAutoRetryEnd),
					Success:    false,
					Attempt:    retryAttempt,
					FinalError: "Retry aborted",
				})
				return nil
			}

			rt.omitLatestAssistantEntry()
			if _, contErr := rt.agent.Continue(outerCtx); contErr != nil {
				break
			}
			after := rt.lastAssistantMessage()
			if after != nil && after.StopReason != ai.StopError {
				rt.emit(SessionEvent{
					Type:    string(EventAutoRetryEnd),
					Success: true,
					Attempt: retryAttempt,
				})
				retryAttempt = 0
			}
			continue
		}

		// 3. Actionable agent_before_settle boundary hook (extensions may inject messages and request Continue!)
		if lastAsst.StopReason != ai.StopError && rt.extRunner != nil {
			bRes := rt.extRunner.EmitAgentBeforeSettle(extensions.AgentBeforeSettleEvent{
				Messages: rt.agent.Messages(),
			})
			for _, entry := range bRes.Entries {
				if entry.Message != nil {
					rt.appendCustomMessageImmediate(customMessageToAIMessage(*entry.Message))
				} else if entry.CustomType != "" {
					if e, eErr := rt.sessionMgr.AppendCustomEntry(entry.CustomType, entry.CustomData); eErr == nil {
						eCopy := e
						rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
					}
				}
			}
			if bRes.Continue {
				if _, contErr := rt.agent.Continue(outerCtx); contErr == nil {
					continue
				}
			}
		}

		// 4. If new FollowUp or Steer messages arrived right before settling (e.g. from a background worker!), drain & continue!
		if rt.agent.PendingMessageCount() > 0 && !rt.abortRequested.Load() && outerCtx.Err() == nil {
			if _, contErr := rt.agent.Continue(outerCtx); contErr == nil {
				continue
			}
		}

		// 5. Post-turn threshold auto-compaction check (with 2-strike failure breaker)
		if lastAsst.StopReason != ai.StopError && compCfg.Enabled {
			rt.mu.Lock()
			compFails := rt.thresholdCompactFails
			rt.mu.Unlock()
			if compFails < 2 {
				proj := rt.sessionMgr.BuildProjection()
				branch := rt.sessionMgr.GetBranch("")
				est := compaction.EstimateProjectedContextTokens(proj, branch)
				if compaction.ShouldCompact(est.Tokens, curModel.ContextWindow, compCfg) {
					if _, cErr := rt.runCompactionInternal(outerCtx, "threshold", "", false); cErr != nil {
						rt.mu.Lock()
						rt.thresholdCompactFails++
						rt.mu.Unlock()
					}
				}
			}
		}
		break
	}

	return nil
}

func (rt *SessionRuntime) lastAssistantMessage() *ai.Message {
	msgs := rt.agent.Messages()
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == ai.RoleAssistant {
			cp := msgs[i].Clone()
			return &cp
		}
	}
	return nil
}

func (rt *SessionRuntime) omitLatestAssistantEntry() {
	branch := rt.sessionMgr.GetBranch("")
	for i := len(branch) - 1; i >= 0; i-- {
		e := branch[i]
		if e.Type == session.EntryTypeMessage && e.Message != nil && e.Message.Role == ai.RoleAssistant {
			if edit, err := rt.sessionMgr.AppendContextEdit(e.ID, nil); err == nil {
				editCopy := edit
				rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &editCopy})
			}
			break
		}
	}
	proj := rt.sessionMgr.BuildProjection()
	rt.agent.ReplaceMessages(proj.Messages)
}

func (rt *SessionRuntime) queueSteerExpanded(text string, images []ai.ContentBlock) {
	msg := makeUserMessage(text, images)
	rt.mu.Lock()
	rt.steeringTexts = append(rt.steeringTexts, text)
	st := slices.Clone(rt.steeringTexts)
	fu := slices.Clone(rt.followUpTexts)
	rt.mu.Unlock()
	rt.agent.Steer(msg)
	rt.emit(SessionEvent{Type: string(EventQueueUpdate), Steering: st, FollowUp: fu})
}

func (rt *SessionRuntime) queueFollowUpExpanded(text string, images []ai.ContentBlock) {
	msg := makeUserMessage(text, images)
	rt.mu.Lock()
	rt.followUpTexts = append(rt.followUpTexts, text)
	st := slices.Clone(rt.steeringTexts)
	fu := slices.Clone(rt.followUpTexts)
	rt.mu.Unlock()
	rt.agent.FollowUp(msg)
	rt.emit(SessionEvent{Type: string(EventQueueUpdate), Steering: st, FollowUp: fu})
}

// Steer queues a steering message into the active run (expanding /skill: and /template).
func (rt *SessionRuntime) Steer(text string, images []ai.ContentBlock) string {
	curText := text
	curImages := images
	if rt.extRunner != nil {
		inRes := rt.extRunner.EmitInput(extensions.InputEvent{
			Text:              curText,
			Images:            curImages,
			Source:            "interactive",
			StreamingBehavior: "steer",
		})
		if inRes.Action == "handled" {
			return "handled"
		}
		curText = inRes.Text
		curImages = inRes.Images
	}
	curText = rt.expandSkillAndPromptTemplate(curText)
	rt.queueSteerExpanded(curText, curImages)
	return "queued"
}

// FollowUp queues a follow-up message into the active run (expanding /skill: and /template).
func (rt *SessionRuntime) FollowUp(text string, images []ai.ContentBlock) string {
	curText := text
	curImages := images
	if rt.extRunner != nil {
		inRes := rt.extRunner.EmitInput(extensions.InputEvent{
			Text:              curText,
			Images:            curImages,
			Source:            "interactive",
			StreamingBehavior: "followUp",
		})
		if inRes.Action == "handled" {
			return "handled"
		}
		curText = inRes.Text
		curImages = inRes.Images
	}
	curText = rt.expandSkillAndPromptTemplate(curText)
	rt.queueFollowUpExpanded(curText, curImages)
	return "queued"
}

// ClearQueue drains and returns queued steering and follow-up texts.
func (rt *SessionRuntime) ClearQueue() (steering, followUp []string) {
	rt.agent.ClearAllQueues()
	rt.mu.Lock()
	steering = rt.steeringTexts
	followUp = rt.followUpTexts
	rt.steeringTexts = nil
	rt.followUpTexts = nil
	rt.mu.Unlock()
	if steering == nil {
		steering = []string{}
	}
	if followUp == nil {
		followUp = []string{}
	}
	rt.emit(SessionEvent{Type: string(EventQueueUpdate), Steering: []string{}, FollowUp: []string{}})
	return steering, followUp
}

// Abort cancels the active run (and any pending retry backoff) and waits until settled.
func (rt *SessionRuntime) Abort(ctx context.Context) {
	rt.abortRequested.Store(true)
	rt.mu.Lock()
	cancelOuter := rt.cancelOuterRun
	cancelRetry := rt.cancelRetry
	rt.mu.Unlock()
	if cancelRetry != nil {
		cancelRetry()
	}
	rt.agent.Abort()
	if cancelOuter != nil {
		cancelOuter()
	}
	_ = rt.WaitForIdle(ctx)
}

// AbortRetry cancels an in-progress retry backoff sleep without aborting an active stream.
func (rt *SessionRuntime) AbortRetry() {
	rt.mu.Lock()
	cancelRetry := rt.cancelRetry
	rt.mu.Unlock()
	if cancelRetry != nil {
		cancelRetry()
	}
}

// Compact manually compacts the current session history.
func (rt *SessionRuntime) Compact(ctx context.Context, customInstructions string) (*compaction.Result, error) {
	return rt.runCompactionInternal(ctx, "manual", customInstructions, false)
}

func (rt *SessionRuntime) runCompactionInternal(ctx context.Context, reason, customInstructions string, willRetry bool) (*compaction.Result, error) {
	rt.mu.Lock()
	if rt.isCompacting {
		rt.mu.Unlock()
		return nil, errors.New("compaction already in progress")
	}
	rt.isCompacting = true
	settings := rt.compactionSettings
	curModel := rt.agent.Model()
	curThinking := rt.agent.ThinkingLevel()
	envCopy := rt.snapshotAuthEnvLocked()
	explicitKey := rt.opts.APIKey
	rt.mu.Unlock()

	rt.emit(SessionEvent{Type: string(EventCompactionStart), Reason: reason})

	defer func() {
		rt.mu.Lock()
		rt.isCompacting = false
		rt.mu.Unlock()
	}()

	var extCompaction *compaction.Result
	fromExt := false
	if rt.extRunner != nil {
		beforeRes := rt.extRunner.EmitSessionBeforeCompact(extensions.SessionBeforeCompactEvent{
			CustomInstructions: customInstructions,
		})
		if beforeRes != nil {
			if beforeRes.Cancel {
				err := errors.New("compaction cancelled by extension")
				rt.emit(SessionEvent{
					Type:         string(EventCompactionEnd),
					Reason:       reason,
					Aborted:      true,
					WillRetry:    false,
					ErrorMessage: err.Error(),
				})
				return nil, err
			}
			if beforeRes.Compaction != nil {
				extCompaction = beforeRes.Compaction
				fromExt = true
			}
		}
	}

	var res *compaction.Result
	if extCompaction != nil {
		res = extCompaction
	} else {
		branch := rt.sessionMgr.GetBranch("")
		prep := compaction.PrepareCompaction(branch, settings)
		if prep == nil {
			err := errors.New("nothing to compact")
			rt.emit(SessionEvent{
				Type:         string(EventCompactionEnd),
				Reason:       reason,
				Aborted:      false,
				WillRetry:    false,
				ErrorMessage: err.Error(),
			})
			return nil, err
		}

		streamFn := rt.opts.StreamFn
		if streamFn == nil {
			streamFn = func(sCtx context.Context, m ai.Model, tx ai.TranscriptContext, sOpts ai.StreamOptions) *ai.EventStream {
				return rt.registry.Stream(sCtx, m, tx, sOpts)
			}
		}

		compAPIKey := explicitKey
		if curModel.API != ai.VirtualModelAPI {
			compAPIKey = rt.registry.ResolveAPIKey(curModel.Provider, explicitKey, envCopy)
		}
		var err error
		res, err = compaction.Compact(ctx, prep, compaction.Options{
			Model:              curModel,
			StreamFn:           streamFn,
			APIKey:             compAPIKey,
			Env:                envCopy,
			Thinking:           curThinking,
			CustomInstructions: customInstructions,
			SessionID:          rt.sessionMgr.SessionID(),
		})
		if err != nil {
			aborted := ctx.Err() != nil
			rt.emit(SessionEvent{
				Type:         string(EventCompactionEnd),
				Reason:       reason,
				Aborted:      aborted,
				WillRetry:    false,
				ErrorMessage: err.Error(),
			})
			return nil, err
		}
	}

	entry, err := rt.sessionMgr.AppendCompaction(res.Summary, res.FirstKeptEntryID, res.TokensBefore, res.Details, fromExt, res.Usage)
	if err != nil {
		// The compaction was not recorded, so the session still holds the uncompacted branch: keep
		// the live messages as they are instead of replacing them with a projection that lacks the
		// summary, and report the failure.
		err = fmt.Errorf("failed to save compaction: %w", err)
		rt.emit(SessionEvent{
			Type:         string(EventCompactionEnd),
			Reason:       reason,
			Aborted:      false,
			WillRetry:    false,
			ErrorMessage: err.Error(),
		})
		return nil, err
	}
	eCopy := entry
	rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
	if rt.extRunner != nil {
		rt.extRunner.EmitSessionCompact(extensions.SessionCompactEvent{
			CompactionEntry: entry,
			FromExtension:   fromExt,
		})
	}
	proj := rt.sessionMgr.BuildProjection()
	res.EstimatedTokensAfter = compaction.EstimateProjectedContextTokens(proj, rt.sessionMgr.GetBranch("")).Tokens
	rt.agent.ReplaceMessages(proj.Messages)

	rt.mu.Lock()
	rt.thresholdCompactFails = 0
	rt.mu.Unlock()

	rt.emit(SessionEvent{
		Type:             string(EventCompactionEnd),
		Reason:           reason,
		CompactionResult: res,
		Aborted:          false,
		WillRetry:        willRetry,
	})
	return res, nil
}

// NewSessionWithHooks starts a fresh session while firing session_before_switch and session_switch hooks.
func (rt *SessionRuntime) NewSessionWithHooks(ctx context.Context, parentSession string) (bool, error) {
	if rt.extRunner != nil {
		if res := rt.extRunner.EmitSessionBeforeSwitch(extensions.SessionBeforeSwitchEvent{Reason: "new"}); res != nil && res.Cancel {
			return true, nil
		}
	}
	prevFile := rt.sessionMgr.SessionFile()
	rt.Abort(ctx)
	var nsOpts *session.NewSessionOptions
	if parentSession != "" {
		nsOpts = &session.NewSessionOptions{ParentSession: parentSession}
	}
	rt.sessionMgr.NewSession(nsOpts)
	rt.resetAgentTranscript()
	if rt.extRunner != nil {
		rt.extRunner.EmitSessionSwitch(extensions.SessionSwitchEvent{
			Reason:              "new",
			PreviousSessionFile: prevFile,
		})
	}
	return false, nil
}

// NewSession starts a fresh session (aborting any active run first).
func (rt *SessionRuntime) NewSession(ctx context.Context, parentSession string) error {
	_, err := rt.NewSessionWithHooks(ctx, parentSession)
	return err
}

// SwitchSessionWithHooks switches to an existing session JSONL file while firing switch hooks.
func (rt *SessionRuntime) SwitchSessionWithHooks(ctx context.Context, sessionPath string) (bool, error) {
	if rt.extRunner != nil {
		if res := rt.extRunner.EmitSessionBeforeSwitch(extensions.SessionBeforeSwitchEvent{
			Reason:            "resume",
			TargetSessionFile: sessionPath,
		}); res != nil && res.Cancel {
			return true, nil
		}
	}
	prevFile := rt.sessionMgr.SessionFile()
	rt.Abort(ctx)
	if err := rt.sessionMgr.SetSessionFile(sessionPath); err != nil {
		return false, err
	}
	restored := rt.sessionMgr.BuildContext()
	if restored.Model != nil {
		if m, ok := rt.registry.ResolveModel(restored.Model.Provider, restored.Model.ModelID); ok {
			rt.agent.SetModel(m)
		}
	}
	if restored.ThinkingLevel != "" {
		rt.agent.SetThinkingLevel(ai.ThinkingLevel(restored.ThinkingLevel))
	}
	if len(restored.Messages) > 0 {
		rt.agent.ReplaceMessages(restored.Messages)
	} else {
		rt.resetAgentTranscript()
	}
	if rt.extRunner != nil {
		rt.extRunner.EmitSessionSwitch(extensions.SessionSwitchEvent{
			Reason:              "resume",
			PreviousSessionFile: prevFile,
		})
	}
	return false, nil
}

// SwitchSession switches to an existing session JSONL file on disk.
func (rt *SessionRuntime) SwitchSession(ctx context.Context, sessionPath string) error {
	_, err := rt.SwitchSessionWithHooks(ctx, sessionPath)
	return err
}

// ForkWithHooks creates a branched session from entryID while firing session_before_fork and session_fork hooks.
func (rt *SessionRuntime) ForkWithHooks(ctx context.Context, entryID string, atLeaf bool) (string, bool, error) {
	skipRestore := false
	if rt.extRunner != nil {
		if res := rt.extRunner.EmitSessionBeforeFork(extensions.SessionBeforeForkEvent{EntryID: entryID}); res != nil {
			if res.Cancel {
				return "", true, nil
			}
			skipRestore = res.SkipConversationRestore
		}
	}
	prevFile := rt.sessionMgr.SessionFile()
	rt.Abort(ctx)
	target, ok := rt.sessionMgr.GetEntry(entryID)
	if !ok {
		return "", false, fmt.Errorf("entry not found: %s", entryID)
	}
	selectedText := ""
	branchLeaf := entryID
	if !atLeaf && target.Type == session.EntryTypeMessage && target.Message != nil && target.Message.Role == ai.RoleUser {
		selectedText = target.Message.TextContent()
		if target.ParentID != nil {
			branchLeaf = *target.ParentID
		} else {
			rt.sessionMgr.NewSession(&session.NewSessionOptions{ParentSession: prevFile})
			rt.resetAgentTranscript()
			if rt.extRunner != nil {
				rt.extRunner.EmitSessionFork(extensions.SessionForkEvent{PreviousSessionFile: prevFile})
			}
			return selectedText, false, nil
		}
	}
	if _, err := rt.sessionMgr.CreateBranchedSession(branchLeaf); err != nil {
		return "", false, err
	}
	if !skipRestore {
		restored := rt.sessionMgr.BuildContext()
		if len(restored.Messages) > 0 {
			rt.agent.ReplaceMessages(restored.Messages)
		} else {
			rt.resetAgentTranscript()
		}
	}
	if rt.extRunner != nil {
		rt.extRunner.EmitSessionFork(extensions.SessionForkEvent{PreviousSessionFile: prevFile})
	}
	return selectedText, false, nil
}

// Fork creates a branched session from entryID (returning the selected user message text when applicable).
func (rt *SessionRuntime) Fork(ctx context.Context, entryID string, atLeaf bool) (string, error) {
	txt, _, err := rt.ForkWithHooks(ctx, entryID, atLeaf)
	return txt, err
}

func (rt *SessionRuntime) resetAgentTranscript() {
	rt.agent.Reset()
	m := rt.agent.Model()
	if m.ID != "" {
		_, _ = rt.sessionMgr.AppendModelChange(m.Provider, m.ID)
	}
	lvl := rt.agent.ThinkingLevel()
	if lvl != "" && lvl != ai.ThinkingOff {
		_, _ = rt.sessionMgr.AppendThinkingLevelChange(string(lvl))
	}
}

// SetModel switches the active model and records a model_change entry.
func (rt *SessionRuntime) SetModel(provider, modelID string) (ai.Model, error) {
	m, ok := rt.lookupModelFlexible(provider, modelID)
	if !ok {
		return ai.Model{}, fmt.Errorf("Model not found: %s/%s", provider, modelID)
	}
	rt.agent.SetModel(m)
	clamped := clampThinkingForModel(m, rt.agent.ThinkingLevel())
	rt.agent.SetThinkingLevel(clamped)
	if e, err := rt.sessionMgr.AppendModelChange(m.Provider, m.ID); err == nil {
		eCopy := e
		rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
	}
	return m, nil
}

// CycleModel cycles to the next available model.
func (rt *SessionRuntime) CycleModel() (*ai.Model, ai.ThinkingLevel) {
	rt.mu.Lock()
	avail := rt.registry.AvailableModels(rt.opts.Env)
	rt.mu.Unlock()
	if len(avail) <= 1 {
		return nil, ""
	}
	cur := rt.agent.Model()
	idx := 0
	for i, m := range avail {
		if m.Provider == cur.Provider && m.ID == cur.ID {
			idx = (i + 1) % len(avail)
			break
		}
	}
	next, err := rt.SetModel(avail[idx].Provider, avail[idx].ID)
	if err != nil {
		return nil, ""
	}
	return &next, rt.agent.ThinkingLevel()
}

// GetAvailableModels returns models currently available in the registry.
func (rt *SessionRuntime) GetAvailableModels() []ai.Model {
	rt.mu.Lock()
	env := rt.opts.Env
	rt.mu.Unlock()
	models := rt.registry.AvailableModels(env)
	if models == nil {
		return []ai.Model{}
	}
	return models
}

// SetThinkingLevel sets the active thinking level and records a thinking_level_change entry.
func (rt *SessionRuntime) SetThinkingLevel(lvl ai.ThinkingLevel) {
	clamped := clampThinkingForModel(rt.agent.Model(), lvl)
	rt.agent.SetThinkingLevel(clamped)
	if e, err := rt.sessionMgr.AppendThinkingLevelChange(string(clamped)); err == nil {
		eCopy := e
		rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
	}
}

// GetAvailableThinkingLevels returns supported thinking levels for the active model.
func (rt *SessionRuntime) GetAvailableThinkingLevels() []ai.ThinkingLevel {
	return ai.AvailableThinkingLevels(rt.agent.Model())
}

// CycleThinkingLevel cycles through available thinking levels for the active model.
func (rt *SessionRuntime) CycleThinkingLevel() *ai.ThinkingLevel {
	levels := rt.GetAvailableThinkingLevels()
	if len(levels) <= 1 {
		return nil
	}
	cur := rt.agent.ThinkingLevel()
	idx := 0
	for i, l := range levels {
		if l == cur {
			idx = (i + 1) % len(levels)
			break
		}
	}
	next := levels[idx]
	rt.SetThinkingLevel(next)
	return &next
}

// SetAutoCompactionEnabled toggles automatic context compaction.
func (rt *SessionRuntime) SetAutoCompactionEnabled(enabled bool) {
	rt.mu.Lock()
	rt.compactionSettings.Enabled = enabled
	rt.mu.Unlock()
}

// SetAutoRetryEnabled toggles automatic retry on transient provider errors.
func (rt *SessionRuntime) SetAutoRetryEnabled(enabled bool) {
	rt.mu.Lock()
	rt.retrySettings.Enabled = enabled
	rt.mu.Unlock()
}

// SetSessionName sets the human-readable session title.
func (rt *SessionRuntime) SetSessionName(name string) {
	if e, err := rt.sessionMgr.AppendSessionInfo(name); err == nil {
		eCopy := e
		rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
	}
}

// ExecuteBash runs a user-initiated `!command` / RPC `bash` command and optionally appends it to context.
func (rt *SessionRuntime) ExecuteBash(ctx context.Context, command string, excludeFromContext bool) (BashResult, error) {
	if rt.extRunner != nil {
		if ubRes := rt.extRunner.EmitUserBash(extensions.UserBashEvent{
			Command:            command,
			ExcludeFromContext: excludeFromContext,
			Cwd:                rt.cwd,
		}); ubRes != nil && ubRes.Handled {
			ec := ubRes.ExitCode
			bashRes := BashResult{
				Output:         ubRes.Output,
				ExitCode:       &ec,
				Cancelled:      ubRes.Cancelled,
				Truncated:      ubRes.Truncated,
				FullOutputPath: ubRes.FullOutputPath,
			}
			bashMsg := ai.Message{
				Role:               ai.RoleBashExecution,
				Command:            command,
				Output:             ubRes.Output,
				ExitCode:           &ec,
				Cancelled:          ubRes.Cancelled,
				Truncated:          ubRes.Truncated,
				FullOutputPath:     ubRes.FullOutputPath,
				ExcludeFromContext: excludeFromContext,
				Timestamp:          ai.NowMillis(),
			}
			rt.agent.AppendMessage(bashMsg)
			_, _ = rt.sessionMgr.AppendMessage(bashMsg)
			return bashRes, nil
		}
	}

	bashCtx, cancel := context.WithCancel(ctx)
	rt.mu.Lock()
	rt.cancelBash = cancel
	rt.mu.Unlock()
	defer func() {
		cancel()
		rt.mu.Lock()
		rt.cancelBash = nil
		rt.mu.Unlock()
	}()

	bt := tools.NewBashTool(rt.cwd)
	res, err := bt.Execute(bashCtx, "user_bash", map[string]any{"command": command}, nil, &agent.ToolCallContext{
		Cwd: rt.cwd,
		Env: rt.opts.Env,
	})
	cancelled := bashCtx.Err() != nil || (err != nil && strings.Contains(err.Error(), "Command timed out after"))
	outTxt := ""
	if len(res.Content) > 0 {
		outTxt = res.Content[0].Text
	}
	exitCode := 0
	if sc, ok := res.StructuredContent.(map[string]any); ok {
		switch ec := sc["exit_code"].(type) {
		case int:
			exitCode = ec
		case float64:
			exitCode = int(ec)
		}
	}
	if err != nil {
		if exitCode == 0 {
			exitCode = 1
		}
		if outTxt == "" {
			outTxt = err.Error()
		}
	}
	var fullPath string
	truncated := false
	if det, ok := res.Details.(map[string]any); ok {
		if fp, ok := det["fullOutputPath"].(string); ok && fp != "" {
			fullPath = fp
			truncated = true
		}
	}
	ec := exitCode
	bashRes := BashResult{
		Output:         outTxt,
		ExitCode:       &ec,
		Cancelled:      cancelled,
		Truncated:      truncated,
		FullOutputPath: fullPath,
	}

	bashMsg := ai.Message{
		Role:               ai.RoleBashExecution,
		Command:            command,
		Output:             outTxt,
		ExitCode:           &ec,
		Cancelled:          cancelled,
		Truncated:          truncated,
		FullOutputPath:     fullPath,
		ExcludeFromContext: excludeFromContext,
		Timestamp:          ai.NowMillis(),
	}
	rt.agent.AppendMessage(bashMsg)
	_, _ = rt.sessionMgr.AppendMessage(bashMsg)
	return bashRes, nil
}

// AbortBash cancels an active ExecuteBash command.
func (rt *SessionRuntime) AbortBash() {
	rt.mu.Lock()
	cancel := rt.cancelBash
	rt.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// GetState returns a snapshot matching Pi's RpcSessionState.
func (rt *SessionRuntime) GetState() StateSnapshot {
	rt.mu.Lock()
	compacting := rt.isCompacting
	autoComp := rt.compactionSettings.Enabled
	rt.mu.Unlock()

	m := rt.agent.Model()
	var modelPtr *ai.Model
	if m.ID != "" {
		cp := m
		modelPtr = &cp
	}
	msgs := rt.agent.Messages()
	nonSysCount := 0
	for _, msg := range msgs {
		if msg.Role != ai.RoleSystem {
			nonSysCount++
		}
	}
	return StateSnapshot{
		Model:                 modelPtr,
		ThinkingLevel:         rt.agent.ThinkingLevel(),
		IsStreaming:           rt.IsStreaming(),
		IsCompacting:          compacting,
		SteeringMode:          rt.agent.SteeringMode(),
		FollowUpMode:          rt.agent.FollowUpMode(),
		SessionFile:           rt.sessionMgr.SessionFile(),
		SessionID:             rt.sessionMgr.SessionID(),
		SessionName:           rt.sessionMgr.SessionName(),
		AutoCompactionEnabled: autoComp,
		MessageCount:          nonSysCount,
		PendingMessageCount:   rt.agent.PendingMessageCount(),
		Diagnostics:           rt.Diagnostics(),
	}
}

// GetSessionStats computes message and token/cost statistics across all session entries
// (including usage entries, compaction/branch_summary usage, toolResult usage, and assistant usage,
// matching @earendil-works/pi-coding-agent v1.9.0 AgentSession.getSessionStats).
func (rt *SessionRuntime) GetSessionStats() SessionStats {
	var stats SessionStats
	stats.SessionFile = rt.sessionMgr.SessionFile()
	stats.SessionID = rt.sessionMgr.SessionID()

	addUsage := func(u *ai.Usage) {
		if u == nil {
			return
		}
		stats.Tokens.Input += u.Input
		stats.Tokens.Output += u.Output
		stats.Tokens.CacheRead += u.CacheRead
		stats.Tokens.CacheWrite += u.CacheWrite
		stats.Tokens.Total += compaction.CalculateContextTokens(*u)
		stats.Cost += u.Cost.Total
	}

	entries := rt.sessionMgr.Entries()
	if len(entries) > 0 {
		for _, e := range entries {
			switch e.Type {
			case session.EntryTypeUsage, session.EntryTypeCompaction, session.EntryTypeBranchSummary:
				addUsage(e.Usage)
			case session.EntryTypeMessage:
				if e.Message == nil || e.Message.Role == ai.RoleSystem {
					continue
				}
				m := e.Message
				stats.TotalMessages++
				switch m.Role {
				case ai.RoleUser:
					stats.UserMessages++
				case ai.RoleAssistant:
					stats.AssistantMessages++
					stats.ToolCalls += len(m.ToolCalls())
					addUsage(m.Usage)
				case ai.RoleToolResult:
					stats.ToolResults++
					addUsage(m.Usage)
				}
			}
		}
		return stats
	}

	for _, m := range rt.agent.Messages() {
		if m.Role == ai.RoleSystem {
			continue
		}
		stats.TotalMessages++
		switch m.Role {
		case ai.RoleUser:
			stats.UserMessages++
		case ai.RoleAssistant:
			stats.AssistantMessages++
			stats.ToolCalls += len(m.ToolCalls())
			addUsage(m.Usage)
		case ai.RoleToolResult:
			stats.ToolResults++
			addUsage(m.Usage)
		}
	}
	return stats
}

// GetLastAssistantText returns the text content of the most recent assistant message, or nil.
func (rt *SessionRuntime) GetLastAssistantText() *string {
	m := rt.lastAssistantMessage()
	if m == nil {
		return nil
	}
	txt := m.TextContent()
	return &txt
}

// ForkMessage describes a user message entry eligible for RPC `get_fork_messages`.
type ForkMessage struct {
	EntryID string `json:"entryId"`
	Text    string `json:"text"`
}

// GetForkMessages lists user message entries along the current branch.
func (rt *SessionRuntime) GetForkMessages() []ForkMessage {
	branch := rt.sessionMgr.GetBranch("")
	out := make([]ForkMessage, 0)
	for _, e := range branch {
		if e.Type == session.EntryTypeMessage && e.Message != nil && e.Message.Role == ai.RoleUser {
			out = append(out, ForkMessage{
				EntryID: e.ID,
				Text:    e.Message.TextContent(),
			})
		}
	}
	return out
}

func (rt *SessionRuntime) snapshotToolEnvLocked() map[string]string {
	if len(rt.opts.Env) == 0 {
		return nil
	}
	cp := make(map[string]string, len(rt.opts.Env))
	for k, v := range rt.opts.Env {
		cp[k] = v
	}
	return cp
}

func (rt *SessionRuntime) snapshotToolEnv() map[string]string {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.snapshotToolEnvLocked()
}

func (rt *SessionRuntime) snapshotAuthEnvLocked() map[string]string {
	cp := make(map[string]string, len(rt.authEnv)+len(rt.opts.Env))
	for k, v := range rt.authEnv {
		cp[k] = v
	}
	for k, v := range rt.opts.Env {
		cp[k] = v
	}
	return cp
}

func (rt *SessionRuntime) snapshotAuthEnv() map[string]string {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.snapshotAuthEnvLocked()
}

// RegisterPendingNamespace declares a tool namespace (e.g. "mcp__docs") whose tools are still
// arriving asynchronously. Once ready closes or sends an error, the namespace is settled.
func (rt *SessionRuntime) RegisterPendingNamespace(namespace string, ready <-chan error) {
	namespace = strings.TrimSpace(namespace)
	if namespace == "" || ready == nil {
		return
	}
	rt.mu.Lock()
	if rt.pendingNamespaces == nil {
		rt.pendingNamespaces = make(map[string]<-chan error)
	}
	rt.pendingNamespaces[namespace] = ready
	rt.mu.Unlock()
}

// ClearPendingNamespace removes namespace from the pending-namespace map.
func (rt *SessionRuntime) ClearPendingNamespace(namespace string) {
	rt.mu.Lock()
	delete(rt.pendingNamespaces, strings.TrimSpace(namespace))
	rt.mu.Unlock()
}

// PendingNamespaces returns the sorted list of currently connecting tool namespaces.
func (rt *SessionRuntime) PendingNamespaces() []string {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if len(rt.pendingNamespaces) == 0 {
		return nil
	}
	out := make([]string, 0, len(rt.pendingNamespaces))
	for ns := range rt.pendingNamespaces {
		out = append(out, ns)
	}
	slices.Sort(out)
	return out
}

// WaitPendingNamespace waits until namespace finishes connecting (or ctx expires) and returns
// the runtime's updated callable tools.
func (rt *SessionRuntime) WaitPendingNamespace(ctx context.Context, namespace string) ([]agent.Tool, error) {
	rt.mu.Lock()
	ch := rt.pendingNamespaces[strings.TrimSpace(namespace)]
	rt.mu.Unlock()
	if ch != nil {
		select {
		case err, ok := <-ch:
			if ok && err != nil {
				return nil, err
			}
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.callableToolsLocked(), nil
}

// SetEnv updates a runtime environment variable (e.g. refreshed API key).
func (rt *SessionRuntime) SetEnv(k, v string) {
	rt.mu.Lock()
	if rt.opts.Env == nil {
		rt.opts.Env = make(map[string]string)
	}
	rt.opts.Env[k] = v
	rt.mu.Unlock()
	rt.agent.SetEnv(k, v)
}

// Close aborts any active work, emits session_shutdown to extensions, and shuts down MCP connections cleanly.
func (rt *SessionRuntime) Close() error {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	rt.Abort(ctx)
	rt.AbortBash()
	if rt.extRunner != nil {
		rt.extRunner.EmitSessionShutdown(extensions.SessionShutdownEvent{Reason: "close"})
	}
	if rt.unsubAgent != nil {
		rt.unsubAgent()
	}
	if rt.mcpMgr != nil {
		_ = rt.mcpMgr.Close()
	}
	if rt.registry != nil {
		if rt.sessionMgr != nil {
			rt.registry.CloseSession(rt.sessionMgr.SessionID())
		}
		if rt.opts.Registry == nil {
			_ = rt.registry.Close()
		}
	}
	return nil
}

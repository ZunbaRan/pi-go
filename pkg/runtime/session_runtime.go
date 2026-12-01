package runtime

import (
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
	"pi-go/pkg/ai/deepseek"
	"pi-go/pkg/ai/openai"
	"pi-go/pkg/codemode"
	"pi-go/pkg/compaction"
	"pi-go/pkg/mcp"
	"pi-go/pkg/session"
	"pi-go/pkg/tools"
	"pi-go/pkg/toolsearch"
)

// PromptDisposition describes how Prompt() handled the input.
type PromptDisposition string

const (
	DispositionStarted        PromptDisposition = "started"
	DispositionQueuedSteer    PromptDisposition = "queued_steer"
	DispositionQueuedFollowUp PromptDisposition = "queued_follow_up"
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
	Model                 *ai.Model        `json:"model,omitempty"`
	ThinkingLevel         ai.ThinkingLevel `json:"thinkingLevel"`
	IsStreaming           bool             `json:"isStreaming"`
	IsCompacting          bool             `json:"isCompacting"`
	SteeringMode          agent.QueueMode  `json:"steeringMode"`
	FollowUpMode          agent.QueueMode  `json:"followUpMode"`
	SessionFile           string           `json:"sessionFile,omitempty"`
	SessionID             string           `json:"sessionId"`
	SessionName           string           `json:"sessionName,omitempty"`
	AutoCompactionEnabled bool             `json:"autoCompactionEnabled"`
	MessageCount          int              `json:"messageCount"`
	PendingMessageCount   int              `json:"pendingMessageCount"`
}

// PromptOptions configures a single SessionRuntime.Prompt invocation.
type PromptOptions struct {
	Images            []ai.ContentBlock
	StreamingBehavior string // "" | "steer" | "followUp"
	OnPreflight       func(disposition PromptDisposition)
}

// Options configures a new SessionRuntime.
type Options struct {
	Cwd                 string
	AgentDir            string
	SessionDir          string
	SessionFile         string
	SessionID           string
	SessionName         string
	ContinueRecent      bool
	ForkFrom            string
	NoSession           bool
	Provider            string
	Model               string
	APIKey              string
	ThinkingLevel       ai.ThinkingLevel
	SystemPrompt        string
	HasSystemPromptFlag bool
	AppendSystemPrompts []string
	NoContextFiles      bool
	NoTools             bool
	NoBuiltinTools      bool
	AllowedTools        []string
	ExcludedTools       []string
	NoMCP               bool
	CustomTools         []agent.Tool
	ExtraMCPEntries     []mcp.ServerEntry
	AutoEnableCodemode  *bool
	AutoCompaction      *bool
	CompactionSettings  *compaction.Settings
	AutoRetry           *bool
	RetrySettings       *RetrySettings
	StreamFn            ai.StreamFn
	Registry            *ai.Registry
	Env                 map[string]string
}

// DefaultRegistry returns a fresh Registry with built-in OpenAI-Completions driver and DeepSeek provider registered.
func DefaultRegistry() *ai.Registry {
	reg := ai.NewRegistry()
	reg.RegisterAPIDriver(openai.New())
	deepseek.Register(reg)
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

// SessionRuntime ties together Agent, SessionManager, MCP, Built-in Tools, Codemode, Compaction, and Retry.
type SessionRuntime struct {
	mu sync.Mutex

	opts               Options
	cwd                string
	agentDir           string
	registry           *ai.Registry
	sessionMgr         *session.Manager
	mcpMgr             *mcp.Manager
	agent              *agent.Agent
	unsubAgent         func()
	compactionSettings compaction.Settings
	retrySettings      RetrySettings

	allTools        []agent.Tool
	activeToolNames map[string]bool
	promptOpts      SystemPromptOptions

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
	if opts.Registry != nil {
		reg = opts.Registry.Clone()
	} else {
		reg = DefaultRegistry()
	}
	if agentDir != "" {
		if err := reg.LoadModelsJSON(filepath.Join(agentDir, "models.json")); err != nil {
			return nil, err
		}
	}

	env := make(map[string]string)
	// Load optional <agentDir>/auth.json credentials into env fallback if present
	loadAuthJSONIntoEnv(agentDir, reg, env)
	for k, v := range opts.Env {
		env[k] = v
	}

	userSettings := LoadUserSettings(agentDir, cwd)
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

	rt := &SessionRuntime{
		opts:               opts,
		cwd:                cwd,
		agentDir:           agentDir,
		registry:           reg,
		sessionMgr:         sessMgr,
		compactionSettings: compSettings,
		retrySettings:      retSettings,
		activeToolNames:    make(map[string]bool),
		subscribers:        make(map[int]func(SessionEvent)),
	}
	rt.opts.Env = env

	// Resolve initial model & thinking level (CLI flags -> restored session -> settings.json -> builtin default)
	restoredCtx := sessMgr.BuildContext()
	model, thinking, err := rt.resolveInitialModelAndThinking(opts, restoredCtx, userSettings)
	if err != nil {
		return nil, err
	}

	// Connect MCP servers unless disabled
	var mcpTools []agent.Tool
	if !opts.NoMCP {
		loadedMCP := mcp.LoadConfig(agentDir, cwd, true)
		entries := loadedMCP.Servers
		autoCM := loadedMCP.AutoEnableCodemode
		if len(opts.ExtraMCPEntries) > 0 {
			entries = mergeExtraMCPEntries(entries, opts.ExtraMCPEntries)
		}
		if opts.AutoEnableCodemode != nil {
			autoCM = *opts.AutoEnableCodemode
		}
		if len(entries) > 0 {
			rt.mcpMgr = mcp.NewManager(mcp.Options{
				Entries:            entries,
				Cwd:                cwd,
				Env:                env,
				AutoEnableCodemode: autoCM,
			})
			connectedTools, _ := rt.mcpMgr.ConnectAll(ctx)
			mcpTools = connectedTools
		}
	}

	// Build tool loadout (built-ins + custom + MCP + tool_search + codemode)
	rt.assembleTools(mcpTools)

	// Build system prompt options
	rt.promptOpts = rt.buildPromptOptions()

	// Build initial transcript messages (empty slice on fresh sessions so Prompt() emits & persists
	// the initial structured RoleSystem message in exact Pi v3 JSONL order).
	activeTools := rt.computeActiveToolsLocked()
	initMsgs := restoredCtx.Messages
	if initMsgs == nil {
		initMsgs = []ai.Message{}
	}

	streamFn := opts.StreamFn
	if streamFn == nil {
		// Note: transport-level MaxRetries inside openai.Driver is set to 0 when session-level
		// auto-retry is enabled so auto_retry_start / auto_retry_end events fire faithfully!
		streamFn = func(sCtx context.Context, m ai.Model, tx ai.TranscriptContext, sOpts ai.StreamOptions) *ai.EventStream {
			if opts.APIKey != "" && sOpts.APIKey == "" {
				sOpts.APIKey = opts.APIKey
			}
			return rt.registry.Stream(sCtx, m, tx, sOpts)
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
		Env:             env,
		MaxRetries:      0, // Handled at SessionRuntime level with auto_retry_start/end events
		GetAPIKey: func(_ context.Context, provider string) string {
			rt.mu.Lock()
			curEnv := make(map[string]string, len(rt.opts.Env))
			for k, v := range rt.opts.Env {
				curEnv[k] = v
			}
			explicit := rt.opts.APIKey
			rt.mu.Unlock()
			return rt.registry.ResolveAPIKey(provider, explicit, curEnv)
		},
		MakeToolCallCtx: func(parentCallID string, current agent.AgentContext, curModel ai.Model, curThinking ai.ThinkingLevel) *agent.ToolCallContext {
			rt.mu.Lock()
			callable := slices.Clone(rt.allTools)
			sessID := rt.sessionMgr.SessionID()
			sessFile := rt.sessionMgr.SessionFile()
			rt.mu.Unlock()

			var execNested agent.ExecuteNestedToolFn
			execNested = func(nCtx context.Context, name string, args map[string]any) (agent.ToolCallOutcome, error) {
				callID := fmt.Sprintf("%s/nested_%d", parentCallID, time.Now().UnixNano()%1_000_000)
				tc := ai.ToolCallBlock(callID, name, args)
				nestedCfg := agent.LoopConfig{
					MakeToolCallCtx: func(id string, _ agent.AgentContext, _ ai.Model, _ ai.ThinkingLevel) *agent.ToolCallContext {
						return &agent.ToolCallContext{
							Cwd:         rt.cwd,
							Model:       curModel,
							Thinking:    curThinking,
							SessionID:   sessID,
							SessionFile: sessFile,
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
				Model:       curModel,
				Thinking:    curThinking,
				SessionID:   sessID,
				SessionFile: sessFile,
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

	return rt, nil
}

func loadAuthJSONIntoEnv(agentDir string, reg *ai.Registry, env map[string]string) {
	if agentDir == "" {
		return
	}
	b, err := os.ReadFile(filepath.Join(agentDir, "auth.json"))
	if err != nil {
		return
	}
	var raw map[string]any
	if json.Unmarshal(b, &raw) != nil {
		return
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
		// 3. Case-insensitive / substring fallback within explicitProvider
		for _, m := range rt.registry.AllModels() {
			if strings.EqualFold(m.Provider, explicitProvider) && strings.EqualFold(m.ID, rawSpec) {
				return m, true
			}
		}
		for _, m := range rt.registry.AllModels() {
			if strings.EqualFold(m.Provider, explicitProvider) && strings.Contains(strings.ToLower(m.ID), strings.ToLower(rawSpec)) {
				return m, true
			}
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
	// 3. Case-insensitive / substring fallback across all providers
	for _, m := range rt.registry.AllModels() {
		if strings.EqualFold(m.ID, rawSpec) || strings.EqualFold(m.Provider+"/"+m.ID, rawSpec) {
			return m, true
		}
	}
	for _, m := range rt.registry.AllModels() {
		if strings.Contains(strings.ToLower(m.ID), strings.ToLower(rawSpec)) {
			return m, true
		}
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

func (rt *SessionRuntime) assembleTools(mcpTools []agent.Tool) {
	opts := rt.opts
	var reg []agent.Tool
	active := make(map[string]bool)

	hasAllowlist := len(opts.AllowedTools) > 0
	allowlistFiltersMCP := opts.NoTools || slices.ContainsFunc(opts.AllowedTools, func(p string) bool {
		return strings.HasPrefix(p, "mcp__")
	})

	isExcluded := func(name string) bool {
		return len(opts.ExcludedTools) > 0 && matchesToolFilter(name, opts.ExcludedTools)
	}

	// 1. Built-in coding tools
	if !opts.NoTools && !opts.NoBuiltinTools {
		allBuiltins := tools.AllBuiltinTools(rt.cwd)
		defaultActive := map[string]bool{"read": true, "bash": true, "edit": true, "write": true}
		for _, bt := range allBuiltins {
			if isExcluded(bt.Name) {
				continue
			}
			if hasAllowlist {
				if !matchesToolFilter(bt.Name, opts.AllowedTools) {
					continue
				}
				reg = append(reg, bt)
				active[bt.Name] = true
			} else if defaultActive[bt.Name] {
				reg = append(reg, bt)
				active[bt.Name] = true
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
			reg = append(reg, ct)
			exp := ct.Exposure
			if exp == "" || exp == agent.ExposureDirect || exp == agent.ExposureModelOnly {
				active[ct.Name] = true
			}
		}
	}

	// 3. MCP tools
	hasCodemodeExposure := false
	hasDeferredExposure := false
	for _, mt := range mcpTools {
		if isExcluded(mt.Name) {
			continue
		}
		if allowlistFiltersMCP && (opts.NoTools || (hasAllowlist && !matchesToolFilter(mt.Name, opts.AllowedTools))) {
			continue
		}
		reg = append(reg, mt)
		switch mt.Exposure {
		case "", agent.ExposureDirect, agent.ExposureModelOnly:
			active[mt.Name] = true
		case agent.ExposureCodemode:
			hasCodemodeExposure = true
		case agent.ExposureDeferred:
			hasDeferredExposure = true
		}
	}

	// 4. Codemode (QuickJS-WASI sandbox)
	enableCM := false
	if opts.AutoEnableCodemode != nil {
		enableCM = *opts.AutoEnableCodemode
	} else if rt.mcpMgr != nil && rt.mcpMgr.ShouldAutoEnableCodemode() {
		enableCM = true
	} else if hasCodemodeExposure {
		enableCM = true
	}
	if hasAllowlist && matchesToolFilter(codemode.ToolName, opts.AllowedTools) {
		enableCM = true
	}
	if opts.NoTools || isExcluded(codemode.ToolName) {
		enableCM = false
	}
	if enableCM {
		listedSnapshot := slices.Clone(reg)
		cmTool := codemode.NewTool(codemode.ToolOptions{
			ReadStore: func() map[string]any {
				return codemode.ReadStore(rt.sessionMgr.GetBranch(""))
			},
			WriteStore: func(writes codemode.SandboxStoreWrites) {
				if e, err := rt.sessionMgr.AppendCustomEntry(codemode.StoreEntryType, writes); err == nil {
					eCopy := e
					rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
				}
			},
			GetListedTools: func() []agent.Tool { return listedSnapshot },
		})
		reg = append(reg, cmTool)
		active[cmTool.Name] = true
	}

	// 5. BM25 tool_search (when deferred tools exist, or explicitly allowed)
	enableSearch := hasDeferredExposure || (hasAllowlist && matchesToolFilter(toolsearch.ToolName, opts.AllowedTools))
	if opts.NoTools || isExcluded(toolsearch.ToolName) {
		enableSearch = false
	}
	if enableSearch {
		tsTool := toolsearch.NewTool(toolsearch.RegistryAccess{
			GetAllTools: func() []agent.Tool {
				rt.mu.Lock()
				defer rt.mu.Unlock()
				return slices.Clone(rt.allTools)
			},
			GetActiveNames: func() []string {
				rt.mu.Lock()
				defer rt.mu.Unlock()
				names := make([]string, 0, len(rt.activeToolNames))
				for n := range rt.activeToolNames {
					names = append(names, n)
				}
				return names
			},
			ActivateTools: func(names []string) {
				rt.mu.Lock()
				for _, n := range names {
					rt.activeToolNames[n] = true
				}
				updated := rt.computeActiveToolsLocked()
				ag := rt.agent
				rt.mu.Unlock()
				if ag != nil {
					ag.SetTools(updated)
				}
			},
		})
		reg = append(reg, tsTool)
		active[tsTool.Name] = true
	}

	rt.allTools = reg
	rt.activeToolNames = active
}

func (rt *SessionRuntime) computeActiveToolsLocked() []agent.Tool {
	var out []agent.Tool
	for _, tl := range rt.allTools {
		if rt.activeToolNames[tl.Name] {
			out = append(out, tl)
		}
	}
	return out
}

func (rt *SessionRuntime) buildPromptOptions() SystemPromptOptions {
	opts := rt.opts
	sysMD, appendMD := DiscoverSystemPromptFiles(rt.cwd, rt.agentDir)

	var forcePrompt *string
	customPrompt := ""
	if opts.HasSystemPromptFlag {
		resolved := ResolvePromptInput(opts.SystemPrompt, rt.cwd)
		if resolved == "" {
			empty := ""
			forcePrompt = &empty
		} else {
			customPrompt = resolved
		}
	} else if sysMD != "" {
		customPrompt = sysMD
	}

	var appendParts []string
	if appendMD != "" {
		appendParts = append(appendParts, appendMD)
	}
	for _, a := range opts.AppendSystemPrompts {
		if r := strings.TrimSpace(ResolvePromptInput(a, rt.cwd)); r != "" {
			appendParts = append(appendParts, r)
		}
	}

	var ctxFiles []ContextFile
	if !opts.NoContextFiles {
		ctxFiles = LoadProjectContextFiles(rt.cwd, rt.agentDir)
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

	// Include MCP server instructions as prompt guidelines when MCP tools are present
	var extraGuidelines []string
	seenNS := make(map[string]bool)
	for _, tl := range rt.allTools {
		if tl.Namespace != nil && tl.Namespace.Instructions != "" && !seenNS[tl.Namespace.Name] {
			seenNS[tl.Namespace.Name] = true
			extraGuidelines = append(extraGuidelines, fmt.Sprintf("MCP server %s instructions: %s", tl.Namespace.Name, tl.Namespace.Instructions))
		}
	}

	return SystemPromptOptions{
		CustomPrompt:       customPrompt,
		ForceSystemPrompt:  forcePrompt,
		SelectedTools:      selected,
		ToolSnippets:       snippets,
		ToolGuidelines:     guidelines,
		PromptGuidelines:   extraGuidelines,
		AppendSystemPrompt: strings.Join(appendParts, "\n\n"),
		Cwd:                rt.cwd,
		ContextFiles:       ctxFiles,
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
	if ev.Type == agent.EventMessageStart && ev.Message != nil && ev.Message.Role == ai.RoleUser {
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

	evCopy := ev
	rt.emit(SessionEvent{
		Type:       string(ev.Type),
		AgentEvent: &evCopy,
		WillRetry:  willRetry,
	})

	// Persist completed messages to JSONL SessionManager
	if ev.Type == agent.EventMessageEnd && ev.Message != nil {
		msg := *ev.Message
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

// Agent returns the underlying *agent.Agent.
func (rt *SessionRuntime) Agent() *agent.Agent { return rt.agent }

// SessionManager returns the underlying *session.Manager.
func (rt *SessionRuntime) SessionManager() *session.Manager { return rt.sessionMgr }

// Registry returns the underlying *ai.Registry.
func (rt *SessionRuntime) Registry() *ai.Registry { return rt.registry }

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

// Prompt sends a user prompt (or queues it when StreamingBehavior is set while streaming).
func (rt *SessionRuntime) Prompt(ctx context.Context, text string, opts PromptOptions) (PromptDisposition, error) {
	rt.mu.Lock()
	if rt.isRunning || rt.agent.IsStreaming() {
		behavior := opts.StreamingBehavior
		rt.mu.Unlock()
		switch behavior {
		case "steer":
			rt.Steer(text, opts.Images)
			if opts.OnPreflight != nil {
				opts.OnPreflight(DispositionQueuedSteer)
			}
			return DispositionQueuedSteer, nil
		case "followUp":
			rt.FollowUp(text, opts.Images)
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

	aborted := false
	defer func() {
		cancelOuter()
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
	}()

	userMsg := makeUserMessage(text, opts.Images)
	var prompts []ai.Message
	if !hasSystemMessage(rt.agent.Messages()) {
		sysMsg := CreateStructuredSystemMessage(rt.promptOpts, nil)
		prompts = []ai.Message{sysMsg, userMsg}
	} else {
		prompts = []ai.Message{userMsg}
	}
	_, err := rt.agent.Prompt(outerCtx, prompts...)
	if err != nil {
		if outerCtx.Err() != nil || rt.abortRequested.Load() {
			aborted = true
		}
		return DispositionStarted, err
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

		// 1. Context overflow recovery: auto-compact once and Continue!
		rt.mu.Lock()
		compCfg := rt.compactionSettings
		retryCfg := rt.retrySettings
		curModel := rt.agent.Model()
		rt.mu.Unlock()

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
				return DispositionStarted, nil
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

		// 3. Post-turn threshold auto-compaction check
		if lastAsst.StopReason != ai.StopError && compCfg.Enabled {
			proj := rt.sessionMgr.BuildProjection()
			branch := rt.sessionMgr.GetBranch("")
			est := compaction.EstimateProjectedContextTokens(proj, branch)
			if compaction.ShouldCompact(est.Tokens, curModel.ContextWindow, compCfg) {
				_, _ = rt.runCompactionInternal(outerCtx, "threshold", "", false)
			}
		}
		break
	}

	return DispositionStarted, nil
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

// Steer queues a steering message into the active run.
func (rt *SessionRuntime) Steer(text string, images []ai.ContentBlock) string {
	msg := makeUserMessage(text, images)
	rt.mu.Lock()
	rt.steeringTexts = append(rt.steeringTexts, text)
	st := slices.Clone(rt.steeringTexts)
	fu := slices.Clone(rt.followUpTexts)
	rt.mu.Unlock()
	rt.agent.Steer(msg)
	rt.emit(SessionEvent{Type: string(EventQueueUpdate), Steering: st, FollowUp: fu})
	return "queued"
}

// FollowUp queues a follow-up message into the active run.
func (rt *SessionRuntime) FollowUp(text string, images []ai.ContentBlock) string {
	msg := makeUserMessage(text, images)
	rt.mu.Lock()
	rt.followUpTexts = append(rt.followUpTexts, text)
	st := slices.Clone(rt.steeringTexts)
	fu := slices.Clone(rt.followUpTexts)
	rt.mu.Unlock()
	rt.agent.FollowUp(msg)
	rt.emit(SessionEvent{Type: string(EventQueueUpdate), Steering: st, FollowUp: fu})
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
	envCopy := make(map[string]string, len(rt.opts.Env))
	for k, v := range rt.opts.Env {
		envCopy[k] = v
	}
	explicitKey := rt.opts.APIKey
	rt.mu.Unlock()

	rt.emit(SessionEvent{Type: string(EventCompactionStart), Reason: reason})

	defer func() {
		rt.mu.Lock()
		rt.isCompacting = false
		rt.mu.Unlock()
	}()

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

	res, err := compaction.Compact(ctx, prep, compaction.Options{
		Model:              curModel,
		StreamFn:           streamFn,
		APIKey:             rt.registry.ResolveAPIKey(curModel.Provider, explicitKey, envCopy),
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

	entry, err := rt.sessionMgr.AppendCompaction(res.Summary, res.FirstKeptEntryID, res.TokensBefore, res.Details, false, res.Usage)
	if err == nil {
		eCopy := entry
		rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
	}
	proj := rt.sessionMgr.BuildProjection()
	res.EstimatedTokensAfter = compaction.EstimateProjectedContextTokens(proj, rt.sessionMgr.GetBranch("")).Tokens
	rt.agent.ReplaceMessages(proj.Messages)

	rt.emit(SessionEvent{
		Type:             string(EventCompactionEnd),
		Reason:           reason,
		CompactionResult: res,
		Aborted:          false,
		WillRetry:        willRetry,
	})
	return res, nil
}

// NewSession starts a fresh session (aborting any active run first).
func (rt *SessionRuntime) NewSession(ctx context.Context, parentSession string) error {
	rt.Abort(ctx)
	var nsOpts *session.NewSessionOptions
	if parentSession != "" {
		nsOpts = &session.NewSessionOptions{ParentSession: parentSession}
	}
	rt.sessionMgr.NewSession(nsOpts)
	rt.resetAgentTranscript()
	return nil
}

// SwitchSession switches to an existing session JSONL file on disk.
func (rt *SessionRuntime) SwitchSession(ctx context.Context, sessionPath string) error {
	rt.Abort(ctx)
	if err := rt.sessionMgr.SetSessionFile(sessionPath); err != nil {
		return err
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
	return nil
}

// Fork creates a branched session from entryID (returning the selected user message text when applicable).
func (rt *SessionRuntime) Fork(ctx context.Context, entryID string, atLeaf bool) (string, error) {
	rt.Abort(ctx)
	target, ok := rt.sessionMgr.GetEntry(entryID)
	if !ok {
		return "", fmt.Errorf("entry not found: %s", entryID)
	}
	selectedText := ""
	branchLeaf := entryID
	if !atLeaf && target.Type == session.EntryTypeMessage && target.Message != nil && target.Message.Role == ai.RoleUser {
		selectedText = target.Message.TextContent()
		if target.ParentID != nil {
			branchLeaf = *target.ParentID
		} else {
			rt.sessionMgr.NewSession(&session.NewSessionOptions{ParentSession: rt.sessionMgr.SessionFile()})
			rt.resetAgentTranscript()
			return selectedText, nil
		}
	}
	if _, err := rt.sessionMgr.CreateBranchedSession(branchLeaf); err != nil {
		return "", err
	}
	restored := rt.sessionMgr.BuildContext()
	if len(restored.Messages) > 0 {
		rt.agent.ReplaceMessages(restored.Messages)
	} else {
		rt.resetAgentTranscript()
	}
	return selectedText, nil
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
	res, err := bt.Execute(bashCtx, "user_bash", map[string]any{"command": command}, nil, nil)
	cancelled := bashCtx.Err() != nil
	outTxt := ""
	if len(res.Content) > 0 {
		outTxt = res.Content[0].Text
	}
	exitCode := 0
	if err != nil {
		exitCode = 1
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
	}
}

// GetSessionStats computes message and token/cost statistics across the active transcript.
func (rt *SessionRuntime) GetSessionStats() SessionStats {
	msgs := rt.agent.Messages()
	var stats SessionStats
	stats.SessionFile = rt.sessionMgr.SessionFile()
	stats.SessionID = rt.sessionMgr.SessionID()
	for _, m := range msgs {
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
			if m.Usage != nil {
				stats.Tokens.Input += m.Usage.Input
				stats.Tokens.Output += m.Usage.Output
				stats.Tokens.CacheRead += m.Usage.CacheRead
				stats.Tokens.CacheWrite += m.Usage.CacheWrite
				stats.Tokens.Total += compaction.CalculateContextTokens(*m.Usage)
				stats.Cost += m.Usage.Cost.Total
			}
		case ai.RoleToolResult:
			stats.ToolResults++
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

// Close aborts any active work and shuts down MCP connections cleanly.
func (rt *SessionRuntime) Close() error {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	rt.Abort(ctx)
	rt.AbortBash()
	if rt.unsubAgent != nil {
		rt.unsubAgent()
	}
	if rt.mcpMgr != nil {
		_ = rt.mcpMgr.Close()
	}
	return nil
}

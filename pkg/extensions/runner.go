package extensions

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"slices"
	"strings"
	"sync"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/compaction"
	"pi-go/pkg/session"
	"pi-go/pkg/skills"
)

// CoreActions binds SessionRuntime actions into the ExtensionRunner.
type CoreActions struct {
	SendMessage      func(msg CustomMessage, opts *SendMessageOptions)
	SendUserMessage  func(content any, opts *SendUserMessageOptions)
	AppendEntry      func(customType string, data any)
	AppendUsage      func(record UsageRecord)
	SetSessionName   func(name string)
	GetSessionName   func() string
	SetLabel         func(entryID, label string)
	GetActiveTools   func() []string
	GetAllTools      func() []ToolInfo
	SetActiveTools   func(toolNames []string)
	RefreshTools     func()
	GetCommands      func() []SlashCommandInfo
	SetModel         func(provider, modelID string) (bool, error)
	GetThinkingLevel func() ai.ThinkingLevel
	SetThinkingLevel func(level ai.ThinkingLevel)

	// Context inspection & control
	GetCwd             func() string
	GetSessionManager  func() *session.Manager
	GetModelRegistry   func() *ai.Registry
	GetModel           func() *ai.Model
	IsIdle             func() bool
	Abort              func()
	HasPendingMessages func() bool
	Shutdown           func()
	GetContextUsage    func() *ContextUsage
	Compact            func(customInstructions string, onComplete func(*compaction.Result), onError func(error))
	GetSystemPrompt    func() string
	ExecuteTool        func(ctx context.Context, callerToolCallID, name string, args map[string]any, onUpdate agent.ToolUpdateCallback) (agent.ToolResult, error)
	GetCallableTools   func() []agent.Tool

	// Dynamic Provider / VirtualModel / MCP actions
	RegisterProvider       func(p ai.Provider)
	UnregisterProvider     func(id string)
	RegisterVirtualModel   func(def ai.VirtualModelDefinition)
	UnregisterVirtualModel func(provider, id string)
	OnMCPServersChanged    func()
}

// CommandActions binds session-switching slash-command actions into the ExtensionRunner.
type CommandActions struct {
	WaitForIdle   func(ctx context.Context) error
	NewSession    func(ctx context.Context, parentSession string) (bool, error)
	Fork          func(ctx context.Context, entryID string) (bool, error)
	NavigateTree  func(ctx context.Context, targetID string, opts NavigateTreeOptions) (bool, error)
	SwitchSession func(ctx context.Context, sessionPath string) (bool, error)
	Reload        func(ctx context.Context) error
}

// LoadedExtension holds the registrations collected from executing an InlineExtension Factory.
type LoadedExtension struct {
	Name        string
	Path        string
	Replaceable bool
	Builtin     bool
	SourceInfo  skills.SourceInfo

	mu       sync.RWMutex
	tools    []ToolDefinition
	commands map[string]CommandDefinition
	cmdOrder []string
	flags    map[string]FlagDefinition

	onSessionStart         []func(Context, SessionStartEvent) error
	onSessionBeforeSwitch  []func(Context, SessionBeforeSwitchEvent) (*SessionBeforeSwitchResult, error)
	onSessionSwitch        []func(Context, SessionSwitchEvent) error
	onSessionBeforeFork    []func(Context, SessionBeforeForkEvent) (*SessionBeforeForkResult, error)
	onSessionFork          []func(Context, SessionForkEvent) error
	onSessionBeforeCompact []func(Context, SessionBeforeCompactEvent) (*SessionBeforeCompactResult, error)
	onSessionCompact       []func(Context, SessionCompactEvent) error
	onSessionBeforeTree    []func(Context, SessionBeforeTreeEvent) (*SessionBeforeTreeResult, error)
	onSessionTree          []func(Context, SessionTreeEvent) error
	onSessionShutdown      []func(Context, SessionShutdownEvent) error
	onResourcesDiscover    []func(Context, ResourcesDiscoverEvent) (*ResourcesDiscoverResult, error)
	onInput                []func(Context, InputEvent) (*InputEventResult, error)
	onBeforeAgentStart     []func(Context, BeforeAgentStartEvent) (*BeforeAgentStartResult, error)
	onAgentStart           []func(Context, AgentStartEvent) error
	onTurnStart            []func(Context, TurnStartEvent) error
	onContext              []func(Context, ContextEvent) ([]ai.Message, error)
	onBeforeProviderReq    []func(Context, any) (any, error)
	onMessageStart         []func(Context, MessageEvent) error
	onMessageUpdate        []func(Context, MessageUpdateEvent) error
	onMessageEnd           []func(Context, MessageEvent) (*ai.Message, error)
	onToolCall             []func(Context, ToolCallEvent) (*ToolCallResult, error)
	onToolExecStart        []func(Context, ToolExecutionEvent) error
	onToolExecUpdate       []func(Context, ToolExecutionEvent) error
	onToolExecEnd          []func(Context, ToolExecutionEvent) error
	onToolResult           []func(Context, ToolResultEvent) (*ToolResultPatch, error)
	onTurnEnd              []func(Context, TurnEndEvent) (*BoundaryResult, error)
	onAgentBeforeSettle    []func(Context, AgentBeforeSettleEvent) (*BoundaryResult, error)
	onAgentEnd             []func(Context, AgentEndEvent) error
	onAgentSettled         []func(Context, AgentSettledEvent) error
	onUserBash             []func(Context, UserBashEvent) (*UserBashResult, error)
	onMCPServersChange     []func(Context) error
}

// Runner manages loaded extensions, dispatches lifecycle hooks, and wraps tool executions.
type Runner struct {
	mu             sync.RWMutex
	extensions     []*LoadedExtension
	events         *EventBus
	flagValues     map[string]any
	mcpServers     map[string]MCPServerRegistration
	mcpServerOrder []string

	pendingProviders     []ai.Provider
	pendingVirtualModels []ai.VirtualModelDefinition

	core           CoreActions
	bound          bool
	cmdActions     CommandActions
	ui             UIContext
	mode           Mode
	errorListeners []func(ExtensionError)
}

// NewRunner instantiates a Runner, executes all inline extension factories, and omits
// replaceable built-in extensions whose tools/commands/flags are overridden by user extensions.
func NewRunner(defs []InlineExtension, bus *EventBus) (*Runner, []skills.Diagnostic) {
	if bus == nil {
		bus = NewEventBus()
	}
	r := &Runner{
		events:     bus,
		flagValues: make(map[string]any),
		mcpServers: make(map[string]MCPServerRegistration),
		ui:         noopUIContext{},
		mode:       ModeSDK,
	}

	var loaded []*LoadedExtension
	var diags []skills.Diagnostic

	for i, def := range defs {
		if def.Factory == nil {
			continue
		}
		extPath := def.Path
		if extPath == "" {
			if def.Builtin && def.Name != "" {
				extPath = skills.BuiltinPathPrefix + def.Name
			} else if def.Name != "" {
				extPath = "<inline:" + def.Name + ">"
			} else {
				extPath = fmt.Sprintf("<inline:%d>", i+1)
			}
		}
		src := "inline"
		if def.Builtin {
			src = "builtin"
		}
		ext := &LoadedExtension{
			Name:        def.Name,
			Path:        extPath,
			Replaceable: def.Replaceable,
			Builtin:     def.Builtin,
			SourceInfo:  skills.CreateSyntheticSourceInfo(extPath, src, skills.ScopeTemporary, ""),
			commands:    make(map[string]CommandDefinition),
			flags:       make(map[string]FlagDefinition),
		}
		api := &extAPI{runner: r, ext: ext}
		if err := def.Factory(api); err != nil {
			diags = append(diags, skills.Diagnostic{
				Type:    "error",
				Message: err.Error(),
				Path:    extPath,
			})
			continue
		}
		loaded = append(loaded, ext)
	}

	kept, replaceWarnings := omitReplacedExtensions(loaded)
	diags = append(diags, replaceWarnings...)
	r.extensions = kept

	// Populate default flag values for kept extensions
	for _, ext := range kept {
		ext.mu.RLock()
		for name, fl := range ext.flags {
			if fl.Default != nil {
				if _, exists := r.flagValues[name]; !exists {
					r.flagValues[name] = fl.Default
				}
			}
		}
		ext.mu.RUnlock()
	}

	return r, diags
}

func omitReplacedExtensions(exts []*LoadedExtension) ([]*LoadedExtension, []skills.Diagnostic) {
	namesOf := func(e *LoadedExtension) []string {
		e.mu.RLock()
		defer e.mu.RUnlock()
		var out []string
		for _, t := range e.tools {
			out = append(out, "tool:"+t.Name)
		}
		for c := range e.commands {
			out = append(out, "command:"+c)
		}
		for f := range e.flags {
			out = append(out, "flag:"+f)
		}
		return out
	}

	taken := make(map[string]*LoadedExtension)
	for _, e := range exts {
		if e.Replaceable {
			continue
		}
		for _, n := range namesOf(e) {
			if _, exists := taken[n]; !exists {
				taken[n] = e
			}
		}
	}

	var kept []*LoadedExtension
	var diags []skills.Diagnostic
	for _, e := range exts {
		if !e.Replaceable {
			kept = append(kept, e)
			continue
		}
		var winner *LoadedExtension
		var collided string
		for _, n := range namesOf(e) {
			if w, ok := taken[n]; ok {
				winner = w
				collided = n
				break
			}
		}
		if winner == nil {
			kept = append(kept, e)
			continue
		}
		diags = append(diags, skills.Diagnostic{
			Type:    "warning",
			Path:    e.Path,
			Message: fmt.Sprintf("Extension %s registers %s, replacing %s", winner.Path, collided, e.Path),
		})
	}
	return kept, diags
}

// BindCore wires SessionRuntime callbacks into the Runner and flushes any providers/virtual models
// registered during factory initialization.
func (r *Runner) BindCore(core CoreActions) {
	r.mu.Lock()
	r.core = core
	r.bound = true
	provs := append([]ai.Provider(nil), r.pendingProviders...)
	r.pendingProviders = nil
	vms := append([]ai.VirtualModelDefinition(nil), r.pendingVirtualModels...)
	r.pendingVirtualModels = nil
	r.mu.Unlock()

	if core.RegisterProvider != nil {
		for _, p := range provs {
			core.RegisterProvider(p)
		}
	}
	if core.RegisterVirtualModel != nil {
		for _, vm := range vms {
			core.RegisterVirtualModel(vm)
		}
	}
}

// BindCommandActions wires slash-command session-navigation actions.
func (r *Runner) BindCommandActions(actions CommandActions) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.cmdActions = actions
}

// SetUIContext attaches a host UIContext and mode (e.g. RPC extension_ui_request bridge).
func (r *Runner) SetUIContext(ui UIContext, mode Mode) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if ui == nil {
		r.ui = noopUIContext{}
	} else {
		r.ui = ui
	}
	if mode != "" {
		r.mode = mode
	}
}

// OnError registers a listener for runtime extension errors and returns an unsubscribe closure.
func (r *Runner) OnError(fn func(ExtensionError)) func() {
	r.mu.Lock()
	r.errorListeners = append(r.errorListeners, fn)
	idx := len(r.errorListeners) - 1
	r.mu.Unlock()
	return func() {
		r.mu.Lock()
		defer r.mu.Unlock()
		if idx >= 0 && idx < len(r.errorListeners) {
			r.errorListeners[idx] = nil
		}
	}
}

// EmitError broadcasts an ExtensionError to all registered listeners.
func (r *Runner) EmitError(err ExtensionError) {
	r.mu.RLock()
	listeners := slices.Clone(r.errorListeners)
	r.mu.RUnlock()
	for _, l := range listeners {
		if l != nil {
			l(err)
		}
	}
}

// Events returns the Runner's shared EventBus.
func (r *Runner) Events() *EventBus { return r.events }

// SetFlagValue sets a runtime/CLI flag value visible via pi.GetFlag().
func (r *Runner) SetFlagValue(name string, val any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.flagValues[name] = val
}

// GetFlags returns all registered flag definitions across loaded extensions.
func (r *Runner) GetFlags() map[string]FlagDefinition {
	r.mu.RLock()
	exts := append([]*LoadedExtension(nil), r.extensions...)
	r.mu.RUnlock()

	out := make(map[string]FlagDefinition)
	for _, ext := range exts {
		ext.mu.RLock()
		for k, v := range ext.flags {
			if _, exists := out[k]; !exists {
				out[k] = v
			}
		}
		ext.mu.RUnlock()
	}
	return out
}

// RegisteredMCPServers returns MCP servers registered dynamically via pi.RegisterMCPServer().
func (r *Runner) RegisteredMCPServers() map[string]MCPServerRegistration {
	r.mu.RLock()
	defer r.mu.RUnlock()
	cp := make(map[string]MCPServerRegistration, len(r.mcpServers))
	for k, v := range r.mcpServers {
		cp[k] = v
	}
	return cp
}

// RegisteredTools returns all tools registered by extensions (later registrations on the same
// extension overwrite its own tool; across extensions, first registration per name wins unless refreshed).
func (r *Runner) RegisteredTools() []RegisteredTool {
	r.mu.RLock()
	exts := append([]*LoadedExtension(nil), r.extensions...)
	r.mu.RUnlock()

	seen := make(map[string]bool)
	var out []RegisteredTool
	for _, ext := range exts {
		ext.mu.RLock()
		for _, td := range ext.tools {
			if seen[td.Name] {
				continue
			}
			seen[td.Name] = true
			out = append(out, RegisteredTool{
				Definition: td,
				SourceInfo: ext.SourceInfo,
			})
		}
		ext.mu.RUnlock()
	}
	return out
}

// RegisteredCommands returns all resolved slash commands registered by extensions.
func (r *Runner) RegisteredCommands() []ResolvedCommand {
	r.mu.RLock()
	exts := append([]*LoadedExtension(nil), r.extensions...)
	r.mu.RUnlock()

	seen := make(map[string]bool)
	var out []ResolvedCommand
	for _, ext := range exts {
		ext.mu.RLock()
		for _, name := range ext.cmdOrder {
			if seen[name] {
				continue
			}
			cmd, ok := ext.commands[name]
			if !ok {
				continue
			}
			seen[name] = true
			out = append(out, ResolvedCommand{
				Name:           name,
				InvocationName: name,
				Description:    cmd.Description,
				ArgumentHint:   cmd.ArgumentHint,
				SourceInfo:     ext.SourceInfo,
				Handler:        cmd.Handler,
			})
		}
		ext.mu.RUnlock()
	}
	return out
}

// GetCommand looks up a registered extension slash command by name (without leading "/").
func (r *Runner) GetCommand(name string) (ResolvedCommand, bool) {
	for _, cmd := range r.RegisteredCommands() {
		if cmd.InvocationName == name {
			return cmd, true
		}
	}
	return ResolvedCommand{}, false
}

// HasToolCallOrResultHooks reports whether any loaded extension intercepts tool_call or tool_result.
func (r *Runner) HasToolCallOrResultHooks() bool {
	r.mu.RLock()
	exts := append([]*LoadedExtension(nil), r.extensions...)
	r.mu.RUnlock()
	for _, ext := range exts {
		ext.mu.RLock()
		has := len(ext.onToolCall) > 0 || len(ext.onToolResult) > 0
		ext.mu.RUnlock()
		if has {
			return true
		}
	}
	return false
}

// WrapTool adapts a ToolDefinition (supporting ExecuteWithContext) into a standard agent.Tool.
// Note: tool_call and tool_result hooks are invoked centrally in the Agent BeforeToolCall / AfterToolCall pipeline
// so built-in, custom, MCP, extension, and nested codemode calls all pass through hooks exactly once.
func (r *Runner) WrapTool(def ToolDefinition) agent.Tool {
	base := def.Tool
	execWithCtx := def.ExecuteWithContext
	if execWithCtx == nil {
		return base
	}
	wrapped := base
	wrapped.Execute = func(ctx context.Context, toolCallID string, params map[string]any, onUpdate agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
		tctx := r.CreateToolContext(toolCallID, callCtx)
		return execWithCtx(ctx, toolCallID, params, onUpdate, tctx)
	}
	return wrapped
}

// CreateContext builds a live Context backed by the bound SessionRuntime.
func (r *Runner) CreateContext() Context {
	return &extContext{runner: r}
}

// CreateToolContext builds a live ToolContext for toolCallID.
func (r *Runner) CreateToolContext(toolCallID string, callCtx *agent.ToolCallContext) ToolContext {
	return &extToolContext{
		extContext: extContext{runner: r},
		toolCallID: toolCallID,
		callCtx:    callCtx,
	}
}

// CreateCommandContext builds a live CommandContext for slash-command execution.
func (r *Runner) CreateCommandContext() CommandContext {
	return &extCommandContext{extContext: extContext{runner: r}}
}

// --- Event Dispatchers ---

func (r *Runner) snapshotExtensions() []*LoadedExtension {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return append([]*LoadedExtension(nil), r.extensions...)
}

func (r *Runner) reportErr(extPath, event string, err error) {
	if err == nil {
		return
	}
	r.EmitError(ExtensionError{
		ExtensionPath: extPath,
		Event:         event,
		Error:         err.Error(),
	})
}

func (r *Runner) EmitSessionStart(ev SessionStartEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionStart)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "session_start", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitSessionBeforeSwitch(ev SessionBeforeSwitchEvent) *SessionBeforeSwitchResult {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionBeforeSwitch)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, ev)
			r.reportErr(ext.Path, "session_before_switch", err)
			if res != nil && res.Cancel {
				return res
			}
		}
	}
	return nil
}

func (r *Runner) EmitSessionSwitch(ev SessionSwitchEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionSwitch)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "session_switch", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitSessionBeforeFork(ev SessionBeforeForkEvent) *SessionBeforeForkResult {
	ctx := r.CreateContext()
	var merged SessionBeforeForkResult
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionBeforeFork)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, ev)
			r.reportErr(ext.Path, "session_before_fork", err)
			if res != nil {
				if res.Cancel {
					return res
				}
				if res.SkipConversationRestore {
					merged.SkipConversationRestore = true
				}
			}
		}
	}
	if merged.SkipConversationRestore {
		return &merged
	}
	return nil
}

func (r *Runner) EmitSessionFork(ev SessionForkEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionFork)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "session_fork", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitSessionBeforeCompact(ev SessionBeforeCompactEvent) *SessionBeforeCompactResult {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionBeforeCompact)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, ev)
			r.reportErr(ext.Path, "session_before_compact", err)
			if res != nil && (res.Cancel || res.Compaction != nil) {
				return res
			}
		}
	}
	return nil
}

func (r *Runner) EmitSessionCompact(ev SessionCompactEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionCompact)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "session_compact", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitSessionBeforeTree(ev SessionBeforeTreeEvent) *SessionBeforeTreeResult {
	ctx := r.CreateContext()
	var merged *SessionBeforeTreeResult
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionBeforeTree)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, ev)
			r.reportErr(ext.Path, "session_before_tree", err)
			if res != nil {
				if res.Cancel {
					return res
				}
				if merged == nil {
					merged = &SessionBeforeTreeResult{}
				}
				if res.Summary != nil {
					merged.Summary = res.Summary
				}
				if res.CustomInstructions != nil {
					merged.CustomInstructions = res.CustomInstructions
				}
				if res.ReplaceInstructions != nil {
					merged.ReplaceInstructions = res.ReplaceInstructions
				}
				if res.Label != nil {
					merged.Label = res.Label
				}
			}
		}
	}
	return merged
}

func (r *Runner) EmitSessionTree(ev SessionTreeEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionTree)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "session_tree", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitSessionShutdown(ev SessionShutdownEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onSessionShutdown)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "session_shutdown", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitResourcesDiscover(ev ResourcesDiscoverEvent) ResourcesDiscoverResult {
	ctx := r.CreateContext()
	var combined ResourcesDiscoverResult
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onResourcesDiscover)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, ev)
			r.reportErr(ext.Path, "resources_discover", err)
			if res != nil {
				combined.SkillPaths = append(combined.SkillPaths, res.SkillPaths...)
				combined.PromptPaths = append(combined.PromptPaths, res.PromptPaths...)
			}
		}
	}
	return combined
}

func (r *Runner) EmitInput(ev InputEvent) InputEventResult {
	ctx := r.CreateContext()
	curText := ev.Text
	curImages := ev.Images
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onInput)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, InputEvent{
				Text:              curText,
				Images:            curImages,
				Source:            ev.Source,
				StreamingBehavior: ev.StreamingBehavior,
			})
			r.reportErr(ext.Path, "input", err)
			if res == nil || res.Action == "" || res.Action == "continue" {
				continue
			}
			if res.Action == "handled" {
				return InputEventResult{Action: "handled"}
			}
			if res.Action == "transform" {
				curText = res.Text
				if res.Images != nil {
					curImages = res.Images
				}
			}
		}
	}
	return InputEventResult{
		Action: "continue",
		Text:   curText,
		Images: curImages,
	}
}

func (r *Runner) EmitBeforeAgentStart(prompt string, images []ai.ContentBlock, currentSysPrompt string, draft *SystemPromptDraft) ([]CustomMessage, *SystemPromptDraft) {
	ctx := r.CreateContext()
	var injected []CustomMessage
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onBeforeAgentStart)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, BeforeAgentStartEvent{
				Prompt:              prompt,
				Images:              images,
				SystemPrompt:        currentSysPrompt,
				SystemPromptOptions: draft,
			})
			r.reportErr(ext.Path, "before_agent_start", err)
			if res == nil {
				continue
			}
			if res.Message != nil {
				injected = append(injected, *res.Message)
			}
			if res.SystemPromptOptions != nil {
				draft = res.SystemPromptOptions
			}
			if res.SystemPrompt != nil && draft != nil {
				s := *res.SystemPrompt
				draft.ForceSystemPrompt = &s
				currentSysPrompt = s
			}
		}
	}
	return injected, draft
}

func (r *Runner) EmitAgentStart() {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onAgentStart)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "agent_start", fn(ctx, AgentStartEvent{}))
		}
	}
}

func (r *Runner) EmitTurnStart(ev TurnStartEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onTurnStart)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "turn_start", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitContext(messages []ai.Message) []ai.Message {
	ctx := r.CreateContext()
	cur := messages
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onContext)
		ext.mu.RUnlock()
		for _, fn := range fns {
			out, err := fn(ctx, ContextEvent{Messages: slices.Clone(cur)})
			r.reportErr(ext.Path, "context", err)
			if err == nil && out != nil {
				cur = out
			}
		}
	}
	return cur
}

func (r *Runner) EmitBeforeProviderRequest(payload any) any {
	ctx := r.CreateContext()
	cur := payload
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onBeforeProviderReq)
		ext.mu.RUnlock()
		for _, fn := range fns {
			out, err := fn(ctx, cur)
			r.reportErr(ext.Path, "before_provider_request", err)
			if err == nil && out != nil {
				cur = out
			}
		}
	}
	return cur
}

func (r *Runner) EmitMessageStart(msg ai.Message) {
	ctx := r.CreateContext()
	ev := MessageEvent{Message: msg}
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onMessageStart)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "message_start", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitMessageUpdate(ev MessageUpdateEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onMessageUpdate)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "message_update", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitMessageEnd(msg ai.Message) *ai.Message {
	ctx := r.CreateContext()
	cur := msg
	modified := false
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onMessageEnd)
		ext.mu.RUnlock()
		for _, fn := range fns {
			out, err := fn(ctx, MessageEvent{Message: cur})
			r.reportErr(ext.Path, "message_end", err)
			if err == nil && out != nil {
				cur = *out
				modified = true
			}
		}
	}
	if modified {
		return &cur
	}
	return nil
}

func (r *Runner) EmitToolCall(ev ToolCallEvent) (*ToolCallResult, error) {
	return r.emitToolCall(context.Background(), ev)
}

// EmitToolCallContext runs the tool_call handlers like EmitToolCall but gives up as soon as ctx is
// cancelled: it returns ctx.Err() without waiting for a handler that is still running (one blocked
// on a confirmation dialog, for example), and no further handler is started.
func (r *Runner) EmitToolCallContext(ctx context.Context, ev ToolCallEvent) (*ToolCallResult, error) {
	if ctx == nil {
		return r.EmitToolCall(ev)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	type outcome struct {
		res *ToolCallResult
		err error
	}
	done := make(chan outcome, 1)
	go func() {
		res, err := r.emitToolCall(ctx, ev)
		done <- outcome{res: res, err: err}
	}()
	select {
	case o := <-done:
		return o.res, o.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (r *Runner) emitToolCall(runCtx context.Context, ev ToolCallEvent) (*ToolCallResult, error) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onToolCall)
		ext.mu.RUnlock()
		for _, fn := range fns {
			if err := runCtx.Err(); err != nil {
				return nil, err
			}
			res, err := fn(ctx, ev)
			if err != nil {
				r.reportErr(ext.Path, "tool_call", err)
				continue
			}
			if res != nil && res.Block {
				return res, nil
			}
		}
	}
	return nil, nil
}

func (r *Runner) EmitToolExecutionStart(ev ToolExecutionEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onToolExecStart)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "tool_execution_start", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitToolExecutionUpdate(ev ToolExecutionEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onToolExecUpdate)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "tool_execution_update", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitToolExecutionEnd(ev ToolExecutionEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onToolExecEnd)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "tool_execution_end", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitToolResult(ev ToolResultEvent) *ToolResultPatch {
	ctx := r.CreateContext()
	curContent := ev.Content
	curDetails := ev.Details
	curErr := ev.IsError
	changed := false

	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onToolResult)
		ext.mu.RUnlock()
		for _, fn := range fns {
			patch, err := fn(ctx, ToolResultEvent{
				ToolCallID: ev.ToolCallID,
				ToolName:   ev.ToolName,
				Input:      ev.Input,
				Content:    curContent,
				Details:    curDetails,
				IsError:    curErr,
			})
			r.reportErr(ext.Path, "tool_result", err)
			if err != nil || patch == nil {
				continue
			}
			if patch.Content != nil {
				curContent = patch.Content
				changed = true
			}
			if patch.Details != nil {
				curDetails = patch.Details
				changed = true
			}
			if patch.IsError != nil {
				curErr = *patch.IsError
				changed = true
			}
		}
	}
	if !changed {
		return nil
	}
	errCopy := curErr
	return &ToolResultPatch{
		Content: curContent,
		Details: curDetails,
		IsError: &errCopy,
	}
}

func (r *Runner) EmitTurnEnd(ev TurnEndEvent) BoundaryResult {
	ctx := r.CreateContext()
	var combined BoundaryResult
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onTurnEnd)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, ev)
			r.reportErr(ext.Path, "turn_end", err)
			if res != nil {
				combined.Entries = append(combined.Entries, res.Entries...)
				if res.Continue {
					combined.Continue = true
				}
			}
		}
	}
	return combined
}

func (r *Runner) EmitAgentBeforeSettle(ev AgentBeforeSettleEvent) BoundaryResult {
	ctx := r.CreateContext()
	var combined BoundaryResult
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onAgentBeforeSettle)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, ev)
			r.reportErr(ext.Path, "agent_before_settle", err)
			if res != nil {
				combined.Entries = append(combined.Entries, res.Entries...)
				if res.Continue {
					combined.Continue = true
				}
			}
		}
	}
	return combined
}

func (r *Runner) EmitAgentEnd(ev AgentEndEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onAgentEnd)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "agent_end", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitAgentSettled(ev AgentSettledEvent) {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onAgentSettled)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "agent_settled", fn(ctx, ev))
		}
	}
}

func (r *Runner) EmitUserBash(ev UserBashEvent) *UserBashResult {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onUserBash)
		ext.mu.RUnlock()
		for _, fn := range fns {
			res, err := fn(ctx, ev)
			r.reportErr(ext.Path, "user_bash", err)
			if res != nil && res.Handled {
				return res
			}
		}
	}
	return nil
}

func (r *Runner) EmitMCPServersChange() {
	ctx := r.CreateContext()
	for _, ext := range r.snapshotExtensions() {
		ext.mu.RLock()
		fns := slices.Clone(ext.onMCPServersChange)
		ext.mu.RUnlock()
		for _, fn := range fns {
			r.reportErr(ext.Path, "mcp_servers_change", fn(ctx))
		}
	}
}

// --- API & Context Concrete Implementations ---

type extAPI struct {
	runner *Runner
	ext    *LoadedExtension
}

func (a *extAPI) OnSessionStart(fn func(Context, SessionStartEvent) error) {
	a.ext.mu.Lock()
	a.ext.onSessionStart = append(a.ext.onSessionStart, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionBeforeSwitch(fn func(Context, SessionBeforeSwitchEvent) (*SessionBeforeSwitchResult, error)) {
	a.ext.mu.Lock()
	a.ext.onSessionBeforeSwitch = append(a.ext.onSessionBeforeSwitch, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionSwitch(fn func(Context, SessionSwitchEvent) error) {
	a.ext.mu.Lock()
	a.ext.onSessionSwitch = append(a.ext.onSessionSwitch, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionBeforeFork(fn func(Context, SessionBeforeForkEvent) (*SessionBeforeForkResult, error)) {
	a.ext.mu.Lock()
	a.ext.onSessionBeforeFork = append(a.ext.onSessionBeforeFork, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionFork(fn func(Context, SessionForkEvent) error) {
	a.ext.mu.Lock()
	a.ext.onSessionFork = append(a.ext.onSessionFork, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionBeforeCompact(fn func(Context, SessionBeforeCompactEvent) (*SessionBeforeCompactResult, error)) {
	a.ext.mu.Lock()
	a.ext.onSessionBeforeCompact = append(a.ext.onSessionBeforeCompact, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionCompact(fn func(Context, SessionCompactEvent) error) {
	a.ext.mu.Lock()
	a.ext.onSessionCompact = append(a.ext.onSessionCompact, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionBeforeTree(fn func(Context, SessionBeforeTreeEvent) (*SessionBeforeTreeResult, error)) {
	a.ext.mu.Lock()
	a.ext.onSessionBeforeTree = append(a.ext.onSessionBeforeTree, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionTree(fn func(Context, SessionTreeEvent) error) {
	a.ext.mu.Lock()
	a.ext.onSessionTree = append(a.ext.onSessionTree, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnSessionShutdown(fn func(Context, SessionShutdownEvent) error) {
	a.ext.mu.Lock()
	a.ext.onSessionShutdown = append(a.ext.onSessionShutdown, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnResourcesDiscover(fn func(Context, ResourcesDiscoverEvent) (*ResourcesDiscoverResult, error)) {
	a.ext.mu.Lock()
	a.ext.onResourcesDiscover = append(a.ext.onResourcesDiscover, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnInput(fn func(Context, InputEvent) (*InputEventResult, error)) {
	a.ext.mu.Lock()
	a.ext.onInput = append(a.ext.onInput, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnBeforeAgentStart(fn func(Context, BeforeAgentStartEvent) (*BeforeAgentStartResult, error)) {
	a.ext.mu.Lock()
	a.ext.onBeforeAgentStart = append(a.ext.onBeforeAgentStart, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnAgentStart(fn func(Context, AgentStartEvent) error) {
	a.ext.mu.Lock()
	a.ext.onAgentStart = append(a.ext.onAgentStart, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnTurnStart(fn func(Context, TurnStartEvent) error) {
	a.ext.mu.Lock()
	a.ext.onTurnStart = append(a.ext.onTurnStart, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnContext(fn func(Context, ContextEvent) ([]ai.Message, error)) {
	a.ext.mu.Lock()
	a.ext.onContext = append(a.ext.onContext, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnBeforeProviderRequest(fn func(Context, any) (any, error)) {
	a.ext.mu.Lock()
	a.ext.onBeforeProviderReq = append(a.ext.onBeforeProviderReq, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnMessageStart(fn func(Context, MessageEvent) error) {
	a.ext.mu.Lock()
	a.ext.onMessageStart = append(a.ext.onMessageStart, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnMessageUpdate(fn func(Context, MessageUpdateEvent) error) {
	a.ext.mu.Lock()
	a.ext.onMessageUpdate = append(a.ext.onMessageUpdate, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnMessageEnd(fn func(Context, MessageEvent) (*ai.Message, error)) {
	a.ext.mu.Lock()
	a.ext.onMessageEnd = append(a.ext.onMessageEnd, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnToolCall(fn func(Context, ToolCallEvent) (*ToolCallResult, error)) {
	a.ext.mu.Lock()
	a.ext.onToolCall = append(a.ext.onToolCall, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnToolExecutionStart(fn func(Context, ToolExecutionEvent) error) {
	a.ext.mu.Lock()
	a.ext.onToolExecStart = append(a.ext.onToolExecStart, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnToolExecutionUpdate(fn func(Context, ToolExecutionEvent) error) {
	a.ext.mu.Lock()
	a.ext.onToolExecUpdate = append(a.ext.onToolExecUpdate, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnToolExecutionEnd(fn func(Context, ToolExecutionEvent) error) {
	a.ext.mu.Lock()
	a.ext.onToolExecEnd = append(a.ext.onToolExecEnd, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnToolResult(fn func(Context, ToolResultEvent) (*ToolResultPatch, error)) {
	a.ext.mu.Lock()
	a.ext.onToolResult = append(a.ext.onToolResult, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnTurnEnd(fn func(Context, TurnEndEvent) (*BoundaryResult, error)) {
	a.ext.mu.Lock()
	a.ext.onTurnEnd = append(a.ext.onTurnEnd, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnAgentBeforeSettle(fn func(Context, AgentBeforeSettleEvent) (*BoundaryResult, error)) {
	a.ext.mu.Lock()
	a.ext.onAgentBeforeSettle = append(a.ext.onAgentBeforeSettle, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnAgentEnd(fn func(Context, AgentEndEvent) error) {
	a.ext.mu.Lock()
	a.ext.onAgentEnd = append(a.ext.onAgentEnd, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnAgentSettled(fn func(Context, AgentSettledEvent) error) {
	a.ext.mu.Lock()
	a.ext.onAgentSettled = append(a.ext.onAgentSettled, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnUserBash(fn func(Context, UserBashEvent) (*UserBashResult, error)) {
	a.ext.mu.Lock()
	a.ext.onUserBash = append(a.ext.onUserBash, fn)
	a.ext.mu.Unlock()
}
func (a *extAPI) OnMCPServersChange(fn func(Context) error) {
	a.ext.mu.Lock()
	a.ext.onMCPServersChange = append(a.ext.onMCPServersChange, fn)
	a.ext.mu.Unlock()
}

func (a *extAPI) RegisterTool(tool ToolDefinition) {
	a.ext.mu.Lock()
	replaced := false
	for i, existing := range a.ext.tools {
		if existing.Name == tool.Name {
			a.ext.tools[i] = tool
			replaced = true
			break
		}
	}
	if !replaced {
		a.ext.tools = append(a.ext.tools, tool)
	}
	a.ext.mu.Unlock()

	a.runner.mu.RLock()
	bound := a.runner.bound
	refresh := a.runner.core.RefreshTools
	a.runner.mu.RUnlock()
	if bound && refresh != nil {
		refresh()
	}
}

func (a *extAPI) RegisterCommand(name string, cmd CommandDefinition) {
	name = strings.TrimPrefix(strings.TrimSpace(name), "/")
	if name == "" {
		return
	}
	a.ext.mu.Lock()
	if _, exists := a.ext.commands[name]; !exists {
		a.ext.cmdOrder = append(a.ext.cmdOrder, name)
	}
	a.ext.commands[name] = cmd
	a.ext.mu.Unlock()
}

func (a *extAPI) RegisterFlag(name string, flag FlagDefinition) {
	name = strings.TrimPrefix(strings.TrimSpace(name), "--")
	if name == "" {
		return
	}
	a.ext.mu.Lock()
	a.ext.flags[name] = flag
	a.ext.mu.Unlock()

	if flag.Default != nil {
		a.runner.mu.Lock()
		if _, exists := a.runner.flagValues[name]; !exists {
			a.runner.flagValues[name] = flag.Default
		}
		a.runner.mu.Unlock()
	}
}

func (a *extAPI) GetFlag(name string) (any, bool) {
	name = strings.TrimPrefix(strings.TrimSpace(name), "--")
	a.runner.mu.RLock()
	defer a.runner.mu.RUnlock()
	v, ok := a.runner.flagValues[name]
	return v, ok
}

func (a *extAPI) RegisterProvider(provider ai.Provider) {
	a.runner.mu.Lock()
	bound := a.runner.bound
	reg := a.runner.core.RegisterProvider
	if !bound || reg == nil {
		a.runner.pendingProviders = append(a.runner.pendingProviders, provider)
		a.runner.mu.Unlock()
		return
	}
	a.runner.mu.Unlock()
	reg(provider)
}

func (a *extAPI) UnregisterProvider(id string) {
	a.runner.mu.RLock()
	fn := a.runner.core.UnregisterProvider
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(id)
	}
}

func (a *extAPI) RegisterVirtualModel(def ai.VirtualModelDefinition) {
	a.runner.mu.Lock()
	bound := a.runner.bound
	reg := a.runner.core.RegisterVirtualModel
	if !bound || reg == nil {
		a.runner.pendingVirtualModels = append(a.runner.pendingVirtualModels, def)
		a.runner.mu.Unlock()
		return
	}
	a.runner.mu.Unlock()
	reg(def)
}

func (a *extAPI) UnregisterVirtualModel(provider, id string) {
	a.runner.mu.RLock()
	fn := a.runner.core.UnregisterVirtualModel
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(provider, id)
	}
}

func (a *extAPI) RegisterMCPServer(name string, cfg MCPServerRegistration) {
	a.runner.mu.Lock()
	if _, exists := a.runner.mcpServers[name]; !exists {
		a.runner.mcpServerOrder = append(a.runner.mcpServerOrder, name)
	}
	a.runner.mcpServers[name] = cfg
	bound := a.runner.bound
	onChange := a.runner.core.OnMCPServersChanged
	a.runner.mu.Unlock()

	if bound {
		if onChange != nil {
			onChange()
		}
		a.runner.EmitMCPServersChange()
	}
}

func (a *extAPI) UnregisterMCPServer(name string) {
	a.runner.mu.Lock()
	delete(a.runner.mcpServers, name)
	bound := a.runner.bound
	onChange := a.runner.core.OnMCPServersChanged
	a.runner.mu.Unlock()

	if bound {
		if onChange != nil {
			onChange()
		}
		a.runner.EmitMCPServersChange()
	}
}

func (a *extAPI) SendMessage(msg CustomMessage, opts *SendMessageOptions) {
	a.runner.mu.RLock()
	fn := a.runner.core.SendMessage
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(msg, opts)
	}
}

func (a *extAPI) SendUserMessage(content any, opts *SendUserMessageOptions) {
	a.runner.mu.RLock()
	fn := a.runner.core.SendUserMessage
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(content, opts)
	}
}

func (a *extAPI) AppendEntry(customType string, data any) {
	a.runner.mu.RLock()
	fn := a.runner.core.AppendEntry
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(customType, data)
	}
}

func (a *extAPI) AppendUsage(record UsageRecord) {
	a.runner.mu.RLock()
	fn := a.runner.core.AppendUsage
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(record)
	}
}

func (a *extAPI) SetSessionName(name string) {
	a.runner.mu.RLock()
	fn := a.runner.core.SetSessionName
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(name)
	}
}

func (a *extAPI) GetSessionName() string {
	a.runner.mu.RLock()
	fn := a.runner.core.GetSessionName
	a.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return ""
}

func (a *extAPI) SetLabel(entryID, label string) {
	a.runner.mu.RLock()
	fn := a.runner.core.SetLabel
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(entryID, label)
	}
}

func (a *extAPI) GetActiveTools() []string {
	a.runner.mu.RLock()
	fn := a.runner.core.GetActiveTools
	a.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return nil
}

func (a *extAPI) GetAllTools() []ToolInfo {
	a.runner.mu.RLock()
	fn := a.runner.core.GetAllTools
	a.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return nil
}

func (a *extAPI) SetActiveTools(toolNames []string) {
	a.runner.mu.RLock()
	fn := a.runner.core.SetActiveTools
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(toolNames)
	}
}

func (a *extAPI) RefreshTools() {
	a.runner.mu.RLock()
	fn := a.runner.core.RefreshTools
	a.runner.mu.RUnlock()
	if fn != nil {
		fn()
	}
}

func (a *extAPI) GetCommands() []SlashCommandInfo {
	a.runner.mu.RLock()
	fn := a.runner.core.GetCommands
	a.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return nil
}

func (a *extAPI) SetModel(provider, modelID string) (bool, error) {
	a.runner.mu.RLock()
	fn := a.runner.core.SetModel
	a.runner.mu.RUnlock()
	if fn != nil {
		return fn(provider, modelID)
	}
	return false, nil
}

func (a *extAPI) GetThinkingLevel() ai.ThinkingLevel {
	a.runner.mu.RLock()
	fn := a.runner.core.GetThinkingLevel
	a.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return ai.ThinkingOff
}

func (a *extAPI) SetThinkingLevel(level ai.ThinkingLevel) {
	a.runner.mu.RLock()
	fn := a.runner.core.SetThinkingLevel
	a.runner.mu.RUnlock()
	if fn != nil {
		fn(level)
	}
}

func (a *extAPI) Events() *EventBus { return a.runner.events }

func (a *extAPI) Exec(ctx context.Context, command string, args []string, cwd string) (ExecResult, error) {
	if cwd == "" {
		a.runner.mu.RLock()
		getCwd := a.runner.core.GetCwd
		a.runner.mu.RUnlock()
		if getCwd != nil {
			cwd = getCwd()
		}
	}
	cmd := exec.CommandContext(ctx, command, args...)
	if cwd != "" {
		cmd.Dir = cwd
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	exitCode := 0
	killed := ctx.Err() != nil
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			return ExecResult{}, err
		}
	}
	return ExecResult{
		Stdout:   stdout.String(),
		Stderr:   stderr.String(),
		ExitCode: exitCode,
		Killed:   killed,
	}, nil
}

// --- Context Implementations ---

type extContext struct {
	runner *Runner
}

func (c *extContext) UI() UIContext {
	c.runner.mu.RLock()
	defer c.runner.mu.RUnlock()
	return c.runner.ui
}

func (c *extContext) HasUI() bool {
	c.runner.mu.RLock()
	defer c.runner.mu.RUnlock()
	return c.runner.mode == ModeInteractive || c.runner.mode == ModeRPC
}

func (c *extContext) Cwd() string {
	c.runner.mu.RLock()
	fn := c.runner.core.GetCwd
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return ""
}

func (c *extContext) SessionManager() *session.Manager {
	c.runner.mu.RLock()
	fn := c.runner.core.GetSessionManager
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return nil
}

func (c *extContext) ModelRegistry() *ai.Registry {
	c.runner.mu.RLock()
	fn := c.runner.core.GetModelRegistry
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return nil
}

func (c *extContext) Model() *ai.Model {
	c.runner.mu.RLock()
	fn := c.runner.core.GetModel
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return nil
}

func (c *extContext) IsIdle() bool {
	c.runner.mu.RLock()
	fn := c.runner.core.IsIdle
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return true
}

func (c *extContext) Abort() {
	c.runner.mu.RLock()
	fn := c.runner.core.Abort
	c.runner.mu.RUnlock()
	if fn != nil {
		fn()
	}
}

func (c *extContext) HasPendingMessages() bool {
	c.runner.mu.RLock()
	fn := c.runner.core.HasPendingMessages
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return false
}

func (c *extContext) Shutdown() {
	c.runner.mu.RLock()
	fn := c.runner.core.Shutdown
	c.runner.mu.RUnlock()
	if fn != nil {
		fn()
	}
}

func (c *extContext) GetContextUsage() *ContextUsage {
	c.runner.mu.RLock()
	fn := c.runner.core.GetContextUsage
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return nil
}

func (c *extContext) Compact(customInstructions string, onComplete func(*compaction.Result), onError func(error)) {
	c.runner.mu.RLock()
	fn := c.runner.core.Compact
	c.runner.mu.RUnlock()
	if fn != nil {
		fn(customInstructions, onComplete, onError)
	}
}

func (c *extContext) GetSystemPrompt() string {
	c.runner.mu.RLock()
	fn := c.runner.core.GetSystemPrompt
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return ""
}

type extToolContext struct {
	extContext
	toolCallID string
	callCtx    *agent.ToolCallContext
}

func (t *extToolContext) ToolCallID() string { return t.toolCallID }

func (t *extToolContext) CallableTools() []agent.Tool {
	if t.callCtx != nil && len(t.callCtx.Tools) > 0 {
		return t.callCtx.Tools
	}
	t.runner.mu.RLock()
	fn := t.runner.core.GetCallableTools
	t.runner.mu.RUnlock()
	if fn != nil {
		return fn()
	}
	return nil
}

func (t *extToolContext) ExecuteTool(ctx context.Context, name string, args map[string]any, onUpdate agent.ToolUpdateCallback) (agent.ToolResult, error) {
	if t.callCtx != nil && t.callCtx.ExecuteTool != nil {
		outcome, err := t.callCtx.ExecuteTool(ctx, name, args)
		if err != nil {
			return agent.ToolResult{}, err
		}
		if outcome.IsError {
			var parts []string
			for _, b := range outcome.Result.Content {
				if b.Type == ai.ContentText && b.Text != "" {
					parts = append(parts, b.Text)
				}
			}
			msg := strings.Join(parts, "\n")
			if msg == "" {
				msg = fmt.Sprintf("tool %s failed", name)
			}
			return outcome.Result, errors.New(msg)
		}
		return outcome.Result, nil
	}
	t.runner.mu.RLock()
	fn := t.runner.core.ExecuteTool
	t.runner.mu.RUnlock()
	if fn != nil {
		return fn(ctx, t.toolCallID, name, args, onUpdate)
	}
	return agent.ToolResult{}, fmt.Errorf("ExecuteTool is unavailable")
}

type extCommandContext struct {
	extContext
}

func (c *extCommandContext) WaitForIdle(ctx context.Context) error {
	c.runner.mu.RLock()
	fn := c.runner.cmdActions.WaitForIdle
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn(ctx)
	}
	return nil
}

func (c *extCommandContext) NewSession(ctx context.Context, parentSession string) (bool, error) {
	c.runner.mu.RLock()
	fn := c.runner.cmdActions.NewSession
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn(ctx, parentSession)
	}
	return false, nil
}

func (c *extCommandContext) Fork(ctx context.Context, entryID string) (bool, error) {
	c.runner.mu.RLock()
	fn := c.runner.cmdActions.Fork
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn(ctx, entryID)
	}
	return false, nil
}

func (c *extCommandContext) NavigateTree(ctx context.Context, targetID string, opts NavigateTreeOptions) (bool, error) {
	c.runner.mu.RLock()
	fn := c.runner.cmdActions.NavigateTree
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn(ctx, targetID, opts)
	}
	return false, nil
}

func (c *extCommandContext) SwitchSession(ctx context.Context, sessionPath string) (bool, error) {
	c.runner.mu.RLock()
	fn := c.runner.cmdActions.SwitchSession
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn(ctx, sessionPath)
	}
	return false, nil
}

func (c *extCommandContext) Reload(ctx context.Context) error {
	c.runner.mu.RLock()
	fn := c.runner.cmdActions.Reload
	c.runner.mu.RUnlock()
	if fn != nil {
		return fn(ctx)
	}
	return nil
}

func blocksText(blocks []ai.ContentBlock) string {
	var parts []string
	for _, b := range blocks {
		if b.Type == ai.ContentText && b.Text != "" {
			parts = append(parts, b.Text)
		}
	}
	return strings.Join(parts, "\n")
}

type noopUIContext struct{}

func (noopUIContext) Select(context.Context, string, []string, *DialogOptions) (string, bool, error) {
	return "", false, nil
}
func (noopUIContext) Confirm(context.Context, string, string, *DialogOptions) (bool, error) {
	return false, nil
}
func (noopUIContext) Input(context.Context, string, string, *DialogOptions) (string, bool, error) {
	return "", false, nil
}
func (noopUIContext) Editor(context.Context, string, string) (string, bool, error) {
	return "", false, nil
}
func (noopUIContext) Notify(string, string)                      {}
func (noopUIContext) SetStatus(string, *string)                  {}
func (noopUIContext) SetWidget(string, []string, WidgetPlacement) {}
func (noopUIContext) SetTitle(string)                            {}
func (noopUIContext) SetEditorText(string)                       {}

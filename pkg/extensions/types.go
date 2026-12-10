package extensions

import (
	"context"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/compaction"
	"pi-go/pkg/session"
	"pi-go/pkg/skills"
)

// Mode describes the host mode bound to the ExtensionRunner.
type Mode string

const (
	ModeInteractive Mode = "interactive"
	ModeRPC         Mode = "rpc"
	ModePrint       Mode = "print"
	ModeSDK         Mode = "sdk"
)

// DeliveryMode controls how SendMessage / SendUserMessage delivers messages.
type DeliveryMode string

const (
	DeliverSteer    DeliveryMode = "steer"
	DeliverFollowUp DeliveryMode = "followUp"
	DeliverNextTurn DeliveryMode = "nextTurn"
)

// BoolPtr is a convenience helper for setting optional boolean fields (e.g. TriggerTurn, DefaultActive).
func BoolPtr(v bool) *bool { return &v }

// Factory initializes an extension against Pi's Extension API.
type Factory func(pi API) error

// InlineExtension represents an in-process extension registration (matching Pi's InlineExtension).
type InlineExtension struct {
	Name        string
	Path        string
	Factory     Factory
	Replaceable bool
	Builtin     bool
}

// NewExtension creates a user/SDK InlineExtension.
func NewExtension(name string, fn Factory) InlineExtension {
	p := "<inline:" + name + ">"
	if name == "" {
		p = "<inline>"
	}
	return InlineExtension{
		Name:    name,
		Path:    p,
		Factory: fn,
	}
}

// NewBuiltinExtension creates a built-in InlineExtension (`builtin:<name>`).
func NewBuiltinExtension(name string, replaceable bool, fn Factory) InlineExtension {
	return InlineExtension{
		Name:        name,
		Path:        skills.BuiltinPathPrefix + name,
		Factory:     fn,
		Replaceable: replaceable,
		Builtin:     true,
	}
}

// ExtensionError describes an error raised inside an extension hook, command, or action.
type ExtensionError struct {
	ExtensionPath string `json:"extensionPath"`
	Event         string `json:"event"`
	Error         string `json:"error"`
}

// CustomMessage is sent via pi.SendMessage() and persisted as a CustomMessageEntry.
type CustomMessage struct {
	CustomType string
	// Content may be a string or []ai.ContentBlock.
	Content any
	Display bool
	Details any
}

// SendMessageOptions configures pi.SendMessage().
type SendMessageOptions struct {
	TriggerTurn *bool
	DeliverAs   DeliveryMode
}

// SendUserMessageOptions configures pi.SendUserMessage().
type SendUserMessageOptions struct {
	DeliverAs             DeliveryMode
	ExpandPromptTemplates bool
}

// SlashCommandInfo describes a command returned by pi.GetCommands() and RPC get_commands.
type SlashCommandInfo struct {
	Name        string            `json:"name"`
	Description string            `json:"description,omitempty"`
	Source      string            `json:"source"` // "extension", "prompt", "skill"
	SourceInfo  skills.SourceInfo `json:"sourceInfo"`
}

// ToolInfo summarizes a registered tool returned by pi.GetAllTools().
type ToolInfo struct {
	Name             string             `json:"name"`
	Description      string             `json:"description"`
	Parameters       map[string]any     `json:"parameters"`
	OutputSchema     map[string]any     `json:"outputSchema,omitempty"`
	Namespace        string             `json:"namespace,omitempty"`
	Exposure         agent.ToolExposure `json:"exposure,omitempty"`
	PromptSnippet    string             `json:"promptSnippet,omitempty"`
	PromptGuidelines []string           `json:"promptGuidelines,omitempty"`
	SourceInfo       skills.SourceInfo  `json:"sourceInfo"`
}

// UsageRecord records out-of-turn model usage persisted via pi.AppendUsage().
type UsageRecord struct {
	Kind     string   `json:"kind"`
	Provider string   `json:"provider"`
	Model    string   `json:"model"`
	Usage    ai.Usage `json:"usage"`
	Note     string   `json:"note,omitempty"`
}

// ContextUsage summarizes current prompt token utilization for ctx.GetContextUsage().
type ContextUsage struct {
	Tokens        *int     `json:"tokens"`
	ContextWindow int      `json:"contextWindow"`
	Percent       *float64 `json:"percent"`
}

// ExecResult holds the result of pi.Exec().
type ExecResult struct {
	Stdout   string `json:"stdout"`
	Stderr   string `json:"stderr"`
	ExitCode int    `json:"code"`
	Killed   bool   `json:"killed"`
}

// DialogOptions configures UIContext interactive dialogs.
type DialogOptions struct {
	TimeoutMs int
}

// WidgetPlacement specifies placement for UIContext.SetWidget.
type WidgetPlacement string

const (
	WidgetAboveEditor WidgetPlacement = "aboveEditor"
	WidgetBelowEditor WidgetPlacement = "belowEditor"
)

// UIContext exposes host UI dialogs and status widgets to extensions
// (bridged over extension_ui_request / extension_ui_response in RPC mode).
type UIContext interface {
	Select(ctx context.Context, title string, options []string, opts *DialogOptions) (string, bool, error)
	Confirm(ctx context.Context, title, message string, opts *DialogOptions) (bool, error)
	Input(ctx context.Context, title, placeholder string, opts *DialogOptions) (string, bool, error)
	Editor(ctx context.Context, title, prefill string) (string, bool, error)
	Notify(message string, notifyType string)
	SetStatus(key string, text *string)
	SetWidget(key string, lines []string, placement WidgetPlacement)
	SetTitle(title string)
	SetEditorText(text string)
}

// Context provides runtime inspection and control to extension event handlers.
type Context interface {
	UI() UIContext
	HasUI() bool
	Cwd() string
	SessionManager() *session.Manager
	ModelRegistry() *ai.Registry
	Model() *ai.Model
	IsIdle() bool
	Abort()
	HasPendingMessages() bool
	Shutdown()
	GetContextUsage() *ContextUsage
	Compact(customInstructions string, onComplete func(*compaction.Result), onError func(error))
	GetSystemPrompt() string
}

// ToolContext extends Context for tool execution with nested tool call support.
type ToolContext interface {
	Context
	ToolCallID() string
	CallableTools() []agent.Tool
	ExecuteTool(ctx context.Context, name string, args map[string]any, onUpdate agent.ToolUpdateCallback) (agent.ToolResult, error)
}

// NavigateTreeOptions configures CommandContext.NavigateTree.
type NavigateTreeOptions struct {
	Summarize          bool
	CustomInstructions string
	ReplaceInstructions bool
	Label              string
}

// CommandContext extends Context with session lifecycle navigation actions available to slash commands.
type CommandContext interface {
	Context
	WaitForIdle(ctx context.Context) error
	NewSession(ctx context.Context, parentSession string) (cancelled bool, err error)
	Fork(ctx context.Context, entryID string) (cancelled bool, err error)
	NavigateTree(ctx context.Context, targetID string, opts NavigateTreeOptions) (cancelled bool, err error)
	SwitchSession(ctx context.Context, sessionPath string) (cancelled bool, err error)
	Reload(ctx context.Context) error
}

// ToolDefinition defines a tool registered by an extension via pi.RegisterTool().
type ToolDefinition struct {
	agent.Tool
	// DefaultActive controls whether the tool is active immediately on registration.
	// Defaults to true for ExposureDirect/"" tools; set BoolPtr(false) for tools like codemode / tool_search.
	DefaultActive *bool
	// ExecuteWithContext is optional; if non-nil, it is invoked with the rich ToolContext.
	// Otherwise agent.Tool.Execute is called.
	ExecuteWithContext func(ctx context.Context, toolCallID string, params map[string]any, onUpdate agent.ToolUpdateCallback, extCtx ToolContext) (agent.ToolResult, error)
}

// RegisteredTool pairs a ToolDefinition with its owning SourceInfo.
type RegisteredTool struct {
	Definition ToolDefinition
	SourceInfo skills.SourceInfo
}

// CommandDefinition defines a slash command registered via pi.RegisterCommand().
type CommandDefinition struct {
	Description  string
	ArgumentHint string
	Handler      func(ctx CommandContext, args string) error
}

// ResolvedCommand is a deduplicated slash command exposed by ExtensionRunner.
type ResolvedCommand struct {
	Name           string
	InvocationName string
	Description    string
	ArgumentHint   string
	SourceInfo     skills.SourceInfo
	Handler        func(ctx CommandContext, args string) error
}

// FlagDefinition defines a CLI/runtime flag registered via pi.RegisterFlag().
type FlagDefinition struct {
	Description string
	Type        string // "boolean" or "string"
	Default     any
}

// MCPServerRegistration allows an extension to dynamically register an MCP server config.
type MCPServerRegistration struct {
	Protocol    string
	Command     string
	Args        []string
	Env         map[string]string
	Cwd         string
	URL         string
	Headers     map[string]string
	Exposure    string
	Description string
	Timeout     float64
}

// ContextFileEntry represents an AGENTS.md / CLAUDE.md instruction file in SystemPromptDraft.
type ContextFileEntry struct {
	Path    string
	Content string
}

// SystemPromptDraft is passed to BeforeAgentStart hooks so extensions can inspect and mutate
// the structured system prompt options for the upcoming agent run.
type SystemPromptDraft struct {
	CustomPrompt       string
	ForceSystemPrompt  *string
	SelectedTools      []string
	HiddenTools        []string
	ToolSnippets       map[string]string
	ToolGuidelines     map[string][]string
	PromptGuidelines   []string
	AppendSystemPrompt string
	CustomSections     map[string]string
	Cwd                string
	ContextFiles       []ContextFileEntry
	Skills             []skills.Skill
}

// --- Lifecycle & Agent Events ---

type SessionStartEvent struct {
	Reason              string // "startup", "reload", "new", "resume", "fork"
	PreviousSessionFile string
}

type SessionBeforeSwitchEvent struct {
	Reason            string // "new", "resume"
	TargetSessionFile string
}

type SessionBeforeSwitchResult struct {
	Cancel bool
}

type SessionSwitchEvent struct {
	Reason              string // "new", "resume"
	PreviousSessionFile string
}

type SessionBeforeForkEvent struct {
	EntryID string
}

type SessionBeforeForkResult struct {
	Cancel                   bool
	SkipConversationRestore bool
}

type SessionForkEvent struct {
	PreviousSessionFile string
}

type SessionBeforeCompactEvent struct {
	CustomInstructions string
}

type SessionBeforeCompactResult struct {
	Cancel     bool
	Compaction *compaction.Result
}

type SessionCompactEvent struct {
	CompactionEntry session.Entry
	FromExtension   bool
}

type BranchSummaryPreparation struct {
	TargetID            string
	OldLeafID           *string
	CommonAncestorID    *string
	EntriesToSummarize  []session.Entry
	UserWantsSummary    bool
	CustomInstructions  string
	ReplaceInstructions bool
	Label               string
}

type SessionBeforeTreeEvent struct {
	Preparation BranchSummaryPreparation
}

type SessionBeforeTreeResult struct {
	Cancel              bool
	Summary             *BranchSummaryOverride
	CustomInstructions  *string
	ReplaceInstructions *bool
	Label               *string
}

type BranchSummaryOverride struct {
	Summary string
	Details any
}

type SessionTreeEvent struct {
	NewLeafID        *string
	OldLeafID        *string
	SummaryEntry     *session.Entry
	FromExtension    bool
}

type SessionShutdownEvent struct {
	Reason string
}

type ResourcesDiscoverEvent struct {
	Cwd    string
	Reason string // "startup", "reload"
}

type ResourcesDiscoverResult struct {
	SkillPaths  []string
	PromptPaths []string
}

type InputEvent struct {
	Text              string
	Images            []ai.ContentBlock
	Source            string // "interactive", "rpc", "extension"
	StreamingBehavior string // "", "steer", "followUp"
}

type InputEventResult struct {
	Action string // "continue", "transform", "handled"
	Text   string
	Images []ai.ContentBlock
}

type BeforeAgentStartEvent struct {
	Prompt              string
	Images              []ai.ContentBlock
	SystemPrompt        string
	SystemPromptOptions *SystemPromptDraft
}

type BeforeAgentStartResult struct {
	Message             *CustomMessage
	SystemPrompt        *string
	SystemPromptOptions *SystemPromptDraft
}

type AgentStartEvent struct{}

type TurnStartEvent struct {
	TurnIndex int
	Timestamp int64
}

type ContextEvent struct {
	Messages []ai.Message
}

type MessageEvent struct {
	Message ai.Message
}

type MessageUpdateEvent struct {
	Message               ai.Message
	AssistantMessageEvent *ai.AssistantMessageEvent
}

type ToolCallEvent struct {
	ToolCallID string
	ToolName   string
	Input      map[string]any
}

type ToolCallResult struct {
	Block  bool
	Reason string
}

type ToolExecutionEvent struct {
	ToolCallID       string
	ToolName         string
	Args             map[string]any
	PartialResult    *agent.ToolResult
	Result           *agent.ToolResult
	IsError          bool
	ParentToolCallID string
}

type ToolResultEvent struct {
	ToolCallID string
	ToolName   string
	Input      map[string]any
	Content    []ai.ContentBlock
	Details    any
	IsError    bool
}

type ToolResultPatch struct {
	Content []ai.ContentBlock
	Details any
	IsError *bool
}

type BoundaryDraftEntry struct {
	Message    *CustomMessage
	CustomType string
	CustomData any
}

type TurnEndEvent struct {
	TurnIndex   int
	Message     ai.Message
	ToolResults []ai.Message
}

type AgentBeforeSettleEvent struct {
	Messages []ai.Message
}

type BoundaryResult struct {
	Entries  []BoundaryDraftEntry
	Continue bool
}

type AgentEndEvent struct {
	Messages []ai.Message
}

type AgentSettledEvent struct {
	Aborted bool
}

type UserBashEvent struct {
	Command            string
	ExcludeFromContext bool
	Cwd                string
}

type UserBashResult struct {
	Handled  bool
	Output   string
	ExitCode int
	Cancelled bool
	Truncated bool
	FullOutputPath string
}

// API is Pi's ExtensionAPI passed to every extension factory (`func(pi extensions.API) error`).
type API interface {
	// Lifecycle & Agent Hooks
	OnSessionStart(fn func(ctx Context, ev SessionStartEvent) error)
	OnSessionBeforeSwitch(fn func(ctx Context, ev SessionBeforeSwitchEvent) (*SessionBeforeSwitchResult, error))
	OnSessionSwitch(fn func(ctx Context, ev SessionSwitchEvent) error)
	OnSessionBeforeFork(fn func(ctx Context, ev SessionBeforeForkEvent) (*SessionBeforeForkResult, error))
	OnSessionFork(fn func(ctx Context, ev SessionForkEvent) error)
	OnSessionBeforeCompact(fn func(ctx Context, ev SessionBeforeCompactEvent) (*SessionBeforeCompactResult, error))
	OnSessionCompact(fn func(ctx Context, ev SessionCompactEvent) error)
	OnSessionBeforeTree(fn func(ctx Context, ev SessionBeforeTreeEvent) (*SessionBeforeTreeResult, error))
	OnSessionTree(fn func(ctx Context, ev SessionTreeEvent) error)
	OnSessionShutdown(fn func(ctx Context, ev SessionShutdownEvent) error)
	OnResourcesDiscover(fn func(ctx Context, ev ResourcesDiscoverEvent) (*ResourcesDiscoverResult, error))
	OnInput(fn func(ctx Context, ev InputEvent) (*InputEventResult, error))
	OnBeforeAgentStart(fn func(ctx Context, ev BeforeAgentStartEvent) (*BeforeAgentStartResult, error))
	OnAgentStart(fn func(ctx Context, ev AgentStartEvent) error)
	OnTurnStart(fn func(ctx Context, ev TurnStartEvent) error)
	OnContext(fn func(ctx Context, ev ContextEvent) ([]ai.Message, error))
	OnBeforeProviderRequest(fn func(ctx Context, payload any) (any, error))
	OnMessageStart(fn func(ctx Context, ev MessageEvent) error)
	OnMessageUpdate(fn func(ctx Context, ev MessageUpdateEvent) error)
	OnMessageEnd(fn func(ctx Context, ev MessageEvent) (*ai.Message, error))
	OnToolCall(fn func(ctx Context, ev ToolCallEvent) (*ToolCallResult, error))
	OnToolExecutionStart(fn func(ctx Context, ev ToolExecutionEvent) error)
	OnToolExecutionUpdate(fn func(ctx Context, ev ToolExecutionEvent) error)
	OnToolExecutionEnd(fn func(ctx Context, ev ToolExecutionEvent) error)
	OnToolResult(fn func(ctx Context, ev ToolResultEvent) (*ToolResultPatch, error))
	OnTurnEnd(fn func(ctx Context, ev TurnEndEvent) (*BoundaryResult, error))
	OnAgentBeforeSettle(fn func(ctx Context, ev AgentBeforeSettleEvent) (*BoundaryResult, error))
	OnAgentEnd(fn func(ctx Context, ev AgentEndEvent) error)
	OnAgentSettled(fn func(ctx Context, ev AgentSettledEvent) error)
	OnUserBash(fn func(ctx Context, ev UserBashEvent) (*UserBashResult, error))
	OnMCPServersChange(fn func(ctx Context) error)

	// Tool, Command, Flag, Provider & MCP Registration
	RegisterTool(tool ToolDefinition)
	RegisterCommand(name string, cmd CommandDefinition)
	RegisterFlag(name string, flag FlagDefinition)
	GetFlag(name string) (any, bool)
	RegisterProvider(provider ai.Provider)
	UnregisterProvider(id string)
	RegisterVirtualModel(def ai.VirtualModelDefinition)
	UnregisterVirtualModel(provider, id string)
	RegisterMCPServer(name string, cfg MCPServerRegistration)
	UnregisterMCPServer(name string)

	// Session & Agent Control Actions
	SendMessage(msg CustomMessage, opts *SendMessageOptions)
	SendUserMessage(content any, opts *SendUserMessageOptions)
	AppendEntry(customType string, data any)
	AppendUsage(record UsageRecord)
	SetSessionName(name string)
	GetSessionName() string
	SetLabel(entryID, label string)
	GetActiveTools() []string
	GetAllTools() []ToolInfo
	SetActiveTools(toolNames []string)
	RefreshTools()
	GetCommands() []SlashCommandInfo
	SetModel(provider, modelID string) (bool, error)
	GetThinkingLevel() ai.ThinkingLevel
	SetThinkingLevel(level ai.ThinkingLevel)

	// Shared Utilities
	Events() *EventBus
	Exec(ctx context.Context, command string, args []string, cwd string) (ExecResult, error)
}

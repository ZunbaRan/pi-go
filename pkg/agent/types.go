// Package agent implements the stateful Agent and multi-turn tool execution loop
// (matching @earendil-works/pi-agent-core v1.9.0).
package agent

import (
	"context"
	"time"

	"pi-go/pkg/ai"
)

// ToolExecutionMode controls whether multiple tool calls in a single assistant
// message run one-by-one or concurrently.
type ToolExecutionMode string

const (
	ToolExecutionParallel   ToolExecutionMode = "parallel"
	ToolExecutionSequential ToolExecutionMode = "sequential"
)

// QueueMode controls how queued steering or follow-up messages drain.
type QueueMode string

const (
	QueueAll         QueueMode = "all"
	QueueOneAtATime  QueueMode = "one-at-a-time"
)

// ToolExposure controls how a tool is exposed to the model and Codemode.
type ToolExposure string

const (
	ExposureDirect    ToolExposure = "direct"
	ExposureCodemode  ToolExposure = "codemode"
	ExposureDeferred  ToolExposure = "deferred"
	ExposureModelOnly ToolExposure = "model-only"
	ExposureHidden    ToolExposure = "hidden"
)

// ToolNamespace groups tools (e.g. an MCP server) for Codemode & tool_search.
type ToolNamespace struct {
	Name         string   `json:"name"`
	Aliases      []string `json:"aliases,omitempty"`
	Description  string   `json:"description,omitempty"`
	Instructions string   `json:"instructions,omitempty"`
}

// ToolResult holds the final or partial outcome returned by an AgentTool.
type ToolResult struct {
	Content           []ai.ContentBlock `json:"content"`
	Details           any               `json:"details,omitempty"`
	StructuredContent any               `json:"structuredContent,omitempty"`
	Usage             *ai.Usage         `json:"usage,omitempty"`
	IsError           bool              `json:"isError,omitempty"`
	Terminate         bool              `json:"terminate,omitempty"`
}

// TextToolResult creates a simple text ToolResult.
func TextToolResult(text string) ToolResult {
	return ToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(text)},
	}
}

// ErrorToolResult creates an error ToolResult.
func ErrorToolResult(msg string) ToolResult {
	return ToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(msg)},
		Details: map[string]any{},
		IsError: true,
	}
}

// ToolUpdateCallback streams partial execution updates from long-running tools.
type ToolUpdateCallback func(partial ToolResult)

// ToolCallOutcome captures the finalized result of a single tool invocation.
type ToolCallOutcome struct {
	ToolCall   ai.ContentBlock
	Result     ToolResult
	IsError    bool
	DurationMs int64
}

// ExecuteNestedToolFn allows tools (such as codemode) to invoke other tools
// through the exact same validation + hook pipeline.
type ExecuteNestedToolFn func(ctx context.Context, name string, args map[string]any) (ToolCallOutcome, error)

// ToolCallContext provides ambient runtime state to tool implementations.
type ToolCallContext struct {
	Cwd         string
	Env         map[string]string
	Model       ai.Model
	Thinking    ai.ThinkingLevel
	SessionID   string
	SessionFile string
	Caller      string // "model" (default) or "tools" (nested programmatic call, e.g. codemode)
	Tools       []Tool // Callable tools for nested execution (e.g. codemode)
	ExecuteTool ExecuteNestedToolFn
}

// Tool defines an executable tool registered with the agent runtime.
type Tool struct {
	Name                string
	Label               string
	Description         string
	PromptSnippet       string
	PromptGuidelines    []string
	Parameters          map[string]any
	OutputSchema        map[string]any
	ConstrainedSampling map[string]any
	Exposure            ToolExposure // Defaults to ExposureDirect if empty
	Namespace           *ToolNamespace
	ExecutionMode       ToolExecutionMode
	PrepareArguments    func(args map[string]any) map[string]any
	// Subject optionally extracts a compact (<1 KB JSON) summary of what a tool
	// call acted on (e.g. {"path": "..."} for write/edit) so UIs can render
	// modified files from nested codemode scripts even when raw args were truncated.
	Subject func(args map[string]any, outcome ToolCallOutcome) map[string]any
	Execute func(ctx context.Context, toolCallID string, params map[string]any, onUpdate ToolUpdateCallback, callCtx *ToolCallContext) (ToolResult, error)
}

// Declaration returns the LLM-facing ToolDeclaration for t.
func (t Tool) Declaration() ai.ToolDeclaration {
	params := t.Parameters
	if params == nil {
		params = map[string]any{"type": "object", "properties": map[string]any{}}
	}
	return ai.ToolDeclaration{
		Name:                t.Name,
		Description:         t.Description,
		Parameters:          params,
		ConstrainedSampling: t.ConstrainedSampling,
	}
}

// AgentContext is the snapshot passed into RunLoop.
type AgentContext struct {
	Messages []ai.Message
	Tools    []Tool
}

// BeforeToolCallContext is passed to BeforeToolCall hooks.
type BeforeToolCallContext struct {
	AssistantMessage  ai.Message
	ToolCall          ai.ContentBlock
	Args              map[string]any
	Context           AgentContext
	ParentToolCallID  string
}

// BeforeToolCallResult optionally blocks execution of a tool call.
type BeforeToolCallResult struct {
	Block     bool
	Reason    string
	Terminate bool
}

// AfterToolCallContext is passed to AfterToolCall hooks.
type AfterToolCallContext struct {
	AssistantMessage ai.Message
	ToolCall         ai.ContentBlock
	Args             map[string]any
	Result           ToolResult
	IsError          bool
	Context          AgentContext
	ParentToolCallID string
}

// AfterToolCallResult selectively overrides fields on an executed ToolResult.
type AfterToolCallResult struct {
	Content              []ai.ContentBlock
	HasContent           bool
	Details              any
	HasDetails           bool
	StructuredContent    any
	HasStructuredContent bool
	IsError              *bool
	Usage                *ai.Usage
	Terminate            *bool
}

// TurnContext describes a completed assistant turn and its tool results.
type TurnContext struct {
	Message     ai.Message
	ToolResults []ai.Message
	Context     AgentContext
	NewMessages []ai.Message
}

// TurnAction controls explicit continuation or early stop in FinishTurn.
type TurnAction string

const (
	TurnActionDefault  TurnAction = ""
	TurnActionContinue TurnAction = "continue"
	TurnActionEnd      TurnAction = "end"
)

// LoopTurnUpdate replaces context/model/thinking or injects messages before the next turn.
type LoopTurnUpdate struct {
	Context       *AgentContext
	Messages      []ai.Message
	Model         *ai.Model
	ThinkingLevel *ai.ThinkingLevel
}

// PrepareRequestContext is passed to PrepareRequest immediately before each LLM request.
type PrepareRequestContext struct {
	Context       AgentContext
	Model         ai.Model
	ThinkingLevel ai.ThinkingLevel
}

// RequestUpdate optionally replaces Context, Model, or ThinkingLevel for the upcoming request.
type RequestUpdate struct {
	Context       *AgentContext
	Model         *ai.Model
	ThinkingLevel *ai.ThinkingLevel
}

// LoopConfig configures a single AgentLoop execution.
type LoopConfig struct {
	Model              ai.Model
	Reasoning          ai.ThinkingLevel
	APIKey             string
	Env                map[string]string
	Headers            map[string]string
	Temperature        *float64
	MaxTokens          int
	SessionID          string
	Timeout            time.Duration
	MaxRetries         int
	ToolExecution      ToolExecutionMode
	StreamFn           ai.StreamFn
	ConvertToLLM       func(ctx context.Context, messages []ai.Message) []ai.Message
	TransformContext   func(ctx context.Context, messages []ai.Message) []ai.Message
	GetAPIKey          func(ctx context.Context, provider string) string
	PrepareRequest     func(ctx context.Context, req PrepareRequestContext) *RequestUpdate
	PrepareNextTurn    func(ctx context.Context, turn TurnContext) *LoopTurnUpdate
	FinishTurn         func(ctx context.Context, turn TurnContext) TurnAction
	GetSteering        func() []ai.Message
	GetFollowUp        func() []ai.Message
	BeforeToolCall     func(ctx context.Context, bctx BeforeToolCallContext) *BeforeToolCallResult
	AfterToolCall      func(ctx context.Context, actx AfterToolCallContext) *AfterToolCallResult
	MakeToolCallCtx    func(toolCallID string, current AgentContext, model ai.Model, thinking ai.ThinkingLevel) *ToolCallContext

	// DeferToolCall is asked right before a tool call is launched (before its BeforeToolCall hook)
	// and may skip it: with skip == true the call is not executed and a skipped tool result carrying
	// skippedOutput (or SkippedToolCallText when empty) is recorded for it, so every tool call of
	// the assistant message still has a result and the transcript stays valid.
	DeferToolCall func(ctx context.Context, call ai.ContentBlock) (skip bool, skippedOutput string)
	// SkipRemainingToolsOnSteer makes sequential tool execution ask GetSteering before each tool
	// call it has not started yet. Once steering messages are queued, that call and the rest of the
	// batch are skipped and the steering messages are delivered right after the tool results.
	SkipRemainingToolsOnSteer bool
	// MaxTurns optionally caps the number of tool-executing rounds in one run.
	// When > 0 and reached, the round that hits MaxTurns finishes its tools and
	// ends the run cleanly (calling OnMaxTurnsReached if set) instead of looping forever.
	MaxTurns          int
	OnMaxTurnsReached func(turns int)
	// OnToolCallSettled is optionally invoked as soon as each individual tool call
	// (including in a parallel batch) finishes, enabling crash-safe incremental
	// receipt persistence before waiting for sibling tools.
	OnToolCallSettled func(msg ai.Message)
	// ToolNotFoundMessage may supply the error text for a call of a tool that is not in the model's
	// tool set (for example one only codemode scripts reach). An empty result keeps "Tool X not found".
	ToolNotFoundMessage func(toolName string) string
}

// SkippedToolCallText is the default output of a tool call skipped because the user queued a message.
const SkippedToolCallText = "Skipped due to queued user message."

// EventType names an AgentEvent.
type EventType string

const (
	EventAgentStart          EventType = "agent_start"
	EventAgentEnd            EventType = "agent_end"
	EventTurnStart           EventType = "turn_start"
	EventTurnEnd             EventType = "turn_end"
	EventMessageStart        EventType = "message_start"
	EventMessageUpdate       EventType = "message_update"
	EventMessageEnd          EventType = "message_end"
	EventToolExecutionStart  EventType = "tool_execution_start"
	EventToolExecutionUpdate EventType = "tool_execution_update"
	EventToolExecutionEnd    EventType = "tool_execution_end"
)

// Event represents a lifecycle event emitted by AgentLoop and Agent.
type Event struct {
	Type                  EventType                 `json:"type"`
	Message               *ai.Message               `json:"message,omitempty"`
	Messages              []ai.Message              `json:"messages,omitempty"`
	ToolResults           []ai.Message              `json:"toolResults,omitempty"`
	AssistantMessageEvent *ai.AssistantMessageEvent `json:"assistantMessageEvent,omitempty"`
	ToolCallID            string                    `json:"toolCallId,omitempty"`
	ParentToolCallID      string                    `json:"parentToolCallId,omitempty"`
	ToolName              string                    `json:"toolName,omitempty"`
	Args                  any                       `json:"args,omitempty"`
	PartialResult         *ToolResult               `json:"partialResult,omitempty"`
	Result                *ToolResult               `json:"result,omitempty"`
	IsError               bool                      `json:"isError,omitempty"`
	DurationMs            *int64                    `json:"durationMs,omitempty"`
}

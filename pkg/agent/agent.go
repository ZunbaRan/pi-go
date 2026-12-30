package agent

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"time"

	"pi-go/pkg/ai"
)

// Options configures a stateful Agent instance.
type Options struct {
	InitialSystemPrompt string
	InitialModel        ai.Model
	InitialThinking     ai.ThinkingLevel
	InitialTools        []Tool
	InitialMessages     []ai.Message
	StreamFn            ai.StreamFn
	ConvertToLLM        func(ctx context.Context, messages []ai.Message) []ai.Message
	TransformContext    func(ctx context.Context, messages []ai.Message) []ai.Message
	GetAPIKey           func(ctx context.Context, provider string) string
	PrepareRequest      func(ctx context.Context, req PrepareRequestContext) *RequestUpdate
	PrepareNextTurn     func(ctx context.Context, turn TurnContext) *LoopTurnUpdate
	FinishTurn          func(ctx context.Context, turn TurnContext) TurnAction
	BeforeToolCall      func(ctx context.Context, bctx BeforeToolCallContext) *BeforeToolCallResult
	AfterToolCall       func(ctx context.Context, actx AfterToolCallContext) *AfterToolCallResult
	MakeToolCallCtx     func(toolCallID string, current AgentContext, model ai.Model, thinking ai.ThinkingLevel) *ToolCallContext
	SteeringMode        QueueMode
	FollowUpMode        QueueMode
	ToolExecution       ToolExecutionMode
	SessionID           string
	Env                 map[string]string
	Headers             map[string]string
	MaxTokens           int
	Timeout             time.Duration
	MaxRetries          int

	// DeferToolCall, SkipRemainingToolsOnSteer, MaxTurns, OnMaxTurnsReached, OnToolCallSettled,
	// and ToolNotFoundMessage are passed to LoopConfig as is.
	DeferToolCall             func(ctx context.Context, call ai.ContentBlock) (skip bool, skippedOutput string)
	SkipRemainingToolsOnSteer bool
	MaxTurns                  int
	OnMaxTurnsReached         func(turns int)
	OnToolCallSettled         func(msg ai.Message)
	ToolNotFoundMessage       func(toolName string) string
}

// Subscriber receives ordered AgentEvents synchronously during run lifecycle.
type Subscriber func(ev Event)

// Agent manages conversation state, tool set, steering/follow-up queues,
// abort cancellation, and event subscriptions (matching @earendil-works/pi-agent-core Agent).
type Agent struct {
	mu sync.Mutex

	model            ai.Model
	thinkingLevel    ai.ThinkingLevel
	tools            []Tool
	messages         []ai.Message
	isStreaming      bool
	streamingMessage *ai.Message
	pendingToolCalls map[string]bool
	errorMessage     string

	steeringQueue []ai.Message
	followUpQueue []ai.Message
	steeringMode  QueueMode
	followUpMode  QueueMode
	toolExecution ToolExecutionMode

	cancelRun context.CancelFunc
	idleCh    chan struct{}

	nextSubID   int
	subscribers map[int]Subscriber

	opts Options
}

// New creates a new stateful Agent.
func New(opts Options) *Agent {
	thinking := opts.InitialThinking
	if thinking == "" {
		thinking = ai.ThinkingOff
	}
	steerMode := opts.SteeringMode
	if steerMode == "" {
		steerMode = QueueOneAtATime
	}
	followMode := opts.FollowUpMode
	if followMode == "" {
		followMode = QueueOneAtATime
	}
	execMode := opts.ToolExecution
	if execMode == "" {
		execMode = ToolExecutionParallel
	}

	var initMsgs []ai.Message
	if opts.InitialMessages != nil {
		initMsgs = make([]ai.Message, len(opts.InitialMessages))
		for i, m := range opts.InitialMessages {
			initMsgs[i] = m.Clone()
		}
	} else if opts.InitialSystemPrompt != "" || len(opts.InitialTools) > 0 {
		decls := make([]ai.ToolDeclaration, len(opts.InitialTools))
		for i, t := range opts.InitialTools {
			decls[i] = t.Declaration()
		}
		if head := ai.CreateInitialSystemMessage(opts.InitialSystemPrompt, decls); head != nil {
			initMsgs = []ai.Message{*head}
		}
	}

	return &Agent{
		model:            opts.InitialModel,
		thinkingLevel:    thinking,
		tools:            slices.Clone(opts.InitialTools),
		messages:         initMsgs,
		pendingToolCalls: make(map[string]bool),
		steeringMode:     steerMode,
		followUpMode:     followMode,
		toolExecution:    execMode,
		subscribers:      make(map[int]Subscriber),
		opts:             opts,
	}
}

// Subscribe registers a listener and returns an unsubscribe function.
func (a *Agent) Subscribe(fn Subscriber) func() {
	a.mu.Lock()
	a.nextSubID++
	id := a.nextSubID
	a.subscribers[id] = fn
	a.mu.Unlock()
	return func() {
		a.mu.Lock()
		delete(a.subscribers, id)
		a.mu.Unlock()
	}
}

// Model returns the active model.
func (a *Agent) Model() ai.Model {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.model
}

// SetModel updates the active model for subsequent turns.
func (a *Agent) SetModel(m ai.Model) {
	a.mu.Lock()
	a.model = m
	a.mu.Unlock()
}

// ThinkingLevel returns the active thinking level.
func (a *Agent) ThinkingLevel() ai.ThinkingLevel {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.thinkingLevel
}

// SetThinkingLevel updates the active thinking level.
func (a *Agent) SetThinkingLevel(lvl ai.ThinkingLevel) {
	a.mu.Lock()
	a.thinkingLevel = lvl
	a.mu.Unlock()
}

// Tools returns a shallow copy of currently executable/declared tools.
func (a *Agent) Tools() []Tool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return slices.Clone(a.tools)
}

// SetTools updates the active tools slice.
func (a *Agent) SetTools(tools []Tool) {
	a.mu.Lock()
	a.tools = slices.Clone(tools)
	a.mu.Unlock()
}

// Messages returns a copy of the current conversation transcript.
func (a *Agent) Messages() []ai.Message {
	a.mu.Lock()
	defer a.mu.Unlock()
	out := make([]ai.Message, len(a.messages))
	for i, m := range a.messages {
		out[i] = m.Clone()
	}
	return out
}

// ReplaceMessages replaces the conversation transcript.
func (a *Agent) ReplaceMessages(msgs []ai.Message) {
	a.mu.Lock()
	cp := make([]ai.Message, len(msgs))
	for i, m := range msgs {
		cp[i] = m.Clone()
	}
	a.messages = cp
	a.mu.Unlock()
}

// AppendMessage appends a single message to the transcript.
func (a *Agent) AppendMessage(m ai.Message) {
	a.mu.Lock()
	a.messages = append(a.messages, m.Clone())
	a.mu.Unlock()
}

// SystemPrompt returns the replayed system prompt from the transcript.
func (a *Agent) SystemPrompt() string {
	a.mu.Lock()
	msgs := slices.Clone(a.messages)
	a.mu.Unlock()
	return ai.GetCurrentSystemPrompt(msgs)
}

// IsStreaming reports whether a prompt or continuation run is active.
func (a *Agent) IsStreaming() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.isStreaming
}

// SteeringMode returns the current steering queue drain mode.
func (a *Agent) SteeringMode() QueueMode {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.steeringMode
}

// SetSteeringMode sets the steering queue drain mode.
func (a *Agent) SetSteeringMode(m QueueMode) {
	a.mu.Lock()
	a.steeringMode = m
	a.mu.Unlock()
}

// FollowUpMode returns the current follow-up queue drain mode.
func (a *Agent) FollowUpMode() QueueMode {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.followUpMode
}

// SetFollowUpMode sets the follow-up queue drain mode.
func (a *Agent) SetFollowUpMode(m QueueMode) {
	a.mu.Lock()
	a.followUpMode = m
	a.mu.Unlock()
}

// Steer enqueues a steering message to be injected after the current turn's tool calls.
func (a *Agent) Steer(m ai.Message) {
	a.mu.Lock()
	a.steeringQueue = append(a.steeringQueue, m.Clone())
	a.mu.Unlock()
}

// FollowUp enqueues a follow-up message to run once the agent would otherwise stop.
func (a *Agent) FollowUp(m ai.Message) {
	a.mu.Lock()
	a.followUpQueue = append(a.followUpQueue, m.Clone())
	a.mu.Unlock()
}

// ClearAllQueues clears both steering and follow-up queues.
func (a *Agent) ClearAllQueues() (steering, followUp []ai.Message) {
	a.mu.Lock()
	steering = a.steeringQueue
	followUp = a.followUpQueue
	a.steeringQueue = nil
	a.followUpQueue = nil
	a.mu.Unlock()
	return steering, followUp
}

// PendingMessageCount returns total queued steering + follow-up messages.
func (a *Agent) PendingMessageCount() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.steeringQueue) + len(a.followUpQueue)
}

// Abort cancels the active run, if any.
func (a *Agent) Abort() {
	a.mu.Lock()
	cancel := a.cancelRun
	a.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// WaitForIdle blocks until no run is active.
func (a *Agent) WaitForIdle(ctx context.Context) error {
	a.mu.Lock()
	ch := a.idleCh
	streaming := a.isStreaming
	a.mu.Unlock()
	if !streaming || ch == nil {
		return nil
	}
	select {
	case <-ch:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Reset clears conversation messages, queues, and error state.
func (a *Agent) Reset() {
	a.mu.Lock()
	a.messages = nil
	a.steeringQueue = nil
	a.followUpQueue = nil
	a.pendingToolCalls = make(map[string]bool)
	a.streamingMessage = nil
	a.errorMessage = ""
	a.mu.Unlock()
}

// SetEnv updates an environment variable passed to provider requests.
func (a *Agent) SetEnv(k, v string) {
	a.mu.Lock()
	if a.opts.Env == nil {
		a.opts.Env = make(map[string]string)
	}
	a.opts.Env[k] = v
	a.mu.Unlock()
}

func (a *Agent) drainSteering() []ai.Message {
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.steeringQueue) == 0 {
		return nil
	}
	if a.steeringMode == QueueOneAtATime {
		first := a.steeringQueue[0]
		a.steeringQueue = a.steeringQueue[1:]
		return []ai.Message{first}
	}
	all := a.steeringQueue
	a.steeringQueue = nil
	return all
}

func (a *Agent) drainFollowUp() []ai.Message {
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.followUpQueue) == 0 {
		return nil
	}
	if a.followUpMode == QueueOneAtATime {
		first := a.followUpQueue[0]
		a.followUpQueue = a.followUpQueue[1:]
		return []ai.Message{first}
	}
	all := a.followUpQueue
	a.followUpQueue = nil
	return all
}

// Prompt starts a new agent run with the given prompt messages and blocks until the run settles.
func (a *Agent) Prompt(ctx context.Context, prompts ...ai.Message) ([]ai.Message, error) {
	return a.executeRun(ctx, prompts, false)
}

// PromptText starts a new agent run with a single user text message.
func (a *Agent) PromptText(ctx context.Context, text string) ([]ai.Message, error) {
	return a.Prompt(ctx, ai.NewUserTextMessage(text))
}

// Continue resumes the agent loop from the current transcript (e.g. for retries).
func (a *Agent) Continue(ctx context.Context) ([]ai.Message, error) {
	return a.executeRun(ctx, nil, true)
}

func (a *Agent) executeRun(parentCtx context.Context, prompts []ai.Message, isContinue bool) ([]ai.Message, error) {
	a.mu.Lock()
	if a.isStreaming {
		a.mu.Unlock()
		return nil, fmt.Errorf("Agent is already processing a prompt. Use Steer() or FollowUp() to queue messages.")
	}
	runCtx, cancel := context.WithCancel(parentCtx)
	idleCh := make(chan struct{})
	a.isStreaming = true
	a.cancelRun = cancel
	a.idleCh = idleCh
	a.errorMessage = ""
	a.streamingMessage = nil
	a.pendingToolCalls = make(map[string]bool)

	snapCtx := AgentContext{
		Messages: slices.Clone(a.messages),
		Tools:    slices.Clone(a.tools),
	}
	cfg := a.buildLoopConfigLocked()
	a.mu.Unlock()

	defer func() {
		cancel()
		a.mu.Lock()
		a.isStreaming = false
		a.streamingMessage = nil
		a.pendingToolCalls = make(map[string]bool)
		a.cancelRun = nil
		close(idleCh)
		a.mu.Unlock()
	}()

	emit := func(ev Event) {
		a.onInternalEvent(ev)
		a.mu.Lock()
		subs := make([]Subscriber, 0, len(a.subscribers))
		for _, fn := range a.subscribers {
			subs = append(subs, fn)
		}
		a.mu.Unlock()
		for _, fn := range subs {
			fn(ev)
		}
	}

	if isContinue {
		return RunAgentLoopContinue(runCtx, snapCtx, cfg, emit)
	}
	return RunAgentLoop(runCtx, prompts, snapCtx, cfg, emit), nil
}

func (a *Agent) buildLoopConfigLocked() LoopConfig {
	var envCopy map[string]string
	if len(a.opts.Env) > 0 {
		envCopy = make(map[string]string, len(a.opts.Env))
		for k, v := range a.opts.Env {
			envCopy[k] = v
		}
	}
	return LoopConfig{
		Model:            a.model,
		Reasoning:        a.thinkingLevel,
		Env:              envCopy,
		Headers:          a.opts.Headers,
		MaxTokens:        a.opts.MaxTokens,
		SessionID:        a.opts.SessionID,
		Timeout:          a.opts.Timeout,
		MaxRetries:       a.opts.MaxRetries,
		ToolExecution:    a.toolExecution,
		StreamFn:         a.opts.StreamFn,
		ConvertToLLM:     a.opts.ConvertToLLM,
		TransformContext: a.opts.TransformContext,
		GetAPIKey:        a.opts.GetAPIKey,
		PrepareRequest: func(ctx context.Context, req PrepareRequestContext) *RequestUpdate {
			// Pick up dynamic tool/model/thinking changes made on Agent mid-run (e.g. tool_search).
			a.mu.Lock()
			latestTools := slices.Clone(a.tools)
			latestModel := a.model
			latestThinking := a.thinkingLevel
			a.mu.Unlock()

			nextCtx := AgentContext{
				Messages: req.Context.Messages,
				Tools:    latestTools,
			}
			upd := &RequestUpdate{
				Context:       &nextCtx,
				Model:         &latestModel,
				ThinkingLevel: &latestThinking,
			}
			if a.opts.PrepareRequest != nil {
				if custom := a.opts.PrepareRequest(ctx, PrepareRequestContext{
					Context:       nextCtx,
					Model:         latestModel,
					ThinkingLevel: latestThinking,
				}); custom != nil {
					if custom.Context != nil {
						upd.Context = custom.Context
					}
					if custom.Model != nil {
						upd.Model = custom.Model
					}
					if custom.ThinkingLevel != nil {
						upd.ThinkingLevel = custom.ThinkingLevel
					}
				}
			}
			return upd
		},
		PrepareNextTurn: a.opts.PrepareNextTurn,
		FinishTurn:      a.opts.FinishTurn,
		GetSteering:     a.drainSteering,
		GetFollowUp:     a.drainFollowUp,
		BeforeToolCall:  a.opts.BeforeToolCall,
		AfterToolCall:   a.opts.AfterToolCall,
		MakeToolCallCtx: a.opts.MakeToolCallCtx,

		DeferToolCall:             a.opts.DeferToolCall,
		SkipRemainingToolsOnSteer: a.opts.SkipRemainingToolsOnSteer,
		MaxTurns:                  a.opts.MaxTurns,
		OnMaxTurnsReached:         a.opts.OnMaxTurnsReached,
		OnToolCallSettled:         a.opts.OnToolCallSettled,
		ToolNotFoundMessage:       a.opts.ToolNotFoundMessage,
	}
}

func (a *Agent) onInternalEvent(ev Event) {
	a.mu.Lock()
	defer a.mu.Unlock()
	switch ev.Type {
	case EventMessageStart:
		if ev.Message != nil && ev.Message.Role == ai.RoleAssistant {
			m := ev.Message.Clone()
			a.streamingMessage = &m
		}
	case EventMessageUpdate:
		if ev.Message != nil {
			m := ev.Message.Clone()
			a.streamingMessage = &m
		}
	case EventMessageEnd:
		if ev.Message != nil {
			m := ev.Message.Clone()
			a.streamingMessage = nil
			a.messages = append(a.messages, m)
			if m.Role == ai.RoleAssistant && (m.StopReason == ai.StopError || m.StopReason == ai.StopAborted) {
				a.errorMessage = m.ErrorMessage
			}
		}
	case EventToolExecutionStart:
		if ev.ParentToolCallID == "" {
			a.pendingToolCalls[ev.ToolCallID] = true
		}
	case EventToolExecutionEnd:
		if ev.ParentToolCallID == "" {
			delete(a.pendingToolCalls, ev.ToolCallID)
		}
	}
}

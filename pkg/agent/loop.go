package agent

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"time"

	"pi-go/pkg/ai"
)

// EmitFn receives ordered lifecycle events from RunAgentLoop.
type EmitFn func(ev Event)

// DefaultConvertToLLM filters transcript messages down to LLM-understood messages
// and converts custom/bash/compaction/branchSummary messages into user messages
// (matching pi-coding-agent's core/messages.js convertToLlm).
func DefaultConvertToLLM(_ context.Context, messages []ai.Message) []ai.Message {
	out := make([]ai.Message, 0, len(messages))
	for _, m := range messages {
		switch m.Role {
		case ai.RoleSystem, ai.RoleUser, ai.RoleAssistant, ai.RoleToolResult:
			out = append(out, m)
		case ai.RoleCustom:
			if m.ContentIsBlocks {
				out = append(out, ai.Message{
					Role:            ai.RoleUser,
					Content:         slices.Clone(m.Content),
					ContentIsBlocks: true,
					Timestamp:       m.Timestamp,
				})
			} else {
				out = append(out, ai.Message{
					Role:      ai.RoleUser,
					RawText:   m.RawText,
					Timestamp: m.Timestamp,
				})
			}
		case ai.RoleBashExecution:
			if m.ExcludeFromContext {
				continue
			}
			txt := fmt.Sprintf("Ran `%s`\n", m.Command)
			if m.Output != "" {
				txt += "```\n" + m.Output + "\n```"
			} else {
				txt += "(no output)"
			}
			if m.ExitCode != nil && *m.ExitCode != 0 {
				txt += fmt.Sprintf("\n(exit code %d)", *m.ExitCode)
			}
			out = append(out, ai.Message{
				Role:      ai.RoleUser,
				RawText:   txt,
				Timestamp: m.Timestamp,
			})
		case ai.RoleCompactionSummary:
			txt := "<summary>\n" + m.Summary + "\n</summary>"
			out = append(out, ai.Message{
				Role:      ai.RoleUser,
				RawText:   txt,
				Timestamp: m.Timestamp,
			})
		case ai.RoleBranchSummary:
			txt := "<branch-summary>\n" + m.Summary + "\n</branch-summary>"
			out = append(out, ai.Message{
				Role:      ai.RoleUser,
				RawText:   txt,
				Timestamp: m.Timestamp,
			})
		}
	}
	return out
}

// RunAgentLoop appends prompts to agentCtx, runs multi-turn tool calls, steering,
// and follow-up queues until settled, and returns all newly produced messages.
func RunAgentLoop(ctx context.Context, prompts []ai.Message, agentCtx AgentContext, cfg LoopConfig, emit EmitFn) []ai.Message {
	initialMessages := declareToolChanges(agentCtx, prompts)
	newMessages := append([]ai.Message(nil), initialMessages...)
	currentCtx := AgentContext{
		Messages: append(append([]ai.Message(nil), agentCtx.Messages...), initialMessages...),
		Tools:    append([]Tool(nil), agentCtx.Tools...),
	}

	emit(Event{Type: EventAgentStart})
	emit(Event{Type: EventTurnStart})
	for i := range initialMessages {
		m := initialMessages[i].Clone()
		emit(Event{Type: EventMessageStart, Message: &m})
		m2 := initialMessages[i].Clone()
		emit(Event{Type: EventMessageEnd, Message: &m2})
	}

	runLoop(ctx, &currentCtx, &newMessages, cfg, emit)
	return newMessages
}

// RunAgentLoopContinue continues an agent loop from existing context without adding
// a new prompt (used for retries and overflow recovery).
func RunAgentLoopContinue(ctx context.Context, agentCtx AgentContext, cfg LoopConfig, emit EmitFn) ([]ai.Message, error) {
	if len(agentCtx.Messages) == 0 {
		return nil, fmt.Errorf("Cannot continue: no messages in context")
	}
	if agentCtx.Messages[len(agentCtx.Messages)-1].Role == ai.RoleAssistant {
		return nil, fmt.Errorf("Cannot continue from message role: assistant")
	}
	var newMessages []ai.Message
	currentCtx := AgentContext{
		Messages: append([]ai.Message(nil), agentCtx.Messages...),
		Tools:    append([]Tool(nil), agentCtx.Tools...),
	}
	emit(Event{Type: EventAgentStart})
	emit(Event{Type: EventTurnStart})
	runLoop(ctx, &currentCtx, &newMessages, cfg, emit)
	return newMessages, nil
}

func runLoop(ctx context.Context, currentCtx *AgentContext, newMessages *[]ai.Message, initialCfg LoopConfig, emit EmitFn) {
	cfg := initialCfg
	if cfg.ConvertToLLM == nil {
		cfg.ConvertToLLM = DefaultConvertToLLM
	}

	var lastCompletedTurn *TurnContext
	explicitContinuation := false
	toolRounds := 0

	var pendingMessages []ai.Message
	if cfg.GetSteering != nil {
		pendingMessages = cfg.GetSteering()
	}

	for {
		hasMoreToolCalls := true

		for hasMoreToolCalls || len(pendingMessages) > 0 {
			var preparedMessages []ai.Message
			if lastCompletedTurn != nil {
				if cfg.PrepareNextTurn != nil {
					if nextSnap := cfg.PrepareNextTurn(ctx, *lastCompletedTurn); nextSnap != nil {
						if nextSnap.Context != nil {
							*currentCtx = *nextSnap.Context
						}
						preparedMessages = nextSnap.Messages
						if nextSnap.Model != nil {
							cfg.Model = *nextSnap.Model
						}
						if nextSnap.ThinkingLevel != nil {
							cfg.Reasoning = *nextSnap.ThinkingLevel
						}
					}
				}
				if len(pendingMessages) == 0 && cfg.GetSteering != nil {
					pendingMessages = cfg.GetSteering()
				}
				emit(Event{Type: EventTurnStart})
			}

			combined := make([]ai.Message, 0, len(preparedMessages)+len(pendingMessages))
			combined = append(combined, preparedMessages...)
			combined = append(combined, pendingMessages...)
			for _, msg := range declareToolChanges(*currentCtx, combined) {
				m1 := msg.Clone()
				emit(Event{Type: EventMessageStart, Message: &m1})
				m2 := msg.Clone()
				emit(Event{Type: EventMessageEnd, Message: &m2})
				currentCtx.Messages = append(currentCtx.Messages, msg)
				*newMessages = append(*newMessages, msg)
			}
			pendingMessages = nil

			if cfg.PrepareRequest != nil {
				reqThinking := cfg.Reasoning
				if reqThinking == "" {
					reqThinking = ai.ThinkingOff
				}
				if upd := cfg.PrepareRequest(ctx, PrepareRequestContext{
					Context:       *currentCtx,
					Model:         cfg.Model,
					ThinkingLevel: reqThinking,
				}); upd != nil {
					if upd.Context != nil {
						*currentCtx = *upd.Context
					}
					if upd.Model != nil {
						cfg.Model = *upd.Model
					}
					if upd.ThinkingLevel != nil {
						cfg.Reasoning = *upd.ThinkingLevel
					}
				}
			}

			// Ensure tool changes updated inside PrepareRequest are also declared if needed.
			if toolSync := declareToolChanges(*currentCtx, nil); len(toolSync) > 0 {
				for _, msg := range toolSync {
					m1 := msg.Clone()
					emit(Event{Type: EventMessageStart, Message: &m1})
					m2 := msg.Clone()
					emit(Event{Type: EventMessageEnd, Message: &m2})
					currentCtx.Messages = append(currentCtx.Messages, msg)
					*newMessages = append(*newMessages, msg)
				}
			}

			assistantMsg := streamAssistantResponse(ctx, currentCtx, cfg, emit)
			*newMessages = append(*newMessages, assistantMsg)

			if assistantMsg.StopReason == ai.StopError || assistantMsg.StopReason == ai.StopAborted {
				turn := TurnContext{
					Message:     assistantMsg,
					ToolResults: []ai.Message{},
					Context:     *currentCtx,
					NewMessages: *newMessages,
				}
				lastCompletedTurn = &turn
				if cfg.FinishTurn != nil {
					_ = cfg.FinishTurn(ctx, turn)
				}
				mCopy := assistantMsg.Clone()
				emit(Event{Type: EventTurnEnd, Message: &mCopy, ToolResults: []ai.Message{}})
				emit(Event{Type: EventAgentEnd, Messages: append([]ai.Message(nil), (*newMessages)...)})
				return
			}

			toolCalls := assistantMsg.ToolCalls()
			var toolResults []ai.Message
			// Steering messages a tool batch drained to skip its remaining calls: they must reach
			// the model on the next turn, so they are never dropped.
			var drainedSteering []ai.Message
			hasMoreToolCalls = false
			if len(toolCalls) > 0 {
				toolRounds++
				var batch toolBatchResult
				if assistantMsg.StopReason == ai.StopLength {
					batch = failToolCallsFromTruncatedMessage(toolCalls, emit)
				} else {
					batch = executeToolCalls(ctx, *currentCtx, assistantMsg, cfg, emit)
				}
				toolResults = batch.messages
				drainedSteering = batch.steering
				hasMoreToolCalls = !batch.terminate
				for _, tr := range toolResults {
					currentCtx.Messages = append(currentCtx.Messages, tr)
					*newMessages = append(*newMessages, tr)
				}
				if cfg.MaxTurns > 0 && toolRounds >= cfg.MaxTurns {
					turn := TurnContext{
						Message:     assistantMsg,
						ToolResults: toolResults,
						Context:     *currentCtx,
						NewMessages: *newMessages,
					}
					lastCompletedTurn = &turn
					if cfg.FinishTurn != nil {
						_ = cfg.FinishTurn(ctx, turn)
					}
					mCopy := assistantMsg.Clone()
					emit(Event{Type: EventTurnEnd, Message: &mCopy, ToolResults: append([]ai.Message(nil), toolResults...)})
					if cfg.OnMaxTurnsReached != nil {
						cfg.OnMaxTurnsReached(toolRounds)
					}
					emit(Event{Type: EventAgentEnd, Messages: append([]ai.Message(nil), (*newMessages)...)})
					return
				}
			}

			turn := TurnContext{
				Message:     assistantMsg,
				ToolResults: toolResults,
				Context:     *currentCtx,
				NewMessages: *newMessages,
			}
			lastCompletedTurn = &turn

			decision := TurnActionDefault
			if cfg.FinishTurn != nil {
				decision = cfg.FinishTurn(ctx, turn)
			}
			mCopy := assistantMsg.Clone()
			emit(Event{Type: EventTurnEnd, Message: &mCopy, ToolResults: append([]ai.Message(nil), toolResults...)})

			if decision == TurnActionEnd && len(drainedSteering) == 0 {
				emit(Event{Type: EventAgentEnd, Messages: append([]ai.Message(nil), (*newMessages)...)})
				return
			}
			explicitContinuation = decision == TurnActionContinue
			pendingMessages = drainedSteering
			if len(pendingMessages) == 0 && cfg.GetSteering != nil {
				pendingMessages = cfg.GetSteering()
			}
			if hasMoreToolCalls || len(pendingMessages) > 0 {
				explicitContinuation = false
			}
		}

		var followUp []ai.Message
		if cfg.GetFollowUp != nil {
			followUp = cfg.GetFollowUp()
		}
		if len(followUp) > 0 {
			explicitContinuation = false
			pendingMessages = followUp
			continue
		}
		if explicitContinuation {
			explicitContinuation = false
			continue
		}
		break
	}

	emit(Event{Type: EventAgentEnd, Messages: append([]ai.Message(nil), (*newMessages)...)})
}

func declareToolChanges(agentCtx AgentContext, pendingMessages []ai.Message) []ai.Message {
	systemIdx := -1
	for i := len(pendingMessages) - 1; i >= 0; i-- {
		if pendingMessages[i].Role == ai.RoleSystem {
			systemIdx = i
			break
		}
	}

	baseline := pendingMessages
	if systemIdx >= 0 {
		baseline = make([]ai.Message, len(pendingMessages))
		for i, m := range pendingMessages {
			if i == systemIdx {
				baseline[i] = withToolChanges(m, ai.ToolStateChanges{})
			} else {
				baseline[i] = m
			}
		}
	}

	combined := make([]ai.Message, 0, len(agentCtx.Messages)+len(baseline))
	combined = append(combined, agentCtx.Messages...)
	combined = append(combined, baseline...)

	currentDecls := make([]ai.ToolDeclaration, len(agentCtx.Tools))
	for i, t := range agentCtx.Tools {
		currentDecls[i] = t.Declaration()
	}
	changes := ai.GetToolStateChanges(ai.GetCurrentTools(combined), currentDecls)
	unchanged := len(changes.ToolsAdded) == 0 && len(changes.ToolsRemoved) == 0

	if systemIdx >= 0 {
		pending := pendingMessages[systemIdx]
		if unchanged && len(pending.ToolsAdded) == 0 && len(pending.ToolsRemoved) == 0 {
			return pendingMessages
		}
		out := make([]ai.Message, len(baseline))
		for i, m := range baseline {
			if i == systemIdx {
				out[i] = withToolChanges(pending, changes)
			} else {
				out[i] = m
			}
		}
		return out
	}

	if unchanged {
		return pendingMessages
	}

	update := withToolChanges(ai.NewSystemMessage(""), changes)
	insertIdx := len(pendingMessages)
	for i, m := range pendingMessages {
		if m.Role != ai.RoleSystem {
			insertIdx = i
			break
		}
	}
	out := make([]ai.Message, 0, len(pendingMessages)+1)
	out = append(out, pendingMessages[:insertIdx]...)
	out = append(out, update)
	out = append(out, pendingMessages[insertIdx:]...)
	return out
}

func withToolChanges(m ai.Message, changes ai.ToolStateChanges) ai.Message {
	cp := m.Clone()
	if len(changes.ToolsAdded) > 0 {
		cp.ToolsAdded = slices.Clone(changes.ToolsAdded)
	} else {
		cp.ToolsAdded = nil
	}
	if len(changes.ToolsRemoved) > 0 {
		cp.ToolsRemoved = slices.Clone(changes.ToolsRemoved)
	} else {
		cp.ToolsRemoved = nil
	}
	return cp
}

func streamAssistantResponse(ctx context.Context, currentCtx *AgentContext, cfg LoopConfig, emit EmitFn) ai.Message {
	messages := currentCtx.Messages
	if cfg.TransformContext != nil {
		messages = cfg.TransformContext(ctx, messages)
	}
	llmMessages := cfg.ConvertToLLM(ctx, messages)
	llmCtx := ai.TranscriptContext{Messages: llmMessages}

	resolvedKey := cfg.APIKey
	if cfg.GetAPIKey != nil {
		if k := cfg.GetAPIKey(ctx, cfg.Model.Provider); k != "" {
			resolvedKey = k
		}
	}

	reasoning := cfg.Reasoning
	if reasoning == "" {
		reasoning = ai.ThinkingOff
	}

	opts := ai.StreamOptions{
		APIKey:      resolvedKey,
		Env:         cfg.Env,
		Headers:     cfg.Headers,
		Temperature: cfg.Temperature,
		MaxTokens:   cfg.MaxTokens,
		Reasoning:   reasoning,
		SessionID:   cfg.SessionID,
		Timeout:     cfg.Timeout,
		MaxRetries:  cfg.MaxRetries,
	}

	response := cfg.StreamFn(ctx, cfg.Model, llmCtx, opts)

	addedPartial := false
	for ev := range response.Events() {
		switch ev.Type {
		case ai.AssistantEventStart:
			if ev.Partial != nil {
				p := ev.Partial.Clone()
				currentCtx.Messages = append(currentCtx.Messages, p)
				addedPartial = true
				pEmit := p.Clone()
				emit(Event{Type: EventMessageStart, Message: &pEmit})
			}
		case ai.AssistantEventTextStart, ai.AssistantEventTextDelta, ai.AssistantEventTextEnd,
			ai.AssistantEventThinkingStart, ai.AssistantEventThinkingDelta, ai.AssistantEventThinkingEnd,
			ai.AssistantEventToolCallStart, ai.AssistantEventToolCallDelta, ai.AssistantEventToolCallEnd:
			if ev.Partial != nil {
				p := ev.Partial.Clone()
				if !addedPartial {
					currentCtx.Messages = append(currentCtx.Messages, p)
					addedPartial = true
					pStart := p.Clone()
					emit(Event{Type: EventMessageStart, Message: &pStart})
				} else {
					currentCtx.Messages[len(currentCtx.Messages)-1] = p
				}
				pEmit := p.Clone()
				evCopy := ev
				emit(Event{
					Type:                  EventMessageUpdate,
					Message:               &pEmit,
					AssistantMessageEvent: &evCopy,
				})
			}
		case ai.AssistantEventDone, ai.AssistantEventError:
			// Handled right after loop via Result()
		}
	}

	finalMsg := response.Result()
	finalMsg.ThinkingLevel = reasoning
	if addedPartial {
		currentCtx.Messages[len(currentCtx.Messages)-1] = finalMsg
	} else {
		currentCtx.Messages = append(currentCtx.Messages, finalMsg)
		fStart := finalMsg.Clone()
		emit(Event{Type: EventMessageStart, Message: &fStart})
	}
	fEnd := finalMsg.Clone()
	emit(Event{Type: EventMessageEnd, Message: &fEnd})
	return finalMsg
}

type toolBatchResult struct {
	messages  []ai.Message
	terminate bool
	// steering holds messages drained from GetSteering while skipping the rest of the batch.
	steering []ai.Message
}

// skippedToolCallOutcome builds the result recorded for a tool call that was not executed.
func skippedToolCallOutcome(tc ai.ContentBlock, output string) ToolCallOutcome {
	if output == "" {
		output = SkippedToolCallText
	}
	return ToolCallOutcome{
		ToolCall: tc,
		Result: ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(output)},
			Details: map[string]any{"skipped": true},
			IsError: true,
		},
		IsError: true,
	}
}

func failToolCallsFromTruncatedMessage(toolCalls []ai.ContentBlock, emit EmitFn) toolBatchResult {
	msgs := make([]ai.Message, 0, len(toolCalls))
	for _, tc := range toolCalls {
		emit(Event{
			Type:       EventToolExecutionStart,
			ToolCallID: tc.ID,
			ToolName:   tc.Name,
			Args:       tc.Arguments,
		})
		res := ErrorToolResult(fmt.Sprintf(
			"Tool call %q was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.",
			tc.Name,
		))
		outcome := ToolCallOutcome{
			ToolCall: tc,
			Result:   res,
			IsError:  true,
		}
		emitToolExecutionEnd(outcome, "", emit)
		trMsg := createToolResultMessage(outcome, false)
		emitToolResultMessage(trMsg, emit)
		msgs = append(msgs, trMsg)
	}
	return toolBatchResult{messages: msgs, terminate: false}
}

func executeToolCalls(ctx context.Context, currentCtx AgentContext, assistantMsg ai.Message, cfg LoopConfig, emit EmitFn) toolBatchResult {
	toolCalls := assistantMsg.ToolCalls()
	hasSequential := cfg.ToolExecution == ToolExecutionSequential
	if !hasSequential {
		for _, tc := range toolCalls {
			if t, ok := findTool(currentCtx.Tools, tc.Name); ok && t.ExecutionMode == ToolExecutionSequential {
				hasSequential = true
				break
			}
		}
	}
	if hasSequential {
		return executeToolCallsSequential(ctx, currentCtx, assistantMsg, toolCalls, cfg, emit)
	}
	return executeToolCallsParallel(ctx, currentCtx, assistantMsg, toolCalls, cfg, emit)
}

func findTool(tools []Tool, name string) (Tool, bool) {
	for _, t := range tools {
		if t.Name == name {
			return t, true
		}
	}
	return Tool{}, false
}

type preparedCall struct {
	immediate   bool
	immResult   ToolResult
	immIsError  bool
	toolCall    ai.ContentBlock
	tool        Tool
	args        map[string]any
}

func prepareToolCall(
	ctx context.Context,
	currentCtx AgentContext,
	assistantMsg ai.Message,
	tc ai.ContentBlock,
	tools []Tool,
	beforeHook func(context.Context, BeforeToolCallContext) *BeforeToolCallResult,
	parentToolCallID string,
	notFoundMessage func(toolName string) string,
) preparedCall {
	tool, ok := findTool(tools, tc.Name)
	if !ok {
		msg := ""
		if notFoundMessage != nil {
			msg = notFoundMessage(tc.Name)
		}
		if msg == "" {
			msg = fmt.Sprintf("Tool %s not found", tc.Name)
		}
		return preparedCall{
			immediate:  true,
			immResult:  ErrorToolResult(msg),
			immIsError: true,
			toolCall:   tc,
		}
	}

	preparedTC := tc
	if tool.PrepareArguments != nil && tc.ArgumentsError == "" {
		preparedArgs := tool.PrepareArguments(tc.Arguments)
		preparedTC.Arguments = preparedArgs
	}

	validatedArgs, err := ai.ValidateToolArguments(tool.Name, tool.Parameters, preparedTC)
	if err != nil {
		return preparedCall{
			immediate:  true,
			immResult:  ErrorToolResult(err.Error()),
			immIsError: true,
			toolCall:   tc,
		}
	}

	if beforeHook != nil {
		br := beforeHook(ctx, BeforeToolCallContext{
			AssistantMessage: assistantMsg,
			ToolCall:         tc,
			Args:             validatedArgs,
			Context:          currentCtx,
			ParentToolCallID: parentToolCallID,
		})
		if ctx.Err() != nil {
			return preparedCall{
				immediate:  true,
				immResult:  ErrorToolResult("Operation aborted"),
				immIsError: true,
				toolCall:   tc,
			}
		}
		if br != nil && br.Block {
			reason := br.Reason
			if reason == "" {
				reason = "Tool execution was blocked"
			}
			res := ErrorToolResult(reason)
			res.Terminate = br.Terminate
			return preparedCall{
				immediate:  true,
				immResult:  res,
				immIsError: true,
				toolCall:   tc,
			}
		}
	}

	if ctx.Err() != nil {
		return preparedCall{
			immediate:  true,
			immResult:  ErrorToolResult("Operation aborted"),
			immIsError: true,
			toolCall:   tc,
		}
	}

	return preparedCall{
		toolCall: tc,
		tool:     tool,
		args:     validatedArgs,
	}
}

func executePreparedTool(
	ctx context.Context,
	prep preparedCall,
	callCtx *ToolCallContext,
	onUpdate ToolUpdateCallback,
) (ToolResult, bool, int64) {
	started := time.Now()
	var mu sync.Mutex
	accepting := true

	wrappedUpdate := func(partial ToolResult) {
		mu.Lock()
		if !accepting {
			mu.Unlock()
			return
		}
		mu.Unlock()
		if onUpdate != nil {
			onUpdate(partial)
		}
	}

	var res ToolResult
	var err error
	func() {
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("tool %q panicked: %v", prep.toolCall.Name, r)
			}
		}()
		res, err = prep.tool.Execute(ctx, prep.toolCall.ID, prep.args, wrappedUpdate, callCtx)
	}()
	dur := time.Since(started).Milliseconds()
	mu.Lock()
	accepting = false
	mu.Unlock()

	if err != nil {
		return ErrorToolResult(err.Error()), true, dur
	}
	if res.Content == nil {
		res.Content = []ai.ContentBlock{}
	}
	return res, res.IsError, dur
}

func finalizeExecutedToolCall(
	ctx context.Context,
	currentCtx AgentContext,
	assistantMsg ai.Message,
	prep preparedCall,
	res ToolResult,
	isError bool,
	durationMs int64,
	afterHook func(context.Context, AfterToolCallContext) *AfterToolCallResult,
	parentToolCallID string,
) ToolCallOutcome {
	if afterHook != nil {
		var ar *AfterToolCallResult
		func() {
			defer func() {
				if r := recover(); r != nil {
					res = ErrorToolResult(fmt.Sprintf("afterToolCall hook for %q panicked: %v", prep.toolCall.Name, r))
					isError = true
				}
			}()
			ar = afterHook(ctx, AfterToolCallContext{
				AssistantMessage: assistantMsg,
				ToolCall:         prep.toolCall,
				Args:             prep.args,
				Result:           res,
				IsError:          isError,
				Context:          currentCtx,
				ParentToolCallID: parentToolCallID,
			})
		}()
		if ar != nil {
			if ar.HasContent {
				res.Content = ar.Content
				if !ar.HasStructuredContent {
					res.StructuredContent = nil
				}
			}
			if ar.HasStructuredContent {
				res.StructuredContent = ar.StructuredContent
			}
			if ar.HasDetails {
				res.Details = ar.Details
			}
			if ar.Usage != nil {
				res.Usage = ar.Usage
			}
			if ar.Terminate != nil {
				res.Terminate = *ar.Terminate
			}
			if ar.IsError != nil {
				isError = *ar.IsError
				res.IsError = isError
			}
		}
	}
	return ToolCallOutcome{
		ToolCall:   prep.toolCall,
		Result:     res,
		IsError:    isError,
		DurationMs: durationMs,
	}
}

// RunNestedToolCall executes one tool call through the exact validation + hook pipeline
// (used by Codemode's ctx.ExecuteTool).
func RunNestedToolCall(
	ctx context.Context,
	tc ai.ContentBlock,
	tools []Tool,
	currentCtx AgentContext,
	assistantMsg ai.Message,
	cfg LoopConfig,
	parentToolCallID string,
	emit EmitFn,
) ToolCallOutcome {
	if emit != nil {
		emit(Event{
			Type:             EventToolExecutionStart,
			ToolCallID:       tc.ID,
			ParentToolCallID: parentToolCallID,
			ToolName:         tc.Name,
			Args:             tc.Arguments,
		})
	}
	prep := prepareToolCall(ctx, currentCtx, assistantMsg, tc, tools, cfg.BeforeToolCall, parentToolCallID, cfg.ToolNotFoundMessage)
	if prep.immediate {
		out := ToolCallOutcome{ToolCall: tc, Result: prep.immResult, IsError: prep.immIsError}
		if emit != nil {
			emitToolExecutionEnd(out, parentToolCallID, emit)
		}
		return out
	}
	var callCtx *ToolCallContext
	if cfg.MakeToolCallCtx != nil {
		callCtx = cfg.MakeToolCallCtx(tc.ID, currentCtx, cfg.Model, cfg.Reasoning)
		if callCtx != nil && callCtx.Caller == "" {
			callCtx.Caller = "tools"
		}
	}
	res, isErr, dur := executePreparedTool(ctx, prep, callCtx, func(partial ToolResult) {
		if emit != nil {
			p := partial
			emit(Event{
				Type:             EventToolExecutionUpdate,
				ToolCallID:       tc.ID,
				ParentToolCallID: parentToolCallID,
				ToolName:         tc.Name,
				Args:             tc.Arguments,
				PartialResult:    &p,
			})
		}
	})
	out := finalizeExecutedToolCall(ctx, currentCtx, assistantMsg, prep, res, isErr, dur, cfg.AfterToolCall, parentToolCallID)
	if emit != nil {
		emitToolExecutionEnd(out, parentToolCallID, emit)
	}
	return out
}

func executeToolCallsSequential(
	ctx context.Context,
	currentCtx AgentContext,
	assistantMsg ai.Message,
	toolCalls []ai.ContentBlock,
	cfg LoopConfig,
	emit EmitFn,
) toolBatchResult {
	var finalized []ToolCallOutcome
	var messages []ai.Message
	var steering []ai.Message

	for _, tc := range toolCalls {
		// Decide whether this not-yet-started call is skipped: the rest of a batch interrupted by
		// steering, a call the DeferToolCall hook defers, or the first call after steering arrived.
		skip := len(steering) > 0
		skipOutput := ""
		if !skip && cfg.DeferToolCall != nil {
			skip, skipOutput = cfg.DeferToolCall(ctx, tc)
		}
		if !skip && cfg.SkipRemainingToolsOnSteer && cfg.GetSteering != nil {
			if queued := cfg.GetSteering(); len(queued) > 0 {
				steering = append(steering, queued...)
				skip = true
			}
		}

		emit(Event{
			Type:       EventToolExecutionStart,
			ToolCallID: tc.ID,
			ToolName:   tc.Name,
			Args:       tc.Arguments,
		})
		if skip {
			out := skippedToolCallOutcome(tc, skipOutput)
			emitToolExecutionEndWithDur(out, "", false, emit)
			trMsg := createToolResultMessage(out, false)
			emitToolResultMessage(trMsg, emit)
			finalized = append(finalized, out)
			messages = append(messages, trMsg)
			continue
		}
		prep := prepareToolCall(ctx, currentCtx, assistantMsg, tc, currentCtx.Tools, cfg.BeforeToolCall, "", cfg.ToolNotFoundMessage)
		var out ToolCallOutcome
		hasDuration := false
		if prep.immediate {
			out = ToolCallOutcome{ToolCall: tc, Result: prep.immResult, IsError: prep.immIsError}
		} else {
			var callCtx *ToolCallContext
			if cfg.MakeToolCallCtx != nil {
				callCtx = cfg.MakeToolCallCtx(tc.ID, currentCtx, cfg.Model, cfg.Reasoning)
				if callCtx != nil && callCtx.Caller == "" {
					callCtx.Caller = "model"
				}
			}
			res, isErr, dur := executePreparedTool(ctx, prep, callCtx, func(partial ToolResult) {
				p := partial
				emit(Event{
					Type:          EventToolExecutionUpdate,
					ToolCallID:    tc.ID,
					ToolName:      tc.Name,
					Args:          tc.Arguments,
					PartialResult: &p,
				})
			})
			out = finalizeExecutedToolCall(ctx, currentCtx, assistantMsg, prep, res, isErr, dur, cfg.AfterToolCall, "")
			hasDuration = true
		}
		emitToolExecutionEndWithDur(out, "", hasDuration, emit)
		trMsg := createToolResultMessage(out, hasDuration)
		emitToolResultMessage(trMsg, emit)
		finalized = append(finalized, out)
		messages = append(messages, trMsg)
		if ctx.Err() != nil {
			break
		}
	}
	return toolBatchResult{
		messages:  messages,
		terminate: shouldTerminateBatch(finalized),
		steering:  steering,
	}
}

func executeToolCallsParallel(
	ctx context.Context,
	currentCtx AgentContext,
	assistantMsg ai.Message,
	toolCalls []ai.ContentBlock,
	cfg LoopConfig,
	emit EmitFn,
) toolBatchResult {
	type slot struct {
		immediate bool
		outcome   ToolCallOutcome
		trMsg     *ai.Message
		hasDur    bool
		prep      preparedCall
	}

	slots := make([]slot, 0, len(toolCalls))
	var emitMu sync.Mutex
	safeEmit := func(ev Event) {
		emitMu.Lock()
		defer emitMu.Unlock()
		emit(ev)
	}

	for _, tc := range toolCalls {
		safeEmit(Event{
			Type:       EventToolExecutionStart,
			ToolCallID: tc.ID,
			ToolName:   tc.Name,
			Args:       tc.Arguments,
		})
		if cfg.DeferToolCall != nil {
			if skip, skipOutput := cfg.DeferToolCall(ctx, tc); skip {
				out := skippedToolCallOutcome(tc, skipOutput)
				emitToolExecutionEndWithDur(out, "", false, safeEmit)
				slots = append(slots, slot{immediate: true, outcome: out})
				continue
			}
		}
		prep := prepareToolCall(ctx, currentCtx, assistantMsg, tc, currentCtx.Tools, cfg.BeforeToolCall, "", cfg.ToolNotFoundMessage)
		if prep.immediate {
			out := ToolCallOutcome{ToolCall: tc, Result: prep.immResult, IsError: prep.immIsError}
			emitToolExecutionEndWithDur(out, "", false, safeEmit)
			slots = append(slots, slot{immediate: true, outcome: out})
			if ctx.Err() != nil {
				break
			}
			continue
		}
		slots = append(slots, slot{prep: prep})
		if ctx.Err() != nil {
			break
		}
	}

	var wg sync.WaitGroup
	for i := range slots {
		if slots[i].immediate {
			continue
		}
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			prep := slots[idx].prep
			if ctx.Err() != nil {
				out := ToolCallOutcome{
					ToolCall: prep.toolCall,
					Result:   ErrorToolResult("Operation aborted"),
					IsError:  true,
				}
				emitToolExecutionEndWithDur(out, "", false, safeEmit)
				slots[idx].outcome = out
				return
			}
			var callCtx *ToolCallContext
			if cfg.MakeToolCallCtx != nil {
				callCtx = cfg.MakeToolCallCtx(prep.toolCall.ID, currentCtx, cfg.Model, cfg.Reasoning)
				if callCtx != nil && callCtx.Caller == "" {
					callCtx.Caller = "model"
				}
			}
			res, isErr, dur := executePreparedTool(ctx, prep, callCtx, func(partial ToolResult) {
				p := partial
				safeEmit(Event{
					Type:          EventToolExecutionUpdate,
					ToolCallID:    prep.toolCall.ID,
					ToolName:      prep.toolCall.Name,
					Args:          prep.toolCall.Arguments,
					PartialResult: &p,
				})
			})
			out := finalizeExecutedToolCall(ctx, currentCtx, assistantMsg, prep, res, isErr, dur, cfg.AfterToolCall, "")
			emitToolExecutionEndWithDur(out, "", true, safeEmit)
			trSnap := createToolResultMessage(out, true)
			if cfg.OnToolCallSettled != nil {
				emitMu.Lock()
				cfg.OnToolCallSettled(trSnap)
				emitMu.Unlock()
			}
			slots[idx].outcome = out
			slots[idx].trMsg = &trSnap
			slots[idx].hasDur = true
		}(i)
	}
	wg.Wait()

	finalized := make([]ToolCallOutcome, len(slots))
	messages := make([]ai.Message, 0, len(slots))
	for i, s := range slots {
		finalized[i] = s.outcome
		var trMsg ai.Message
		if s.trMsg != nil {
			trMsg = *s.trMsg
		} else {
			trMsg = createToolResultMessage(s.outcome, s.hasDur)
		}
		emitToolResultMessage(trMsg, emit)
		messages = append(messages, trMsg)
	}
	return toolBatchResult{
		messages:  messages,
		terminate: shouldTerminateBatch(finalized),
	}
}

func shouldTerminateBatch(outcomes []ToolCallOutcome) bool {
	if len(outcomes) == 0 {
		return false
	}
	for _, o := range outcomes {
		if !o.Result.Terminate {
			return false
		}
	}
	return true
}

func emitToolExecutionEnd(out ToolCallOutcome, parentID string, emit EmitFn) {
	emitToolExecutionEndWithDur(out, parentID, out.DurationMs > 0, emit)
}

func emitToolExecutionEndWithDur(out ToolCallOutcome, parentID string, hasDur bool, emit EmitFn) {
	resCopy := out.Result
	var durPtr *int64
	if hasDur {
		d := out.DurationMs
		durPtr = &d
	}
	emit(Event{
		Type:             EventToolExecutionEnd,
		ToolCallID:       out.ToolCall.ID,
		ParentToolCallID: parentID,
		ToolName:         out.ToolCall.Name,
		Result:           &resCopy,
		IsError:          out.IsError,
		DurationMs:       durPtr,
	})
}

func createToolResultMessage(out ToolCallOutcome, hasDur bool) ai.Message {
	content := out.Result.Content
	if content == nil {
		content = []ai.ContentBlock{}
	}
	var durPtr *int64
	if hasDur {
		d := out.DurationMs
		durPtr = &d
	}
	return ai.Message{
		Role:            ai.RoleToolResult,
		ToolCallID:      out.ToolCall.ID,
		ToolName:        out.ToolCall.Name,
		Content:         content,
		ContentIsBlocks: true,
		Details:         out.Result.Details,
		Usage:           out.Result.Usage,
		IsError:         out.IsError,
		DurationMs:      durPtr,
		Timestamp:       ai.NowMillis(),
	}
}

func emitToolResultMessage(m ai.Message, emit EmitFn) {
	m1 := m.Clone()
	emit(Event{Type: EventMessageStart, Message: &m1})
	m2 := m.Clone()
	emit(Event{Type: EventMessageEnd, Message: &m2})
}

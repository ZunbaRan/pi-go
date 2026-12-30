package runtime

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/codemode"
	"pi-go/pkg/compaction"
	"pi-go/pkg/extensions"
	"pi-go/pkg/prompts"
	"pi-go/pkg/session"
	"pi-go/pkg/skills"
	"pi-go/pkg/toolsearch"
)

// ExtensionRunner returns the active *extensions.Runner.
func (rt *SessionRuntime) ExtensionRunner() *extensions.Runner {
	return rt.extRunner
}

// ResourceLoader returns the active *ResourceLoader.
func (rt *SessionRuntime) ResourceLoader() *ResourceLoader {
	return rt.resourceLoader
}

func (rt *SessionRuntime) bindExtensionRunner() {
	if rt.extRunner == nil {
		return
	}
	rt.extRunner.BindCore(extensions.CoreActions{
		SendMessage: func(msg extensions.CustomMessage, opts *extensions.SendMessageOptions) {
			if err := rt.SendCustomMessage(context.Background(), msg, opts); err != nil {
				rt.extRunner.EmitError(extensions.ExtensionError{
					ExtensionPath: "<runtime>",
					Event:         "send_message",
					Error:         err.Error(),
				})
			}
		},
		SendUserMessage: func(content any, opts *extensions.SendUserMessageOptions) {
			if err := rt.SendUserMessage(context.Background(), content, opts); err != nil {
				rt.extRunner.EmitError(extensions.ExtensionError{
					ExtensionPath: "<runtime>",
					Event:         "send_user_message",
					Error:         err.Error(),
				})
			}
		},
		AppendEntry: func(customType string, data any) {
			if e, err := rt.sessionMgr.AppendCustomEntry(customType, data); err == nil {
				eCopy := e
				rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
			}
		},
		AppendUsage: func(rec extensions.UsageRecord) {
			if e, err := rt.sessionMgr.AppendUsage(rec.Kind, rec.Provider, rec.Model, rec.Usage, rec.Note); err == nil {
				eCopy := e
				rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
			}
		},
		SetSessionName: func(name string) {
			rt.SetSessionName(name)
		},
		GetSessionName: func() string {
			return rt.sessionMgr.SessionName()
		},
		SetLabel: func(entryID, label string) {
			if e, err := rt.sessionMgr.AppendLabelChange(entryID, label); err == nil {
				eCopy := e
				rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
			}
		},
		GetActiveTools: func() []string {
			rt.mu.Lock()
			defer rt.mu.Unlock()
			var names []string
			for _, t := range rt.allTools {
				if rt.activeToolNames[t.Name] {
					names = append(names, t.Name)
				}
			}
			return names
		},
		GetAllTools: func() []extensions.ToolInfo {
			rt.mu.Lock()
			all := slices.Clone(rt.allTools)
			srcs := make(map[string]skills.SourceInfo, len(rt.toolSources))
			for k, v := range rt.toolSources {
				srcs[k] = v
			}
			rt.mu.Unlock()

			out := make([]extensions.ToolInfo, 0, len(all))
			for _, t := range all {
				ns := ""
				if t.Namespace != nil {
					ns = t.Namespace.Name
				}
				si, ok := srcs[t.Name]
				if !ok {
					si = skills.CreateSyntheticSourceInfo(skills.BuiltinPathPrefix+t.Name, "builtin", skills.ScopeTemporary, "")
				}
				out = append(out, extensions.ToolInfo{
					Name:             t.Name,
					Description:      t.Description,
					Parameters:       t.Parameters,
					OutputSchema:     t.OutputSchema,
					Namespace:        ns,
					Exposure:         t.Exposure,
					PromptSnippet:    t.PromptSnippet,
					PromptGuidelines: slices.Clone(t.PromptGuidelines),
					SourceInfo:       si,
				})
			}
			return out
		},
		SetActiveTools: func(names []string) {
			rt.SetActiveToolsByName(names)
		},
		RefreshTools: func() {
			rt.RefreshTools()
		},
		GetCommands: func() []extensions.SlashCommandInfo {
			return rt.GetCommands()
		},
		SetModel: func(provider, modelID string) (bool, error) {
			rt.mu.Lock()
			env := rt.opts.Env
			rt.mu.Unlock()
			m, ok := rt.lookupModelFlexible(provider, modelID)
			if !ok {
				return false, fmt.Errorf("model not found: %s/%s", provider, modelID)
			}
			if !rt.registry.HasConfiguredAuth(m.Provider, env) && rt.opts.StreamFn == nil && rt.opts.APIKey == "" {
				return false, nil
			}
			if _, err := rt.SetModel(m.Provider, m.ID); err != nil {
				return false, err
			}
			return true, nil
		},
		GetThinkingLevel: func() ai.ThinkingLevel {
			if rt.agent == nil {
				return ai.ThinkingOff
			}
			return rt.agent.ThinkingLevel()
		},
		SetThinkingLevel: func(lvl ai.ThinkingLevel) {
			if rt.agent != nil {
				rt.SetThinkingLevel(lvl)
			}
		},
		GetCwd: func() string { return rt.cwd },
		GetSessionManager: func() *session.Manager {
			return rt.sessionMgr
		},
		GetModelRegistry: func() *ai.Registry {
			return rt.registry
		},
		GetModel: func() *ai.Model {
			if rt.agent == nil {
				return nil
			}
			m := rt.agent.Model()
			if m.ID == "" {
				return nil
			}
			return &m
		},
		IsIdle: func() bool {
			return !rt.IsStreaming()
		},
		Abort: func() {
			go rt.Abort(context.Background())
		},
		HasPendingMessages: func() bool {
			if rt.agent == nil {
				return false
			}
			return rt.agent.PendingMessageCount() > 0
		},
		Shutdown: func() {
			rt.mu.Lock()
			fn := rt.shutdownHandler
			rt.mu.Unlock()
			if fn != nil {
				fn()
			}
		},
		GetContextUsage: func() *extensions.ContextUsage {
			if rt.agent == nil {
				return nil
			}
			m := rt.agent.Model()
			proj := rt.sessionMgr.BuildProjection()
			est := compaction.EstimateProjectedContextTokens(proj, rt.sessionMgr.GetBranch(""))
			tok := est.Tokens
			var pct *float64
			if m.ContextWindow > 0 {
				p := math.Round((float64(tok)/float64(m.ContextWindow))*1000) / 10
				pct = &p
			}
			return &extensions.ContextUsage{
				Tokens:        &tok,
				ContextWindow: m.ContextWindow,
				Percent:       pct,
			}
		},
		Compact: func(customInstructions string, onComplete func(*compaction.Result), onError func(error)) {
			go func() {
				res, err := rt.Compact(context.Background(), customInstructions)
				if err != nil {
					if onError != nil {
						onError(err)
					}
					return
				}
				if onComplete != nil {
					onComplete(res)
				}
			}()
		},
		GetSystemPrompt: func() string {
			rt.mu.Lock()
			po := CloneSystemPromptOptions(rt.promptOpts)
			rt.mu.Unlock()
			return BuildSystemPrompt(po)
		},
		ExecuteTool: func(ctx context.Context, callerID, name string, args map[string]any, onUpdate agent.ToolUpdateCallback) (agent.ToolResult, error) {
			rt.mu.Lock()
			callable := slices.Clone(rt.allTools)
			rt.mu.Unlock()
			for _, tl := range callable {
				if tl.Name == name {
					return tl.Execute(ctx, callerID+"/ext", args, onUpdate, &agent.ToolCallContext{
						Cwd:         rt.cwd,
						SessionID:   rt.sessionMgr.SessionID(),
						SessionFile: rt.sessionMgr.SessionFile(),
						Tools:       callable,
					})
				}
			}
			return agent.ToolResult{}, fmt.Errorf("tool %q not found", name)
		},
		GetCallableTools: func() []agent.Tool {
			rt.mu.Lock()
			defer rt.mu.Unlock()
			return slices.Clone(rt.allTools)
		},
		RegisterProvider: func(p ai.Provider) {
			rt.registry.RegisterProvider(p)
		},
		UnregisterProvider: func(id string) {
			rt.registry.UnregisterProvider(id)
		},
		RegisterVirtualModel: func(def ai.VirtualModelDefinition) {
			rt.registry.RegisterVirtualModel(def)
		},
		UnregisterVirtualModel: func(provider, id string) {
			rt.registry.UnregisterVirtualModel(provider, id)
		},
		OnMCPServersChanged: func() {
			rt.RefreshTools()
		},
	})

	rt.extRunner.BindCommandActions(extensions.CommandActions{
		WaitForIdle: func(ctx context.Context) error {
			return rt.WaitForIdle(ctx)
		},
		NewSession: func(ctx context.Context, parentSession string) (bool, error) {
			return rt.NewSessionWithHooks(ctx, parentSession)
		},
		Fork: func(ctx context.Context, entryID string) (bool, error) {
			_, cancelled, err := rt.ForkWithHooks(ctx, entryID, false)
			return cancelled, err
		},
		NavigateTree: func(ctx context.Context, targetID string, opts extensions.NavigateTreeOptions) (bool, error) {
			return rt.NavigateTree(ctx, targetID, opts)
		},
		SwitchSession: func(ctx context.Context, sessionPath string) (bool, error) {
			return rt.SwitchSessionWithHooks(ctx, sessionPath)
		},
		Reload: func(ctx context.Context) error {
			return rt.Reload(ctx)
		},
	})
}

// SetShutdownHandler sets an optional callback invoked when an extension calls ctx.Shutdown().
func (rt *SessionRuntime) SetShutdownHandler(fn func()) {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	rt.shutdownHandler = fn
}

// SetActiveToolsByName activates the specified registered tools and updates the underlying Agent.
func (rt *SessionRuntime) SetActiveToolsByName(names []string) {
	rt.mu.Lock()
	newActive := make(map[string]bool, len(names))
	for _, n := range names {
		for _, t := range rt.allTools {
			if t.Name == n {
				newActive[n] = true
				break
			}
		}
	}
	rt.activeToolNames = newActive
	rt.promptOpts = rt.buildPromptOptionsLocked()
	updated := rt.computeActiveToolsLocked()
	ag := rt.agent
	rt.mu.Unlock()
	if ag != nil {
		ag.SetTools(updated)
	}
}

// RefreshTools rebuilds the tool registry from built-ins, custom tools, and loaded extensions.
func (rt *SessionRuntime) RefreshTools() {
	rt.mu.Lock()
	rt.assembleToolsLocked()
	rt.promptOpts = rt.buildPromptOptionsLocked()
	updated := rt.computeActiveToolsLocked()
	ag := rt.agent
	rt.mu.Unlock()
	if ag != nil {
		ag.SetTools(updated)
	}
}

func (rt *SessionRuntime) activateIndirectHelpersIfNeeded() {
	rt.mu.Lock()
	opts := rt.opts
	hasAllowlist := len(opts.AllowedTools) > 0
	isExcluded := func(name string) bool {
		return len(opts.ExcludedTools) > 0 && matchesToolFilter(name, opts.ExcludedTools)
	}
	hasCMExp := false
	hasDefExp := false
	for _, t := range rt.allTools {
		switch t.Exposure {
		case agent.ExposureCodemode:
			hasCMExp = true
		case agent.ExposureDeferred:
			hasDefExp = true
		}
	}
	enableCM := false
	if opts.AutoEnableCodemode != nil {
		enableCM = *opts.AutoEnableCodemode
	} else if rt.mcpMgr != nil && rt.mcpMgr.ShouldAutoEnableCodemode() {
		enableCM = true
	} else if hasCMExp {
		enableCM = true
	}
	if hasAllowlist && matchesToolFilter(codemode.ToolName, opts.AllowedTools) {
		enableCM = true
	}
	if opts.NoTools || isExcluded(codemode.ToolName) {
		enableCM = false
	}
	if enableCM {
		for _, t := range rt.allTools {
			if t.Name == codemode.ToolName {
				rt.activeToolNames[codemode.ToolName] = true
			}
		}
	}

	enableTS := hasDefExp || (hasAllowlist && matchesToolFilter(toolsearch.ToolName, opts.AllowedTools))
	if opts.NoTools || isExcluded(toolsearch.ToolName) {
		enableTS = false
	}
	if enableTS {
		for _, t := range rt.allTools {
			if t.Name == toolsearch.ToolName {
				rt.activeToolNames[toolsearch.ToolName] = true
			}
		}
	}

	rt.promptOpts = rt.buildPromptOptionsLocked()
	updated := rt.computeActiveToolsLocked()
	ag := rt.agent
	rt.mu.Unlock()
	if ag != nil {
		ag.SetTools(updated)
	}
}

// GetCommands returns all available slash commands across extensions, prompt templates, and skills
// (matching Pi's RPC get_commands response).
func (rt *SessionRuntime) GetCommands() []extensions.SlashCommandInfo {
	out := make([]extensions.SlashCommandInfo, 0)
	if rt.extRunner != nil {
		for _, cmd := range rt.extRunner.RegisteredCommands() {
			out = append(out, extensions.SlashCommandInfo{
				Name:        cmd.InvocationName,
				Description: cmd.Description,
				Source:      "extension",
				SourceInfo:  cmd.SourceInfo,
			})
		}
	}
	if rt.resourceLoader != nil {
		for _, tmpl := range rt.resourceLoader.Prompts() {
			out = append(out, extensions.SlashCommandInfo{
				Name:        tmpl.Name,
				Description: tmpl.Description,
				Source:      "prompt",
				SourceInfo:  tmpl.SourceInfo,
			})
		}
		for _, sk := range rt.resourceLoader.Skills() {
			out = append(out, extensions.SlashCommandInfo{
				Name:        "skill:" + sk.Name,
				Description: sk.Description,
				Source:      "skill",
				SourceInfo:  sk.SourceInfo,
			})
		}
	}
	return out
}

// Reload refreshes skills, prompt templates, context files, and system prompt files.
func (rt *SessionRuntime) Reload(ctx context.Context) error {
	if rt.resourceLoader != nil {
		rt.resourceLoader.Reload(ctx)
	}
	rt.RefreshTools()
	return nil
}

func customMessageToAIMessage(msg extensions.CustomMessage) ai.Message {
	disp := msg.Display
	out := ai.Message{
		Role:       ai.RoleCustom,
		CustomType: msg.CustomType,
		Display:    &disp,
		Details:    msg.Details,
		Timestamp:  ai.NowMillis(),
	}
	switch c := msg.Content.(type) {
	case string:
		out.RawText = c
	case []ai.ContentBlock:
		out.Content = slices.Clone(c)
		out.ContentIsBlocks = true
	default:
		if c != nil {
			out.RawText = fmt.Sprint(c)
		} else {
			out.Content = []ai.ContentBlock{}
			out.ContentIsBlocks = true
		}
	}
	return out
}

// SendCustomMessage delivers an extension CustomMessage into the session with atomic idle/busy routing:
// - DeliverNextTurn: queued for inclusion before the next user prompt turn
// - Busy + TriggerTurn != false: queued into FollowUp (DeliverFollowUp) or Steer
// - Busy + TriggerTurn == false: buffered until the active turn ends, then persisted
// - Idle + TriggerTurn == true: atomically claims the run lock and triggers a reactive LLM turn!
// - Idle + TriggerTurn != true: persisted and emitted immediately without starting an LLM turn.
func (rt *SessionRuntime) SendCustomMessage(ctx context.Context, msg extensions.CustomMessage, opts *extensions.SendMessageOptions) error {
	appMsg := customMessageToAIMessage(msg)
	var deliverAs extensions.DeliveryMode
	var triggerPtr *bool
	if opts != nil {
		deliverAs = opts.DeliverAs
		triggerPtr = opts.TriggerTurn
	}

	rt.mu.Lock()
	if deliverAs == extensions.DeliverNextTurn {
		rt.pendingNextTurnMsgs = append(rt.pendingNextTurnMsgs, appMsg)
		rt.mu.Unlock()
		return nil
	}

	isBusy := rt.isRunning || rt.agent.IsStreaming()
	if isBusy {
		if triggerPtr == nil || *triggerPtr {
			txt := appMsg.TextContent()
			if deliverAs == extensions.DeliverFollowUp {
				rt.followUpTexts = append(rt.followUpTexts, txt)
				st := slices.Clone(rt.steeringTexts)
				fu := slices.Clone(rt.followUpTexts)
				rt.mu.Unlock()
				rt.agent.FollowUp(appMsg)
				rt.emit(SessionEvent{Type: string(EventQueueUpdate), Steering: st, FollowUp: fu})
				return nil
			}
			rt.steeringTexts = append(rt.steeringTexts, txt)
			st := slices.Clone(rt.steeringTexts)
			fu := slices.Clone(rt.followUpTexts)
			rt.mu.Unlock()
			rt.agent.Steer(appMsg)
			rt.emit(SessionEvent{Type: string(EventQueueUpdate), Steering: st, FollowUp: fu})
			return nil
		}
		rt.pendingCustomMsgs = append(rt.pendingCustomMsgs, appMsg)
		rt.mu.Unlock()
		return nil
	}

	// Session is idle!
	if triggerPtr != nil && *triggerPtr {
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

		// Run asynchronously when invoked from background extensions so callers never deadlock
		go func() {
			_ = rt.executeClaimedRun(outerCtx, cancelOuter, settledCh, appMsg.TextContent(), nil, &appMsg)
		}()
		return nil
	}

	rt.mu.Unlock()
	rt.appendCustomMessageImmediate(appMsg)
	return nil
}

func (rt *SessionRuntime) appendCustomMessageImmediate(appMsg ai.Message) {
	disp := true
	if appMsg.Display != nil {
		disp = *appMsg.Display
	}
	var content any = appMsg.RawText
	if appMsg.ContentIsBlocks {
		content = appMsg.Content
	}
	if e, err := rt.sessionMgr.AppendCustomMessageEntry(appMsg.CustomType, content, disp, appMsg.Details); err == nil {
		eCopy := e
		rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
	}
	rt.agent.AppendMessage(appMsg)
	evStart := agent.Event{Type: agent.EventMessageStart, Message: &appMsg}
	evEnd := agent.Event{Type: agent.EventMessageEnd, Message: &appMsg}
	rt.emit(SessionEvent{Type: string(agent.EventMessageStart), AgentEvent: &evStart})
	rt.emit(SessionEvent{Type: string(agent.EventMessageEnd), AgentEvent: &evEnd})
}

func (rt *SessionRuntime) flushPendingCustomMessages() {
	rt.mu.Lock()
	pending := rt.pendingCustomMsgs
	rt.pendingCustomMsgs = nil
	rt.mu.Unlock()
	for _, m := range pending {
		rt.appendCustomMessageImmediate(m)
	}
}

// SendUserMessage sends a user message from an extension (always triggering a turn when idle,
// or queueing according to DeliverAs when busy).
func (rt *SessionRuntime) SendUserMessage(ctx context.Context, content any, opts *extensions.SendUserMessageOptions) error {
	var text string
	var images []ai.ContentBlock
	switch v := content.(type) {
	case string:
		text = v
	case []ai.ContentBlock:
		var parts []string
		for _, b := range v {
			if b.Type == ai.ContentText {
				parts = append(parts, b.Text)
			} else {
				images = append(images, b)
			}
		}
		text = strings.Join(parts, "\n")
	default:
		text = fmt.Sprint(v)
	}

	var behavior string
	expand := false
	if opts != nil {
		behavior = string(opts.DeliverAs)
		expand = opts.ExpandPromptTemplates
	}
	if behavior == "" {
		behavior = "steer"
	}

	go func() {
		_, _ = rt.Prompt(ctx, text, PromptOptions{
			Images:                images,
			StreamingBehavior:     behavior,
			ExpandPromptTemplates: &expand,
			Source:                "extension",
		})
	}()
	return nil
}

func (rt *SessionRuntime) tryExecuteExtensionCommand(text string) bool {
	if rt.extRunner == nil || !strings.HasPrefix(text, "/") {
		return false
	}
	rest := text[1:]
	cmdName := rest
	args := ""
	if sp := strings.IndexByte(rest, ' '); sp >= 0 {
		cmdName = rest[:sp]
		args = rest[sp+1:]
	}
	cmd, ok := rt.extRunner.GetCommand(cmdName)
	if !ok || cmd.Handler == nil {
		return false
	}
	cmdCtx := rt.extRunner.CreateCommandContext()
	if err := cmd.Handler(cmdCtx, args); err != nil {
		rt.extRunner.EmitError(extensions.ExtensionError{
			ExtensionPath: "command:" + cmdName,
			Event:         "command",
			Error:         err.Error(),
		})
	}
	return true
}

func (rt *SessionRuntime) expandSkillAndPromptTemplate(text string) string {
	if rt.resourceLoader == nil || !strings.HasPrefix(text, "/") {
		return text
	}
	if strings.HasPrefix(text, "/skill:") {
		expanded, err := skills.ExpandCommand(text, rt.resourceLoader.Skills())
		if err != nil && rt.extRunner != nil {
			rt.extRunner.EmitError(extensions.ExtensionError{
				ExtensionPath: text,
				Event:         "skill_expansion",
				Error:         err.Error(),
			})
			return text
		}
		if expanded != text {
			return expanded
		}
	}
	return prompts.Expand(text, rt.resourceLoader.Prompts())
}

func toSystemPromptDraft(po SystemPromptOptions) *extensions.SystemPromptDraft {
	cp := CloneSystemPromptOptions(po)
	cfs := make([]extensions.ContextFileEntry, len(cp.ContextFiles))
	for i, f := range cp.ContextFiles {
		cfs[i] = extensions.ContextFileEntry{Path: f.Path, Content: f.Content}
	}
	return &extensions.SystemPromptDraft{
		CustomPrompt:       cp.CustomPrompt,
		ForceSystemPrompt:  cp.ForceSystemPrompt,
		SelectedTools:      cp.SelectedTools,
		HiddenTools:        cp.HiddenTools,
		ToolSnippets:       cp.ToolSnippets,
		ToolGuidelines:     cp.ToolGuidelines,
		PromptGuidelines:   cp.PromptGuidelines,
		AppendSystemPrompt: cp.AppendSystemPrompt,
		CustomSections:     cp.CustomSections,
		Cwd:                cp.Cwd,
		ContextFiles:       cfs,
		Skills:             cp.Skills,
	}
}

func fromSystemPromptDraft(d *extensions.SystemPromptDraft) SystemPromptOptions {
	if d == nil {
		return SystemPromptOptions{}
	}
	cfs := make([]ContextFile, len(d.ContextFiles))
	for i, f := range d.ContextFiles {
		cfs[i] = ContextFile{Path: f.Path, Content: f.Content}
	}
	return SystemPromptOptions{
		CustomPrompt:       d.CustomPrompt,
		ForceSystemPrompt:  d.ForceSystemPrompt,
		SelectedTools:      d.SelectedTools,
		HiddenTools:        d.HiddenTools,
		ToolSnippets:       d.ToolSnippets,
		ToolGuidelines:     d.ToolGuidelines,
		PromptGuidelines:   d.PromptGuidelines,
		AppendSystemPrompt: d.AppendSystemPrompt,
		CustomSections:     d.CustomSections,
		Cwd:                d.Cwd,
		ContextFiles:       cfs,
		Skills:             d.Skills,
	}
}

// NavigateTreeResult reports the outcome of navigating the session tree
// (matching @earendil-works/pi-coding-agent AgentSession.navigateTree).
type NavigateTreeResult struct {
	Cancelled    bool
	Aborted      bool
	EditorText   string
	SummaryEntry *session.Entry
}

// ResolveTreeNavigationTarget resolves where the session leaf moves when navigating to entry.
// A user message or custom_message moves the leaf to its parent and returns its text for the editor;
// any other entry becomes the leaf (matching Pi's resolveTreeNavigationTarget).
func ResolveTreeNavigationTarget(entry session.Entry) (newLeafID *string, editorText string) {
	if entry.Type == session.EntryTypeMessage && entry.Message != nil && entry.Message.Role == ai.RoleUser {
		return entry.ParentID, entry.Message.TextContent()
	}
	if entry.Type == session.EntryTypeCustomMessage {
		msgs := session.EntryToContextMessages(entry)
		if len(msgs) > 0 {
			editorText = msgs[0].TextContent()
		}
		return entry.ParentID, editorText
	}
	id := entry.ID
	return &id, ""
}

// collectEntriesForBranchSummary collects abandoned entries from oldLeafID back to its lowest
// common ancestor with newLeafID (nil when navigating to root).
func collectEntriesForBranchSummary(sm *session.Manager, oldLeafID *string, newLeafID *string) ([]session.Entry, *string) {
	if oldLeafID == nil || *oldLeafID == "" {
		return nil, nil
	}
	if newLeafID != nil && *oldLeafID == *newLeafID {
		return nil, nil
	}
	var targetBranch []session.Entry
	if newLeafID != nil && *newLeafID != "" {
		targetBranch = sm.GetBranch(*newLeafID)
	}
	targetSet := make(map[string]bool, len(targetBranch))
	for _, e := range targetBranch {
		targetSet[e.ID] = true
	}

	oldBranch := sm.GetBranch(*oldLeafID)
	lcaIdx := -1
	for i := len(oldBranch) - 1; i >= 0; i-- {
		if targetSet[oldBranch[i].ID] {
			lcaIdx = i
			break
		}
	}
	var lcaID *string
	var abandoned []session.Entry
	if lcaIdx >= 0 {
		id := oldBranch[lcaIdx].ID
		lcaID = &id
		abandoned = slices.Clone(oldBranch[lcaIdx+1:])
	} else {
		abandoned = slices.Clone(oldBranch)
	}
	return abandoned, lcaID
}

// NavigateTree switches the active session leaf to targetID, optionally summarizing the abandoned branch
// via LLM (matching @earendil-works/pi-coding-agent AgentSession.navigateTree).
func (rt *SessionRuntime) NavigateTree(ctx context.Context, targetID string, opts extensions.NavigateTreeOptions) (bool, error) {
	res, err := rt.NavigateTreeWithResult(ctx, targetID, opts)
	return res.Cancelled, err
}

// NavigateTreeWithResult switches the active session leaf according to targetID (moving to parent and
// returning EditorText when selecting a user or custom_message entry) and optionally summarizes the abandoned branch.
func (rt *SessionRuntime) NavigateTreeWithResult(ctx context.Context, targetID string, opts extensions.NavigateTreeOptions) (NavigateTreeResult, error) {
	if rt.IsStreaming() || rt.isPromptPreflight() {
		return NavigateTreeResult{}, errors.New("wait for the current response to finish before navigating the session tree")
	}
	rt.mu.Lock()
	if rt.isCompacting {
		rt.mu.Unlock()
		return NavigateTreeResult{}, errors.New("wait for compaction or tree navigation to finish before navigating the session tree")
	}
	rt.mu.Unlock()

	oldLeaf := rt.sessionMgr.LeafID()
	targetEntry, ok := rt.sessionMgr.GetEntry(targetID)
	if !ok {
		return NavigateTreeResult{}, fmt.Errorf("entry %s not found", targetID)
	}

	newLeafID, editorText := ResolveTreeNavigationTarget(targetEntry)
	// No-op only when the selected entry is the leaf and stays the leaf.
	// A user or custom_message at the leaf moves it to the parent; one whose parent is already the leaf still returns editorText.
	if oldLeaf != nil && *oldLeaf == targetID && newLeafID != nil && *newLeafID == targetID {
		return NavigateTreeResult{Cancelled: false}, nil
	}

	curModel := rt.agent.Model()
	if opts.Summarize && curModel.ID == "" {
		return NavigateTreeResult{}, errors.New("no model available for summarization")
	}

	abandoned, commonAncestor := collectEntriesForBranchSummary(rt.sessionMgr, oldLeaf, newLeafID)
	customInstructions := opts.CustomInstructions
	replaceInstructions := opts.ReplaceInstructions
	label := opts.Label

	var extSummary *extensions.BranchSummaryOverride
	fromExt := false
	if rt.extRunner != nil {
		res := rt.extRunner.EmitSessionBeforeTree(extensions.SessionBeforeTreeEvent{
			Preparation: extensions.BranchSummaryPreparation{
				TargetID:            targetID,
				OldLeafID:           oldLeaf,
				CommonAncestorID:    commonAncestor,
				EntriesToSummarize:  abandoned,
				UserWantsSummary:    opts.Summarize,
				CustomInstructions:  customInstructions,
				ReplaceInstructions: replaceInstructions,
				Label:               label,
			},
		})
		if res != nil {
			if res.Cancel {
				return NavigateTreeResult{Cancelled: true}, nil
			}
			if res.Summary != nil && opts.Summarize {
				extSummary = res.Summary
				fromExt = true
			}
			if res.CustomInstructions != nil {
				customInstructions = *res.CustomInstructions
			}
			if res.ReplaceInstructions != nil {
				replaceInstructions = *res.ReplaceInstructions
			}
			if res.Label != nil {
				label = *res.Label
			}
		}
	}

	var summaryEntry *session.Entry
	var summaryText string
	var details any
	var branchUsage *ai.Usage
	hasSummary := false
	if opts.Summarize && len(abandoned) > 0 && extSummary == nil {
		rt.mu.Lock()
		envCopy := make(map[string]string, len(rt.opts.Env))
		for k, v := range rt.opts.Env {
			envCopy[k] = v
		}
		explicitKey := rt.opts.APIKey
		rt.mu.Unlock()

		streamFn := rt.opts.StreamFn
		if streamFn == nil {
			streamFn = func(sCtx context.Context, m ai.Model, tx ai.TranscriptContext, sOpts ai.StreamOptions) *ai.EventStream {
				return rt.registry.Stream(sCtx, m, tx, sOpts)
			}
		}
		sumAPIKey := explicitKey
		if curModel.API != ai.VirtualModelAPI {
			sumAPIKey = rt.registry.ResolveAPIKey(curModel.Provider, explicitKey, envCopy)
		}
		sumTxt, u, det, err := compaction.SummarizeBranch(ctx, abandoned, compaction.Options{
			Model:              curModel,
			StreamFn:           streamFn,
			APIKey:             sumAPIKey,
			Env:                envCopy,
			Thinking:           rt.agent.ThinkingLevel(),
			CustomInstructions: customInstructions,
			SessionID:          rt.sessionMgr.SessionID(),
		})
		if err != nil {
			if ctx.Err() != nil {
				return NavigateTreeResult{Cancelled: true, Aborted: true}, nil
			}
			return NavigateTreeResult{}, err
		}
		summaryText = sumTxt
		details = det
		branchUsage = u
		hasSummary = summaryText != ""
	} else if extSummary != nil {
		summaryText = extSummary.Summary
		details = extSummary.Details
		hasSummary = summaryText != ""
	}

	if hasSummary {
		e, err := rt.sessionMgr.BranchWithSummary(newLeafID, summaryText, details, fromExt, branchUsage)
		if err != nil {
			return NavigateTreeResult{}, err
		}
		summaryEntry = &e
		eCopy := e
		rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &eCopy})
		if label != "" {
			if le, lErr := rt.sessionMgr.AppendLabelChange(e.ID, label); lErr == nil {
				leCopy := le
				rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &leCopy})
			}
		}
	} else if newLeafID == nil {
		rt.sessionMgr.ResetLeaf()
	} else {
		if err := rt.sessionMgr.Branch(*newLeafID); err != nil {
			return NavigateTreeResult{}, err
		}
	}

	if label != "" && !hasSummary {
		if le, err := rt.sessionMgr.AppendLabelChange(targetID, label); err == nil {
			leCopy := le
			rt.emit(SessionEvent{Type: string(EventEntryAppended), Entry: &leCopy})
		}
	}

	restored := rt.sessionMgr.BuildContext()
	if len(restored.Messages) > 0 {
		rt.agent.ReplaceMessages(restored.Messages)
	} else {
		rt.agent.Reset()
	}

	if rt.extRunner != nil {
		rt.extRunner.EmitSessionTree(extensions.SessionTreeEvent{
			NewLeafID:     rt.sessionMgr.LeafID(),
			OldLeafID:     oldLeaf,
			SummaryEntry:  summaryEntry,
			FromExtension: fromExt,
		})
	}
	_ = replaceInstructions
	_ = time.Now
	return NavigateTreeResult{
		Cancelled:    false,
		EditorText:   editorText,
		SummaryEntry: summaryEntry,
	}, nil
}

// buildSystemDeltaIfChanged computes a structured RoleSystem delta message when Sections
// or ForceSystemPrompt differ from the replayed system message in existingMsgs.
func buildSystemDeltaIfChanged(existingMsgs []ai.Message, opts SystemPromptOptions) *ai.Message {
	cur := ai.GetCurrentSystemMessage(existingMsgs)
	if cur == nil {
		msg := CreateStructuredSystemMessage(opts, nil)
		return &msg
	}
	if opts.ForceSystemPrompt != nil {
		if cur.TextContent() == *opts.ForceSystemPrompt && len(cur.Sections) == 0 {
			return nil
		}
		patch := make(map[string]*string, len(cur.Sections))
		for k := range cur.Sections {
			patch[k] = nil
		}
		return &ai.Message{
			Role:      ai.RoleSystem,
			RawText:   *opts.ForceSystemPrompt,
			Sections:  patch,
			Timestamp: ai.NowMillis(),
		}
	}

	_, desired := BuildSystemPromptSections(opts)
	patch := make(map[string]*string)
	for k, val := range desired {
		existingPtr, ok := cur.Sections[k]
		if !ok || existingPtr == nil || *existingPtr != val {
			vCopy := val
			patch[k] = &vCopy
		}
	}
	for k, existingPtr := range cur.Sections {
		if existingPtr == nil {
			continue
		}
		if _, ok := desired[k]; !ok {
			patch[k] = nil
		}
	}
	if len(patch) == 0 {
		return nil
	}
	return &ai.Message{
		Role:      ai.RoleSystem,
		Sections:  patch,
		Timestamp: ai.NowMillis(),
	}
}


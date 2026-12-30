package runtime

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"

	"pi-go/pkg/agent"
	"pi-go/pkg/codemode"
	"pi-go/pkg/extensions"
	"pi-go/pkg/mcp"
	"pi-go/pkg/skills"
	"pi-go/pkg/toolsearch"
)

const (
	BuiltinMCPName        = "mcp"
	BuiltinCodemodeName   = "codemode"
	BuiltinToolSearchName = "tool-search"
)

// BuiltinToolSearchExtension creates Pi's replaceable built-in `tool-search` extension
// (matching @earendil-works/pi-coding-agent/extensions/tool-search).
func BuiltinToolSearchExtension(rt *SessionRuntime) extensions.InlineExtension {
	return extensions.NewBuiltinExtension(BuiltinToolSearchName, true, func(pi extensions.API) error {
		tsTool := toolsearch.NewTool(toolsearch.RegistryAccess{
			GetAllTools: func() []agent.Tool {
				rt.mu.Lock()
				defer rt.mu.Unlock()
				return slices.Clone(rt.allTools)
			},
			GetActiveNames: func() []string {
				return pi.GetActiveTools()
			},
			ActivateTools: func(names []string) {
				cur := pi.GetActiveTools()
				merged := slices.Clone(cur)
				for _, n := range names {
					if !slices.Contains(merged, n) {
						merged = append(merged, n)
					}
				}
				pi.SetActiveTools(merged)
			},
		})
		pi.RegisterTool(extensions.ToolDefinition{
			Tool:          tsTool,
			DefaultActive: extensions.BoolPtr(false),
		})
		return nil
	})
}

// BuiltinCodemodeExtension creates Pi's replaceable built-in `codemode` extension
// (matching @earendil-works/pi-coding-agent/extensions/codemode).
func BuiltinCodemodeExtension(rt *SessionRuntime) extensions.InlineExtension {
	return extensions.NewBuiltinExtension(BuiltinCodemodeName, true, func(pi extensions.API) error {
		cmTool := codemode.NewTool(codemode.ToolOptions{
			ReadStore: func() map[string]any {
				return codemode.ReadStore(rt.sessionMgr.GetBranch(""))
			},
			WriteStore: func(writes codemode.SandboxStoreWrites) {
				pi.AppendEntry(codemode.StoreEntryType, writes)
			},
			GetListedTools: func() []agent.Tool {
				rt.mu.Lock()
				defer rt.mu.Unlock()
				return rt.callableToolsLocked()
			},
			PendingNamespaces:    rt.PendingNamespaces,
			WaitPendingNamespace: rt.WaitPendingNamespace,
			Registry:             rt.registry,
			GetEnv:               rt.snapshotAuthEnv,
			InlineBudget:         rt.effectiveCodemodeBudget(),
		})
		pi.RegisterTool(extensions.ToolDefinition{
			Tool:          cmTool,
			DefaultActive: extensions.BoolPtr(false),
		})
		pi.OnBeforeAgentStart(func(_ extensions.Context, ev extensions.BeforeAgentStartEvent) (*extensions.BeforeAgentStartResult, error) {
			if ev.SystemPromptOptions == nil {
				return nil, nil
			}
			activeNames := pi.GetActiveTools()
			activeSet := make(map[string]bool, len(activeNames))
			for _, n := range activeNames {
				activeSet[n] = true
			}
			if ev.SystemPromptOptions.CustomSections == nil {
				ev.SystemPromptOptions.CustomSections = make(map[string]string)
			}
			if !activeSet[codemode.ToolName] {
				delete(ev.SystemPromptOptions.CustomSections, codemode.ToolName)
				return nil, nil
			}

			rt.mu.Lock()
			allTools := slices.Clone(rt.allTools)
			mode := rt.effectiveCodemodeMode()
			budget := rt.effectiveCodemodeBudget()
			rt.mu.Unlock()

			if mode == "only" {
				for _, t := range allTools {
					exp := t.Exposure
					if exp == "" {
						exp = agent.ExposureDirect
					}
					if exp == agent.ExposureDirect && activeSet[t.Name] && !slices.Contains(ev.SystemPromptOptions.HiddenTools, t.Name) {
						ev.SystemPromptOptions.HiddenTools = append(ev.SystemPromptOptions.HiddenTools, t.Name)
					}
				}
			}

			if sec := codemode.CreateCodemodeSection(allTools, activeSet, mode, budget); sec != "" {
				ev.SystemPromptOptions.CustomSections[codemode.ToolName] = sec
			} else {
				delete(ev.SystemPromptOptions.CustomSections, codemode.ToolName)
			}
			return nil, nil
		})
		return nil
	})
}

// BuiltinMCPExtension creates Pi's replaceable built-in `mcp` extension
// (matching @earendil-works/pi-coding-agent/extensions/mcp).
func BuiltinMCPExtension(initCtx context.Context, rt *SessionRuntime) extensions.InlineExtension {
	return extensions.NewBuiltinExtension(BuiltinMCPName, true, func(pi extensions.API) error {
		var (
			mu         sync.Mutex
			mgr        *mcp.Manager
			entries    []mcp.ServerEntry
			autoCM     bool
			registered = make(map[string]bool)
		)

		connectAndRegister := func(cCtx context.Context) {
			mu.Lock()
			if mgr != nil {
				_ = mgr.Close()
				mgr = nil
			}

			loadedMCP := mcp.LoadConfig(rt.agentDir, rt.cwd, true)
			var mcpDiags []skills.Diagnostic
			globalMCPPath := ""
			if rt.agentDir != "" {
				globalMCPPath = filepath.Join(rt.agentDir, "mcp.json")
			}
			projectMCPPath := ""
			if rt.cwd != "" {
				projectMCPPath = filepath.Join(rt.cwd, ".pi", "mcp.json")
			}
			for _, errMsg := range loadedMCP.Errors {
				diagPath := ""
				switch {
				case globalMCPPath != "" && strings.HasPrefix(errMsg, globalMCPPath):
					diagPath = globalMCPPath
				case projectMCPPath != "" && strings.HasPrefix(errMsg, projectMCPPath):
					diagPath = projectMCPPath
				}
				mcpDiags = append(mcpDiags, skills.Diagnostic{
					Type:    "warning",
					Message: errMsg,
					Path:    diagPath,
				})
			}
			merged := loadedMCP.Servers
			autoCM = loadedMCP.AutoEnableCodemode
			if len(rt.opts.ExtraMCPEntries) > 0 {
				merged = mergeExtraMCPEntries(merged, rt.opts.ExtraMCPEntries)
			}
			// Merge servers registered by other extensions via pi.RegisterMCPServer()
			// (mcp.json entries take precedence over extension-registered servers of the same name).
			if rt.extRunner != nil {
				dyn := rt.extRunner.RegisteredMCPServers()
				var dynNames []string
				for name := range dyn {
					dynNames = append(dynNames, name)
				}
				sort.Strings(dynNames)
				for _, name := range dynNames {
					alreadyInFile := slices.ContainsFunc(merged, func(e mcp.ServerEntry) bool {
						return mcp.Namespace(e.Name) == mcp.Namespace(name)
					})
					if alreadyInFile {
						continue
					}
					regCfg := dyn[name]
					exp := agent.ExposureCodemode
					switch regCfg.Exposure {
					case "direct":
						exp = agent.ExposureDirect
					case "deferred":
						exp = agent.ExposureDeferred
					case "hidden":
						exp = agent.ExposureHidden
					}
					merged = append(merged, mcp.ServerEntry{
						Name:   name,
						Source: "extension",
						Config: mcp.ServerConfig{
							Command:     regCfg.Command,
							Args:        slices.Clone(regCfg.Args),
							Env:         regCfg.Env,
							Cwd:         regCfg.Cwd,
							URL:         regCfg.URL,
							Headers:     regCfg.Headers,
							Protocol:    regCfg.Protocol,
							Exposure:    exp,
							Description: regCfg.Description,
							Timeout:     regCfg.Timeout,
						},
					})
				}
			}

			if rt.opts.AutoEnableCodemode != nil {
				autoCM = *rt.opts.AutoEnableCodemode
			}
			entries = merged
			if len(entries) == 0 {
				mu.Unlock()
				rt.setMCPDiagnostics(mcpDiags)
				return
			}

			newMgr := mcp.NewManager(mcp.Options{
				Entries:            entries,
				Cwd:                rt.cwd,
				Env:                rt.opts.Env,
				AutoEnableCodemode: autoCM,
			})
			mgr = newMgr
			rt.mcpMgr = newMgr
			var pendingCleanup []func()
			for _, e := range entries {
				if !e.Config.IsEnabled() {
					continue
				}
				if ns := mcp.Namespace(e.Name); ns != "" {
					readyCh := make(chan error)
					rt.RegisterPendingNamespace(ns, readyCh)
					pendingCleanup = append(pendingCleanup, func() {
						close(readyCh)
						rt.ClearPendingNamespace(ns)
					})
				}
			}
			mu.Unlock()
			defer func() {
				for _, settle := range pendingCleanup {
					settle()
				}
			}()

			connected, connErrs := newMgr.ConnectAll(cCtx)
			for _, connErr := range connErrs {
				if connErr == nil {
					continue
				}
				mcpDiags = append(mcpDiags, skills.Diagnostic{
					Type:    "warning",
					Message: connErr.Error(),
				})
			}
			rt.setMCPDiagnostics(mcpDiags)

			mu.Lock()
			for _, t := range connected {
				registered[t.Name] = true
			}
			mu.Unlock()

			for _, mt := range connected {
				defActive := mt.Exposure == "" || mt.Exposure == agent.ExposureDirect || mt.Exposure == agent.ExposureModelOnly
				pi.RegisterTool(extensions.ToolDefinition{
					Tool:          mt,
					DefaultActive: extensions.BoolPtr(defActive),
				})
			}
		}

		connectAndRegister(initCtx)

		pi.OnMCPServersChange(func(_ extensions.Context) error {
			connectAndRegister(context.Background())
			rt.activateIndirectHelpersIfNeeded()
			return nil
		})

		pi.OnBeforeAgentStart(func(_ extensions.Context, ev extensions.BeforeAgentStartEvent) (*extensions.BeforeAgentStartResult, error) {
			if ev.SystemPromptOptions == nil {
				return nil, nil
			}
			mu.Lock()
			curEntries := slices.Clone(entries)
			curMgr := mgr
			mu.Unlock()

			if ev.SystemPromptOptions.CustomSections == nil {
				ev.SystemPromptOptions.CustomSections = make(map[string]string)
			}

			listedNS := make(map[string]bool)
			if ev.SystemPromptOptions.CustomSections[codemode.ToolName] != "" {
				for _, t := range pi.GetAllTools() {
					if (t.Exposure == agent.ExposureCodemode || t.Exposure == agent.ExposureDeferred) && t.Namespace != "" {
						listedNS[t.Namespace] = true
					}
				}
			}

			var pendingEntries []mcp.ServerEntry
			for _, e := range curEntries {
				if !listedNS[mcp.Namespace(e.Name)] {
					pendingEntries = append(pendingEntries, e)
				}
			}

			if sec := renderMCPServersSection(pendingEntries, curMgr); sec != "" {
				ev.SystemPromptOptions.CustomSections["mcp_servers"] = sec
			} else {
				delete(ev.SystemPromptOptions.CustomSections, "mcp_servers")
			}
			return nil, nil
		})

		pi.OnSessionShutdown(func(_ extensions.Context, _ extensions.SessionShutdownEvent) error {
			mu.Lock()
			m := mgr
			mgr = nil
			mu.Unlock()
			if m != nil {
				_ = m.Close()
			}
			return nil
		})

		return nil
	})
}

const (
	maxMCPServerDescriptionChars = 250
	maxMCPServersSectionChars    = 4096
)

// renderMCPServersSection renders Pi's <mcp_servers> system prompt section for codemode/deferred servers
// not yet listed in <codemode> (matching @earendil-works/pi-coding-agent/extensions/mcp renderServersSection).
func renderMCPServersSection(entries []mcp.ServerEntry, mgr *mcp.Manager) string {
	type item struct {
		name    string
		ns      string
		reach   string
		summary string
	}
	var listed []item
	hasCM := false
	hasTS := false

	for _, e := range entries {
		if e.Config.Enabled != nil && !*e.Config.Enabled {
			continue
		}
		exp := e.Config.Exposure
		if exp == "" {
			exp = agent.ExposureCodemode
		}
		usesCM := exp == agent.ExposureCodemode
		usesTS := exp == agent.ExposureDeferred
		for _, ov := range e.Config.ToolExposure {
			if ov == agent.ExposureCodemode {
				usesCM = true
			}
			if ov == agent.ExposureDeferred {
				usesTS = true
			}
		}
		if !usesCM && !usesTS {
			continue
		}
		reach := "tool_search"
		if usesCM {
			reach = "codemode"
			hasCM = true
		} else {
			hasTS = true
		}
		var instr string
		if mgr != nil {
			instr = mgr.InstructionsFor(e.Name)
		}
		sum := mcp.ServerSummary(e.Config.Description, instr)
		listed = append(listed, item{
			name:    e.Name,
			ns:      mcp.Namespace(e.Name),
			reach:   reach,
			summary: sum,
		})
	}
	if len(listed) == 0 {
		return ""
	}
	sort.Slice(listed, func(i, j int) bool { return listed[i].name < listed[j].name })

	intro := "MCP servers whose tools are not declared to you."
	if hasCM {
		intro += " Call the tools of `codemode` servers from codemode scripts."
	}
	if hasTS {
		intro += " Load the tools of `tool_search` servers with `tool_search`."
	}

	heads := make([]string, len(listed))
	for i, it := range listed {
		heads[i] = fmt.Sprintf("- %s (%s)", it.ns, it.reach)
	}
	omittedLine := func(count int) string {
		if count <= 0 {
			return ""
		}
		suffix := "s"
		if count == 1 {
			suffix = ""
		}
		return fmt.Sprintf("- … %d more server%s; find their tools with api()", count, suffix)
	}
	sizeOf := func(kept int) int {
		parts := make([]string, 0, kept+2)
		parts = append(parts, intro)
		parts = append(parts, heads[:kept]...)
		if om := omittedLine(len(listed) - kept); om != "" {
			parts = append(parts, om)
		}
		return len(strings.Join(parts, "\n"))
	}
	kept := len(listed)
	for kept > 0 && sizeOf(kept) > maxMCPServersSectionChars {
		kept--
	}
	perServer := 0
	if kept > 0 {
		perServer = (maxMCPServersSectionChars - sizeOf(kept)) / kept - 2
		if perServer > maxMCPServerDescriptionChars {
			perServer = maxMCPServerDescriptionChars
		}
		if perServer < 0 {
			perServer = 0
		}
	}

	lines := make([]string, 0, kept+2)
	lines = append(lines, intro)
	for i := 0; i < kept; i++ {
		head := heads[i]
		sum := listed[i].summary
		if perServer > 0 && sum != "" {
			runes := []rune(sum)
			if len(runes) > perServer {
				if perServer <= 1 {
					sum = ""
				} else {
					sum = strings.TrimRight(string(runes[:perServer-1]), " \t") + "…"
				}
			}
			if sum != "" {
				head += ": " + sum
			}
		}
		lines = append(lines, head)
	}
	if om := omittedLine(len(listed) - kept); om != "" {
		lines = append(lines, om)
	}
	return strings.Join(lines, "\n")
}

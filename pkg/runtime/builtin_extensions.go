package runtime

import (
	"context"
	"fmt"
	"slices"
	"sort"
	"strings"
	"sync"

	"pi-go/pkg/agent"
	"pi-go/pkg/codemode"
	"pi-go/pkg/extensions"
	"pi-go/pkg/mcp"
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
				var listed []agent.Tool
				for _, t := range rt.allTools {
					if t.Name != codemode.ToolName {
						listed = append(listed, t)
					}
				}
				return listed
			},
		})
		pi.RegisterTool(extensions.ToolDefinition{
			Tool:          cmTool,
			DefaultActive: extensions.BoolPtr(false),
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
			mcpTools   []agent.Tool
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
					alreadyInFile := slices.ContainsFunc(merged, func(e mcp.ServerEntry) bool { return e.Name == name })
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
			mu.Unlock()

			connected, _ := newMgr.ConnectAll(cCtx)

			mu.Lock()
			mcpTools = connected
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
			curTools := slices.Clone(mcpTools)
			mu.Unlock()

			if sec := renderMCPServersSection(curEntries); sec != "" {
				if ev.SystemPromptOptions.CustomSections == nil {
					ev.SystemPromptOptions.CustomSections = make(map[string]string)
				}
				if _, exists := ev.SystemPromptOptions.CustomSections["mcp_servers"]; !exists {
					ev.SystemPromptOptions.CustomSections["mcp_servers"] = sec
				}
			}
			seenNS := make(map[string]bool)
			for _, tl := range curTools {
				if tl.Namespace != nil && tl.Namespace.Instructions != "" && !seenNS[tl.Namespace.Name] {
					seenNS[tl.Namespace.Name] = true
					rule := fmt.Sprintf("MCP server %s instructions: %s", tl.Namespace.Name, tl.Namespace.Instructions)
					if !slices.Contains(ev.SystemPromptOptions.PromptGuidelines, rule) {
						ev.SystemPromptOptions.PromptGuidelines = append(ev.SystemPromptOptions.PromptGuidelines, rule)
					}
				}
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

// renderMCPServersSection renders Pi's <mcp_servers> system prompt section for codemode/deferred servers
// (matching @earendil-works/pi-coding-agent/extensions/mcp renderServersSection).
func renderMCPServersSection(entries []mcp.ServerEntry) string {
	type item struct {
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
		sum := strings.TrimSpace(strings.Split(e.Config.Description, "\n")[0])
		listed = append(listed, item{
			ns:      mcp.Namespace(e.Name),
			reach:   reach,
			summary: sum,
		})
	}
	if len(listed) == 0 {
		return ""
	}
	sort.Slice(listed, func(i, j int) bool { return listed[i].ns < listed[j].ns })

	intro := "MCP servers whose tools are not declared to you."
	if hasCM {
		intro += " Call the tools of `codemode` servers from codemode scripts."
	}
	if hasTS {
		intro += " Load the tools of `tool_search` servers with `tool_search`."
	}

	lines := make([]string, 0, len(listed)+1)
	lines = append(lines, intro)
	for _, it := range listed {
		head := fmt.Sprintf("- %s (%s)", it.ns, it.reach)
		if it.summary != "" {
			if len(it.summary) > 250 {
				it.summary = strings.TrimSpace(it.summary[:249]) + "…"
			}
			head += ": " + it.summary
		}
		lines = append(lines, head)
	}
	return strings.Join(lines, "\n")
}

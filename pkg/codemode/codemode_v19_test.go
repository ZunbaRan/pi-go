package codemode_test

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/codemode"
)

func TestCodemodeAPIDiscoveryTypeDeduplicationAndLargeNamespaceIndex(t *testing.T) {
	ctx := context.Background()

	mcpContentDef := map[string]any{
		"title": "McpContent",
		"type":  "object",
		"properties": map[string]any{
			"type":     map[string]any{"enum": []any{"text", "image", "audio", "resource_link", "resource"}},
			"text":     map[string]any{"type": "string"},
			"data":     map[string]any{"type": "string"},
			"mimeType": map[string]any{"type": "string"},
		},
		"required": []any{"type"},
	}

	makeMCPTool := func(name, desc string) agent.Tool {
		return agent.Tool{
			Name:        "mcp__docs__" + name,
			Description: desc,
			Exposure:    agent.ExposureCodemode,
			Namespace: &agent.ToolNamespace{
				Name:        "mcp__docs",
				Description: "Documentation search & page reader",
				Aliases:     []string{"docs"},
			},
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":       map[string]any{"type": "string"},
					"$vectorOpt":  map[string]any{"type": "number"},
					"x-trace-key": map[string]any{"type": "string"},
				},
				"required": []any{"query"},
			},
			OutputSchema: map[string]any{
				"type": "object",
				"$defs": map[string]any{
					"McpContent": mcpContentDef,
				},
				"properties": map[string]any{
					"content": map[string]any{
						"type":  "array",
						"items": map[string]any{"$ref": "#/$defs/McpContent"},
					},
					"isError": map[string]any{"type": "boolean"},
				},
				"required": []any{"content"},
			},
			Execute: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
				q, _ := params["query"].(string)
				res := map[string]any{
					"content": []any{map[string]any{"type": "text", "text": "hit:" + q}},
				}
				return agent.ToolResult{
					Content:           []ai.ContentBlock{ai.TextBlock("hit:" + q)},
					StructuredContent: res,
				}, nil
			},
		}
	}

	callable := []agent.Tool{
		makeMCPTool("search_pages", "Search documentation pages by keyword or vector"),
		makeMCPTool("read_page", "Read a single documentation page by slug"),
	}

	// Add a huge namespace (>6000 chars) to verify NAMESPACE_BUDGET index fallback
	for i := 0; i < 45; i++ {
		callable = append(callable, agent.Tool{
			Name:        fmt.Sprintf("mcp__giant__operation_%02d", i),
			Description: fmt.Sprintf("Perform giant enterprise operation number %02d with detailed audit logging and validation.", i),
			Exposure:    agent.ExposureCodemode,
			Namespace: &agent.ToolNamespace{
				Name:        "mcp__giant",
				Description: "Giant enterprise API suite",
			},
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"targetId":    map[string]any{"type": "string", "description": "Unique identifier of target resource"},
					"payloadData": map[string]any{"type": "string", "description": "Serialized JSON payload for execution"},
					"dryRunMode":  map[string]any{"type": "boolean"},
				},
				"required": []any{"targetId"},
			},
		})
	}

	cmTool := codemode.NewTool(codemode.ToolOptions{
		GetListedTools: func() []agent.Tool { return callable },
	})
	callCtx := &agent.ToolCallContext{
		Cwd:   "/tmp/cm19",
		Tools: callable,
		ExecuteTool: func(execCtx context.Context, name string, args map[string]any) (agent.ToolCallOutcome, error) {
			return agent.RunNestedToolCall(
				execCtx,
				ai.ToolCallBlock("nested", name, args),
				callable,
				agent.AgentContext{Tools: callable},
				ai.Message{Role: ai.RoleAssistant},
				agent.LoopConfig{},
				"cm_parent",
				nil,
			), nil
		},
	}

	script := `
const nsSig = await api("docs");
const fullSigs = await api(["docs.search_pages", "docs.read_page", "unknown_tool"]);
const queried = await api({ query: "read documentation page slug" });
const giantIdx = await api("mcp__giant");
return { nsSig, fullSigs, queried, giantIdx };
`
	res, err := cmTool.Execute(ctx, "cm_api", map[string]any{"code": script}, nil, callCtx)
	if err != nil {
		t.Fatalf("Execute failed: %v", err)
	}
	if res.IsError {
		t.Fatalf("script failed:\n%s", res.Content[0].Text)
	}
	out := res.Content[0].Text

	// 1. Titled type McpContent must be emitted once per api() call (1 in nsSig, 1 in fullSigs) rather than duplicated per tool
	if strings.Count(out, "type McpContent =") != 2 || !strings.Contains(out, "content: McpContent[]") {
		t.Errorf("expected deduplicated 'type McpContent =' once per api() output and McpContent[], got:\n%s", out)
	}
	if !strings.Contains(out, `$vectorOpt?: number`) || !strings.Contains(out, `\"x-trace-key\"?: string`) {
		t.Errorf("expected valid JS ident $vectorOpt unquoted and hyphenated \"x-trace-key\" quoted in api() output:\n%s", out)
	}
	// 2. Missing tool fallback comment
	if !strings.Contains(out, `no namespace or tool named \"unknown_tool\"`) {
		t.Errorf("expected unknown_tool fallback comment in array lookup:\n%s", out)
	}
	// 3. Query search via api({ query })
	if !strings.Contains(out, "mcp__docs__read_page(") {
		t.Errorf("expected api({ query }) to return mcp__docs__read_page signature:\n%s", out)
	}
	// 4. Giant namespace >6000 chars falls back to compact summary index
	if !strings.Contains(out, "45 tools, called as tools.mcp__giant__") {
		t.Errorf("expected >6000-char namespace to fall back to compact index:\n%s", out)
	}
}

func TestCodemodeV19PreludeProxiesShadowingAndLocalToolsDecl(t *testing.T) {
	ctx := context.Background()

	pingTool := agent.Tool{
		Name:        "mcp__alpha__ping_server",
		Description: "Ping alpha server",
		Exposure:    agent.ExposureCodemode,
		Namespace:   &agent.ToolNamespace{Name: "mcp__alpha"},
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"host": map[string]any{"type": "string"},
			},
		},
		Execute: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			h, _ := params["host"].(string)
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock("pong:" + h)},
			}, nil
		},
	}

	callable := []agent.Tool{pingTool}
	cmTool := codemode.NewTool(codemode.ToolOptions{
		GetListedTools: func() []agent.Tool { return callable },
	})
	callCtx := &agent.ToolCallContext{
		Cwd:   "/tmp/cm19",
		Tools: callable,
		ExecuteTool: func(execCtx context.Context, name string, args map[string]any) (agent.ToolCallOutcome, error) {
			return agent.RunNestedToolCall(
				execCtx,
				ai.ToolCallBlock("nested", name, args),
				callable,
				agent.AgentContext{Tools: callable},
				ai.Message{Role: ai.RoleAssistant},
				agent.LoopConfig{},
				"cm_parent",
				nil,
			), nil
		},
	}

	// 1. Nested namespace proxies (tools.mcp.alpha.ping_server & tools.mcp__alpha.ping_server)
	// and case/punctuation-insensitive single-match proxy (tools.MCP__Alpha__PingServer)
	proxyScript := `
const r1 = await tools.mcp.alpha.ping_server({ host: "h1" });
const r2 = await tools.mcp__alpha.ping_server({ host: "h2" });
const r3 = await tools.MCP__Alpha__PingServer({ host: "h3" });
return [r1, r2, r3].join("|");
`
	res1, err := cmTool.Execute(ctx, "cm_proxy", map[string]any{"code": proxyScript}, nil, callCtx)
	if err != nil || res1.IsError {
		t.Fatalf("proxyScript failed: err=%v, out=%s", err, res1.Content[0].Text)
	}
	if !strings.Contains(res1.Content[0].Text, "pong:h1|pong:h2|pong:h3") {
		t.Errorf("unexpected proxyScript output:\n%s", res1.Content[0].Text)
	}

	// 2. Local `const tools = ...` and `let console = ...` must NOT throw SyntaxError (#11878)
	localDeclScript := `
const tools = ["hammer", "wrench"];
let console = "custom";
return tools.join("+") + ":" + console;
`
	res2, err := cmTool.Execute(ctx, "cm_local", map[string]any{"code": localDeclScript}, nil, callCtx)
	if err != nil || res2.IsError {
		t.Fatalf("localDeclScript threw error instead of allowing local shadowing: err=%v\n%s", err, res2.Content[0].Text)
	}
	if !strings.Contains(res2.Content[0].Text, "hammer+wrench:custom") {
		t.Errorf("unexpected localDeclScript output:\n%s", res2.Content[0].Text)
	}

	// 3. `const api = await api(...)` followed by calling `api(...)` gives global-shadowing hint!
	shadowScript := `
const api = await api("mcp__alpha");
return await api("mcp__alpha");
`
	res3, err := cmTool.Execute(ctx, "cm_shadow", map[string]any{"code": shadowScript}, nil, callCtx)
	if err != nil {
		t.Fatalf("shadowScript error: %v", err)
	}
	if !res3.IsError || !strings.Contains(res3.Content[0].Text, "hides the global api") {
		t.Errorf("expected global-shadowing hint error, got:\n%s", res3.Content[0].Text)
	}

	// 4. GetScriptReach
	allReach, chains := codemode.GetScriptReach(`const sig = await api("mcp__alpha");`)
	if !allReach || len(chains) != 0 {
		t.Errorf("expected allReach=true for api() script, got all=%v chains=%v", allReach, chains)
	}
	allReach2, chains2 := codemode.GetScriptReach(`await tools.mcp.alpha.ping_server({ host: "x" });`)
	if allReach2 || len(chains2) == 0 || chains2[0] != "await" {
		t.Errorf("unexpected GetScriptReach for dotted call: all=%v chains=%v", allReach2, chains2)
	}
	foundChain := false
	for _, c := range chains2 {
		if c == "tools__mcp__alpha__ping_server" {
			foundChain = true
		}
	}
	if !foundChain {
		t.Errorf("expected tools__mcp__alpha__ping_server in %v", chains2)
	}
}

package mcp_test

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"pi-go/pkg/agent"
	"pi-go/pkg/mcp"
	"pi-go/pkg/toolsearch"
)

func TestMCPHttpBearerDeferredSearchAndInMemory(t *testing.T) {
	ctx := context.Background()

	// 1. Build a Streamable HTTP MCP server requiring Bearer ${LITE_MCP_TOKEN}
	httpSrv := gomcp.NewServer(&gomcp.Implementation{Name: "lite", Version: "0.1.0"}, nil)
	gomcp.AddTool(httpSrv, &gomcp.Tool{
		Name:        "todo_add",
		Description: "Add a personal todo item to the list",
	}, func(ctx context.Context, _ *gomcp.CallToolRequest, in struct {
		Title string `json:"title"`
	}) (*gomcp.CallToolResult, any, error) {
		return &gomcp.CallToolResult{
			Content: []gomcp.Content{&gomcp.TextContent{Text: "Added: " + in.Title}},
		}, nil, nil
	})
	gomcp.AddTool(httpSrv, &gomcp.Tool{
		Name:        "huge_log",
		Description: "Returns >20KB output to verify middle truncation",
	}, func(ctx context.Context, _ *gomcp.CallToolRequest, _ struct{}) (*gomcp.CallToolResult, any, error) {
		big := "HEAD_MARKER\n" + strings.Repeat("middle line content\n", 1500) + "TAIL_MARKER"
		return &gomcp.CallToolResult{
			Content: []gomcp.Content{&gomcp.TextContent{Text: big}},
		}, nil, nil
	})

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	streamHandler := gomcp.NewStreamableHTTPHandler(func(*http.Request) *gomcp.Server { return httpSrv }, nil)
	hs := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer secret-lite-token" {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
			streamHandler.ServeHTTP(w, r)
		}),
	}
	go hs.Serve(ln)
	defer hs.Close()

	// Write mcp.json with ${LITE_MCP_TOKEN} placeholder and deferred exposure
	agentDir := t.TempDir()
	mcpCfg := map[string]any{
		"autoEnableCodemode": false,
		"mcpServers": map[string]any{
			"lite": map[string]any{
				"url":      "http://" + ln.Addr().String() + "/mcp",
				"headers":  map[string]string{"Authorization": "Bearer ${LITE_MCP_TOKEN}"},
				"exposure": "deferred",
			},
		},
	}
	cfgBytes, _ := json.Marshal(mcpCfg)
	if err := os.WriteFile(filepath.Join(agentDir, "mcp.json"), cfgBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	loaded := mcp.LoadConfig(agentDir, agentDir, false)
	if len(loaded.Errors) > 0 {
		t.Fatalf("LoadConfig errors: %v", loaded.Errors)
	}

	// 2. Also attach an In-Memory MCP server (zero-copy embedding mode!)
	memSrv := gomcp.NewServer(&gomcp.Implementation{Name: "mem", Version: "0.1.0"}, nil)
	gomcp.AddTool(memSrv, &gomcp.Tool{
		Name:        "ping",
		Description: "In-memory ping tool",
	}, func(ctx context.Context, _ *gomcp.CallToolRequest, _ struct{}) (*gomcp.CallToolResult, any, error) {
		return &gomcp.CallToolResult{
			Content: []gomcp.Content{&gomcp.TextContent{Text: "pong-in-memory"}},
		}, nil, nil
	})
	entries := append(loaded.Servers, mcp.ServerEntry{
		Name: "mem",
		Config: mcp.ServerConfig{
			Exposure:       agent.ExposureDirect,
			InMemoryServer: memSrv,
		},
	})

	mgr := mcp.NewManager(mcp.Options{
		Entries:            entries,
		Cwd:                agentDir,
		Env:                map[string]string{"LITE_MCP_TOKEN": "secret-lite-token"},
		AutoEnableCodemode: loaded.AutoEnableCodemode,
	})
	defer mgr.Close()

	adapted, errs := mgr.ConnectAll(ctx)
	if len(errs) > 0 {
		t.Fatalf("ConnectAll errors: %v", errs)
	}
	if !mgr.HasDeferredTools() {
		t.Error("expected HasDeferredTools() == true")
	}

	var activeNames []string
	byName := make(map[string]agent.Tool)
	for _, tl := range adapted {
		byName[tl.Name] = tl
		if tl.Exposure == agent.ExposureDirect {
			activeNames = append(activeNames, tl.Name)
		}
	}

	// Verify in-memory direct tool works with zero network hop
	pingTool, ok := byName["mcp__mem__ping"]
	if !ok {
		t.Fatalf("mcp__mem__ping missing from %v", adapted)
	}
	pingRes, err := pingTool.Execute(ctx, "p1", map[string]any{}, nil, nil)
	if err != nil || pingRes.Content[0].Text != "pong-in-memory" {
		t.Fatalf("in-memory ping = %+v, err=%v", pingRes, err)
	}

	// Verify deferred tool is found and activated by BM25 tool_search!
	searchTool := toolsearch.NewTool(toolsearch.RegistryAccess{
		GetAllTools:    func() []agent.Tool { return adapted },
		GetActiveNames: func() []string { return activeNames },
		ActivateTools: func(names []string) {
			for _, n := range names {
				if !slices.Contains(activeNames, n) {
					activeNames = append(activeNames, n)
				}
			}
		},
	})
	sRes, err := searchTool.Execute(ctx, "s1", map[string]any{"query": "personal todo list"}, nil, nil)
	if err != nil {
		t.Fatalf("tool_search failed: %v", err)
	}
	if !slices.Contains(activeNames, "mcp__lite__todo_add") {
		t.Fatalf("expected mcp__lite__todo_add activated, got active=%v, search output=%q", activeNames, sRes.Content[0].Text)
	}

	// Execute mcp__lite__todo_add and mcp__lite__huge_log
	todoRes, err := byName["mcp__lite__todo_add"].Execute(ctx, "t1", map[string]any{"title": "Ship pi-go"}, nil, nil)
	if err != nil || todoRes.Content[0].Text != "Added: Ship pi-go" {
		t.Fatalf("todo_add = %+v, err=%v", todoRes, err)
	}

	hugeRes, err := byName["mcp__lite__huge_log"].Execute(ctx, "h1", map[string]any{}, nil, nil)
	if err != nil {
		t.Fatalf("huge_log: %v", err)
	}
	modelTxt := hugeRes.Content[0].Text
	if !strings.Contains(modelTxt, "Warning: truncated output") || !strings.Contains(modelTxt, "HEAD_MARKER") || !strings.Contains(modelTxt, "TAIL_MARKER") {
		t.Errorf("expected >20KB middle truncation with head+tail preserved, got len=%d", len(modelTxt))
	}
	// Meanwhile StructuredContent for Codemode scripts MUST remain untruncated!
	scMap, _ := hugeRes.StructuredContent.(map[string]any)
	scContent, _ := scMap["content"].([]any)
	if len(scContent) == 0 {
		t.Errorf("expected untruncated StructuredContent for codemode")
	}
}

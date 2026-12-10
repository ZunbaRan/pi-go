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
	"sync/atomic"
	"testing"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"pi-go/pkg/agent"
	"pi-go/pkg/mcp"
	"pi-go/pkg/toolsearch"
)

func TestMCPStateless20260728DiscoverAndAutoFallback(t *testing.T) {
	ctx := context.Background()

	var sawInitialize atomic.Bool
	var sawDiscover atomic.Bool
	var sawToolsCallMeta atomic.Bool

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	hs := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				JSONRPC string         `json:"jsonrpc"`
				ID      any            `json:"id"`
				Method  string         `json:"method"`
				Params  map[string]any `json:"params"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			switch req.Method {
			case "initialize":
				sawInitialize.Store(true)
				// Reject stateful initialize so "protocol": "auto" falls back to stateless 2026-07-28!
				_ = json.NewEncoder(w).Encode(map[string]any{
					"jsonrpc": "2.0",
					"id":      req.ID,
					"error":   map[string]any{"code": -32601, "message": "Method initialize not supported on stateless 2026-07-28 server"},
				})
			case "server/discover":
				sawDiscover.Store(true)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"jsonrpc": "2.0",
					"id":      req.ID,
					"result": map[string]any{
						"protocolVersion": "2026-07-28",
						"serverInfo":      map[string]any{"name": "stateless-docs", "version": "1.0.0"},
						"capabilities":    map[string]any{"tools": map[string]any{}},
						"instructions":    "Usage guidelines:\nAlways pass exact doc slug when looking up articles.",
					},
				})
			case "tools/list":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"jsonrpc": "2.0",
					"id":      req.ID,
					"result": map[string]any{
						"tools": []any{
							map[string]any{
								"name":        "get_article",
								"description": "Fetch an article by slug",
								"inputSchema": map[string]any{
									"type": "object",
									"properties": map[string]any{
										"slug": map[string]any{"type": "string"},
									},
									"required": []any{"slug"},
								},
							},
						},
					},
				})
			case "tools/call":
				if meta, ok := req.Params["_meta"].(map[string]any); ok && meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28" {
					sawToolsCallMeta.Store(true)
				}
				args, _ := req.Params["arguments"].(map[string]any)
				slug, _ := args["slug"].(string)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"jsonrpc": "2.0",
					"id":      req.ID,
					"result": map[string]any{
						"content": []any{
							map[string]any{"type": "text", "text": "Article:" + slug},
						},
					},
				})
			default:
				http.Error(w, "unexpected method "+req.Method, http.StatusBadRequest)
			}
		}),
	}
	go hs.Serve(ln)
	defer hs.Close()

	mgr := mcp.NewManager(mcp.Options{
		Entries: []mcp.ServerEntry{
			{
				Name: "stateless-docs",
				Config: mcp.ServerConfig{
					URL:      "http://" + ln.Addr().String() + "/mcp",
					Protocol: "auto",
					Exposure: agent.ExposureCodemode,
				},
			},
		},
		AutoEnableCodemode: true,
	})
	defer mgr.Close()

	tools, errs := mgr.ConnectAll(ctx)
	if len(errs) > 0 {
		t.Fatalf("ConnectAll failed: %v", errs)
	}
	if !sawInitialize.Load() || !sawDiscover.Load() {
		t.Errorf("expected auto protocol to attempt initialize then fall back to server/discover (init=%v discover=%v)", sawInitialize.Load(), sawDiscover.Load())
	}
	if len(tools) != 1 || tools[0].Name != "mcp__stateless_docs__get_article" {
		t.Fatalf("unexpected tools: %+v", tools)
	}

	// Verify ServerSummary skips trailing-colon heading line ("Usage guidelines:")
	summary := mcp.ServerSummary("", mgr.InstructionsFor("stateless-docs"))
	if summary != "Always pass exact doc slug when looking up articles." {
		t.Errorf("ServerSummary = %q, want second line skipping heading", summary)
	}

	res, err := tools[0].Execute(ctx, "c1", map[string]any{"slug": "intro"}, nil, nil)
	if err != nil || res.IsError || res.Content[0].Text != "Article:intro" {
		t.Fatalf("stateless tools/call failed: res=%+v err=%v", res, err)
	}
	if !sawToolsCallMeta.Load() {
		t.Errorf("expected _meta.protocolVersion == 2026-07-28 on stateless tools/call")
	}
}

func TestMCPDirectToolWithInvalidParamNameAutoDemotedToCodemodeAndCollisionCheck(t *testing.T) {
	ctx := context.Background()

	// 1. Check namespace collision detection in LoadConfig
	dir := t.TempDir()
	collisionJSON := `{
  "$schema": "https://pi.dev/schemas/mcp.json",
  "mcpServers": {
    "my-docs": { "url": "http://127.0.0.1:1/mcp", "protocol": "2026-07-28" },
    "my_docs": { "url": "http://127.0.0.1:2/mcp" }
  }
}`
	if err := os.WriteFile(filepath.Join(dir, "mcp.json"), []byte(collisionJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	loaded := mcp.LoadConfig(dir, dir, false)
	if len(loaded.Errors) == 0 || !strings.Contains(loaded.Errors[0], `conflicts with "my-docs"`) {
		t.Fatalf("expected namespace collision error for my-docs vs my_docs, got errors=%v", loaded.Errors)
	}

	// 2. Verify "direct" tool with non-declarable property ($vectorSearch) is auto-demoted to ExposureCodemode
	srv := gomcp.NewServer(&gomcp.Implementation{Name: "db", Version: "1.0.0"}, nil)
	srv.AddTool(&gomcp.Tool{
		Name:        "mongo_query",
		Description: "Run a Mongo aggregation with $vectorSearch",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"$vectorSearch": map[string]any{"type": "string"},
			},
		},
	}, func(_ context.Context, req *gomcp.CallToolRequest) (*gomcp.CallToolResult, error) {
		return &gomcp.CallToolResult{
			Content: []gomcp.Content{&gomcp.TextContent{Text: "mongo-ok"}},
		}, nil
	})
	srv.AddTool(&gomcp.Tool{
		Name:        "normal_query",
		Description: "Run a normal SQL query",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"sql": map[string]any{"type": "string"},
			},
		},
	}, func(_ context.Context, req *gomcp.CallToolRequest) (*gomcp.CallToolResult, error) {
		return &gomcp.CallToolResult{
			Content: []gomcp.Content{&gomcp.TextContent{Text: "sql-ok"}},
		}, nil
	})

	mgr := mcp.NewManager(mcp.Options{
		Entries: []mcp.ServerEntry{
			{
				Name: "db",
				Config: mcp.ServerConfig{
					InMemoryServer: srv,
					Exposure:       agent.ExposureDirect,
				},
			},
		},
		AutoEnableCodemode: true,
	})
	defer mgr.Close()

	adapted, errs := mgr.ConnectAll(ctx)
	if len(errs) > 0 {
		t.Fatalf("ConnectAll errors: %v", errs)
	}
	byName := make(map[string]agent.Tool)
	for _, tl := range adapted {
		byName[tl.Name] = tl
	}
	if byName["mcp__db__normal_query"].Exposure != agent.ExposureDirect {
		t.Errorf("normal_query exposure = %q, want direct", byName["mcp__db__normal_query"].Exposure)
	}
	if byName["mcp__db__mongo_query"].Exposure != agent.ExposureCodemode {
		t.Errorf("mongo_query ($vectorSearch) exposure = %q, want auto-demoted codemode", byName["mcp__db__mongo_query"].Exposure)
	}
	if !mgr.ShouldAutoEnableCodemode() {
		t.Errorf("expected ShouldAutoEnableCodemode() == true when a direct tool was demoted to codemode")
	}

	// Also verify tool_search never activates a non-declarable schema even if configured deferred!
	deferredInvalid := byName["mcp__db__mongo_query"]
	deferredInvalid.Exposure = agent.ExposureDeferred
	var activated []string
	ts := toolsearch.NewTool(toolsearch.RegistryAccess{
		GetAllTools:    func() []agent.Tool { return []agent.Tool{deferredInvalid} },
		GetActiveNames: func() []string { return nil },
		ActivateTools:  func(names []string) { activated = append(activated, names...) },
	})
	_, _ = ts.Execute(ctx, "ts1", map[string]any{"query": "mongo vectorSearch"}, nil, nil)
	if slices.Contains(activated, "mcp__db__mongo_query") {
		t.Errorf("tool_search must not activate non-declarable tool schema: %v", activated)
	}
}

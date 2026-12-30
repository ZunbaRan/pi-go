package codemode_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/codemode"
	"pi-go/pkg/session"
	"pi-go/pkg/tools"
)

func TestCodemodeSubjectPendingNamespacesAndDecisionImageGlobals(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	sessMgr := session.InMemory(work, nil)

	// Mock decision + image HTTP server for models.classify / models.generateImages inside QuickJS.
	pngB64 := base64.StdEncoding.EncodeToString([]byte("\x89PNG\r\n\x1a\ncm-img"))
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/classify":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"answers": map[string]any{
					"approved": map[string]any{"value": true, "confidence": 0.99},
				},
				"usage": map[string]any{"input_tokens": 30, "output_tokens": 5, "total_tokens": 35},
			})
		case "/v1/images/generations":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data":  []map[string]any{{"b64_json": pngB64}},
				"usage": map[string]any{"input_tokens": 20, "output_tokens": 100, "total_tokens": 120},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	modelsPath := filepath.Join(work, "models.json")
	_ = os.WriteFile(modelsPath, []byte(`{
  "providers": {
    "cmhub": {
      "baseUrl": "`+srv.URL+`/v1",
      "apiKey": "sk-cm",
      "models": [
        {"type": "classifier", "id": "judge-1", "api": "typesafe-system-one"},
        {"type": "image", "id": "paint-1", "api": "openrouter-images"}
      ]
    }
  }
}`), 0o600)
	reg := ai.NewRegistry()
	if err := reg.LoadModelsJSON(modelsPath); err != nil {
		t.Fatalf("LoadModelsJSON: %v", err)
	}

	writeTool := tools.NewWriteTool(work)
	oversizedSubjectTool := agent.Tool{
		Name:        "big_subject",
		Label:       "big_subject",
		Description: "Tool returning an oversized >1KB Subject that must be dropped",
		Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		Subject: func(_ map[string]any, _ agent.ToolCallOutcome) map[string]any {
			return map[string]any{"huge": strings.Repeat("x", 2048)}
		},
		Execute: func(_ context.Context, _ string, _ map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			return agent.ToolResult{Content: []ai.ContentBlock{ai.TextBlock("ok")}}, nil
		},
	}

	slowTool := agent.Tool{
		Name:        "mcp__slow__ping",
		Label:       "slow/ping",
		Description: "Ping slow MCP server",
		Exposure:    agent.ExposureCodemode,
		Namespace:   &agent.ToolNamespace{Name: "mcp__slow", Description: "Slow MCP"},
		Parameters: map[string]any{
			"type":       "object",
			"properties": map[string]any{"msg": map[string]any{"type": "string"}},
		},
		Execute: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			m, _ := params["msg"].(string)
			return agent.ToolResult{
				Content:           []ai.ContentBlock{ai.TextBlock("pong:" + m)},
				StructuredContent: map[string]any{"reply": "pong:" + m},
			}, nil
		},
	}

	var (
		mu          sync.Mutex
		callable    = []agent.Tool{writeTool, oversizedSubjectTool}
		pendingList = []string{"mcp__slow"}
		slowReady   = make(chan struct{})
	)

	cmTool := codemode.NewTool(codemode.ToolOptions{
		ReadStore: func() map[string]any { return codemode.ReadStore(sessMgr.GetBranch("")) },
		WriteStore: func(w codemode.SandboxStoreWrites) {
			_, _ = sessMgr.AppendCustomEntry(codemode.StoreEntryType, w)
		},
		GetListedTools: func() []agent.Tool {
			mu.Lock()
			defer mu.Unlock()
			cp := make([]agent.Tool, len(callable))
			copy(cp, callable)
			return cp
		},
		PendingNamespaces: func() []string {
			mu.Lock()
			defer mu.Unlock()
			cp := make([]string, len(pendingList))
			copy(cp, pendingList)
			return cp
		},
		WaitPendingNamespace: func(wCtx context.Context, ns string) ([]agent.Tool, error) {
			select {
			case <-slowReady:
			case <-wCtx.Done():
				return nil, wCtx.Err()
			}
			mu.Lock()
			defer mu.Unlock()
			cp := make([]agent.Tool, len(callable))
			copy(cp, callable)
			return cp, nil
		},
		Registry: reg,
	})

	makeCallCtx := func() *agent.ToolCallContext {
		mu.Lock()
		curTools := make([]agent.Tool, len(callable))
		copy(curTools, callable)
		mu.Unlock()
		return &agent.ToolCallContext{
			Caller: "model",
			Tools:  curTools,
			ExecuteTool: func(eCtx context.Context, name string, args map[string]any) (agent.ToolCallOutcome, error) {
				mu.Lock()
				all := make([]agent.Tool, len(callable))
				copy(all, callable)
				mu.Unlock()
				for i, tl := range all {
					if tl.Name == name {
						res, err := tl.Execute(eCtx, "cm-1/"+string(rune('1'+i)), args, nil, &agent.ToolCallContext{Caller: "tools"})
						return agent.ToolCallOutcome{
							ToolCall: ai.ContentBlock{Type: ai.ContentToolCall, ID: "cm-1/sub", Name: name, Arguments: args},
							Result:   res,
							IsError:  err != nil,
						}, err
					}
				}
				return agent.ToolCallOutcome{IsError: true}, os.ErrNotExist
			},
		}
	}

	// 1. Script NOT touching mcp__slow returns immediately even while mcp__slow is still pending,
	// records Subject{"path": "notes/hello.txt"} on write (even with >250B content), drops >1KB subject,
	// and calls models.classify + models.generateImages with Usage rollup!
	longBody := strings.Repeat("hello-durable-world-", 20)
	code1 := `
const clsAvail = await models.getAvailableOfType("classifier");
const judge = await models.getModelOfType("classifier", "cmhub", "judge-1");
const verdict = await models.classify(judge, {
  state: "deploy preview",
  questions: { approved: { type: "bool", instructions: "Approve?" } }
});
const painter = await models.getModelOfType("image", "cmhub", "paint-1");
const art = await models.generateImages(painter, {
  input: [{ type: "text", text: "draw icon" }]
});
await tools.write({ content: ` + "`" + longBody + "`" + `, path: "notes/hello.txt" });
await tools.big_subject({});
return {
  clsCount: clsAvail.length,
  approved: verdict.answers.approved.value,
  imgBlocks: art.output.length
};
`
	start1 := time.Now()
	res1, err := cmTool.Execute(ctx, "cm-1", map[string]any{"code": code1}, nil, makeCallCtx())
	if err != nil {
		t.Fatalf("codemode script 1 failed: %v", err)
	}
	if time.Since(start1) > 3*time.Second {
		t.Fatalf("script not touching pending namespace took too long: %v", time.Since(start1))
	}
	txt1 := ai.Message{Role: ai.RoleToolResult, Content: res1.Content, ContentIsBlocks: true}.TextContent()
	if !strings.Contains(txt1, `"approved":true`) || !strings.Contains(txt1, `"clsCount":1`) || !strings.Contains(txt1, `"imgBlocks":1`) {
		t.Fatalf("unexpected codemode output: %s", txt1)
	}
	if res1.Usage == nil || res1.Usage.TotalTokens != 155 {
		t.Fatalf("expected rolled-up Usage TotalTokens=155 (35+120), got %+v", res1.Usage)
	}
	detailsMap, _ := res1.Details.(map[string]any)
	records, _ := detailsMap["calls"].([]codemode.CallRecord)
	if len(records) != 2 {
		t.Fatalf("expected 2 CallRecords, got %+v", res1.Details)
	}
	if records[0].Subject["path"] != "notes/hello.txt" {
		t.Fatalf("expected write CallRecord.Subject.path = notes/hello.txt despite >200B content, got %+v (args=%s)", records[0].Subject, records[0].Args)
	}
	if records[1].Subject != nil {
		t.Fatalf("expected >1KB Subject to be dropped, got %+v", records[1].Subject)
	}

	// 2. Script touching tools.mcp__slow.ping() waits until slowReady is closed and then succeeds!
	go func() {
		time.Sleep(80 * time.Millisecond)
		mu.Lock()
		callable = append(callable, slowTool)
		pendingList = nil
		mu.Unlock()
		close(slowReady)
	}()

	res2, err := cmTool.Execute(ctx, "cm-2", map[string]any{
		"code": `const r = await tools.mcp__slow.ping({ msg: "ready" }); return r;`,
	}, nil, makeCallCtx())
	if err != nil {
		t.Fatalf("codemode pending namespace script failed: %v", err)
	}
	txt2 := ai.Message{Role: ai.RoleToolResult, Content: res2.Content, ContentIsBlocks: true}.TextContent()
	if !strings.Contains(txt2, "pong:ready") {
		t.Fatalf("expected pong:ready from late-arriving MCP tool, got: %s", txt2)
	}
}

package codemode_test

import (
	"context"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/codemode"
	"pi-go/pkg/session"
)

func TestCodemodeParallelNestedToolsStoreAndDiscovery(t *testing.T) {
	ctx := context.Background()
	sessMgr := session.InMemory("/tmp/cm", nil)

	var concurrent atomic.Int32
	var maxConcurrent atomic.Int32

	fetchItem := agent.Tool{
		Name:        "mcp__demo__fetch_item",
		Label:       "demo/fetch_item",
		Description: "Fetch an item record by numeric id",
		Exposure:    agent.ExposureCodemode,
		Namespace: &agent.ToolNamespace{
			Name:        "mcp__demo",
			Description: "Demo MCP tools",
		},
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"id": map[string]any{"type": "number"},
			},
			"required": []any{"id"},
		},
		OutputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"id":    map[string]any{"type": "number"},
				"title": map[string]any{"type": "string"},
			},
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			cur := concurrent.Add(1)
			for {
				prev := maxConcurrent.Load()
				if cur <= prev || maxConcurrent.CompareAndSwap(prev, cur) {
					break
				}
			}
			time.Sleep(20 * time.Millisecond)
			concurrent.Add(-1)

			id, _ := params["id"].(float64)
			sc := map[string]any{"id": int(id), "title": fmt.Sprintf("Item-%d", int(id))}
			return agent.ToolResult{
				Content:           []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("Item-%d", int(id)))},
				StructuredContent: sc,
			}, nil
		},
	}

	callable := []agent.Tool{fetchItem}
	cmTool := codemode.NewTool(codemode.ToolOptions{
		ReadStore: func() map[string]any {
			return codemode.ReadStore(sessMgr.GetBranch(""))
		},
		WriteStore: func(writes codemode.SandboxStoreWrites) {
			_, _ = sessMgr.AppendCustomEntry(codemode.StoreEntryType, writes)
		},
		GetListedTools: func() []agent.Tool { return callable },
	})

	callCtx := &agent.ToolCallContext{
		Cwd:   "/tmp/cm",
		Tools: callable,
		ExecuteTool: func(execCtx context.Context, name string, args map[string]any) (agent.ToolCallOutcome, error) {
			out := agent.RunNestedToolCall(
				execCtx,
				ai.ToolCallBlock("nested_1", name, args),
				callable,
				agent.AgentContext{Tools: callable},
				ai.Message{Role: ai.RoleAssistant},
				agent.LoopConfig{},
				"cm_parent",
				nil,
			)
			return out, nil
		},
	}

	// Run 1: parallel Promise.all + searchTools + console.log + store() + return value
	script1 := `
const found = await searchTools("fetch item record");
console.log("found:", found[0].name);
const [a, b, c] = await Promise.all([
  tools.mcp__demo__fetch_item({ id: 1 }),
  tools.mcp__demo__fetch_item({ id: 2 }),
  tools.mcp__demo__fetch_item({ id: 3 }),
]);
store("titles", [a.title, b.title, c.title]);
return { count: 3, joined: [a.title, b.title, c.title].join(",") };
`
	res1, err := cmTool.Execute(ctx, "cm1", map[string]any{"code": script1}, nil, callCtx)
	if err != nil {
		t.Fatalf("Execute script1 failed: %v", err)
	}
	if res1.IsError {
		t.Fatalf("script1 returned IsError=true:\n%s", res1.Content[0].Text)
	}
	txt1 := res1.Content[0].Text
	if !strings.Contains(txt1, "Script completed") ||
		!strings.Contains(txt1, "Item-1,Item-2,Item-3") ||
		!strings.Contains(txt1, "found: mcp__demo__fetch_item") {
		t.Errorf("unexpected script1 output:\n%s", txt1)
	}
	if maxConcurrent.Load() < 2 {
		t.Errorf("expected Promise.all parallel nested tool calls, got maxConcurrent=%d", maxConcurrent.Load())
	}

	// Run 2: verify load("titles") reads persisted branch state from session!
	script2 := `
const prev = load("titles");
text("loaded=" + prev.join("|"));
`
	res2, err := cmTool.Execute(ctx, "cm2", map[string]any{"code": script2}, nil, callCtx)
	if err != nil || res2.IsError {
		t.Fatalf("script2 failed: err=%v, out=%+v", err, res2)
	}
	if !strings.Contains(res2.Content[0].Text, "loaded=Item-1|Item-2|Item-3") {
		t.Errorf("store/load failed across calls:\n%s", res2.Content[0].Text)
	}
}

func TestCodemodeInfiniteLoopPreemptiveTimeoutAndStalledPromise(t *testing.T) {
	cmTool := codemode.NewTool(codemode.ToolOptions{})

	// 1. Synchronous CPU infinite loop interrupted cleanly by @options timeout_ms!
	t0 := time.Now()
	spinScript := `// @options: {"timeout_ms": 80}
while (true) {}`
	resSpin, err := cmTool.Execute(context.Background(), "cm_spin", map[string]any{"code": spinScript}, nil, nil)
	if err != nil {
		t.Fatalf("spin execute error: %v", err)
	}
	elapsed := time.Since(t0)
	if !resSpin.IsError || !strings.Contains(resSpin.Content[0].Text, "Script timed out") {
		t.Fatalf("expected Script timed out error, got:\n%s", resSpin.Content[0].Text)
	}
	if elapsed > 2*time.Second {
		t.Errorf("infinite loop timeout took too long: %v", elapsed)
	}

	// 2. Deadlocked unresolved Promise caught immediately by prelude's stalled() detector!
	deadlockScript := `await new Promise(() => {});`
	resStall, err := cmTool.Execute(context.Background(), "cm_stall", map[string]any{"code": deadlockScript}, nil, nil)
	if err != nil {
		t.Fatalf("stall execute error: %v", err)
	}
	if !resStall.IsError || !strings.Contains(resStall.Content[0].Text, "waiting on a promise that can never settle") {
		t.Errorf("expected stalled promise error, got:\n%s", resStall.Content[0].Text)
	}
}

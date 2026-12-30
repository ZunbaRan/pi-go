package sdk_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/mcp"
	"pi-go/pkg/sdk"
)

func TestInProcessSDKBackendWithInMemoryMCPAndCodemode(t *testing.T) {
	ctx := context.Background()

	// Create an in-memory MCP server (just like agent-lite's internal/mcpserver)!
	mcpSrv := gomcp.NewServer(&gomcp.Implementation{Name: "lite", Version: "1.0.0"}, nil)
	type addIn struct {
		A int `json:"a"`
		B int `json:"b"`
	}
	gomcp.AddTool(mcpSrv, &gomcp.Tool{
		Name:        "sum_pair",
		Description: "Add two integers together",
	}, func(_ context.Context, _ *gomcp.CallToolRequest, in addIn) (*gomcp.CallToolResult, any, error) {
		return &gomcp.CallToolResult{
			Content: []gomcp.Content{&gomcp.TextContent{Text: fmt.Sprintf("%d", in.A+in.B)}},
		}, nil, nil
	})

	var turnNum atomic.Int32
	fakeStream := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(16)
		go func() {
			n := turnNum.Add(1)
			if n == 1 {
				// Turn 1: model invokes `codemode` to call `mcp__lite__sum_pair` twice in parallel JS!
				code := `
const [x, y] = await Promise.all([
  tools.mcp__lite__sum_pair({ a: 10, b: 20 }),
  tools.mcp__lite__sum_pair({ a: 3, b: 4 }),
]);
return "sums=" + x.content[0].text + "," + y.content[0].text;
`
				tc := ai.ToolCallBlock("tc_cm_1", "codemode", map[string]any{"code": code})
				msg := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{tc},
					ContentIsBlocks: true,
					API:             model.API,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopToolUse,
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)
				return
			}

			// Turn 2: verify toolResult from codemode arrived and stream final answer!
			last := tx.Messages[len(tx.Messages)-1]
			replyText := "Final answer: " + last.TextContent()
			partial := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock(replyText)},
				ContentIsBlocks: true,
				API:             model.API,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventTextDelta, ContentIndex: 0, Delta: replyText, Partial: &partial})
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &partial})
			s.End(&partial)
		}()
		return s
	}

	autoCM := true
	b := sdk.New(sdk.Config{
		Cwd:            t.TempDir(),
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-v4-flash",
		Thinking:       "low",
		SystemPrompt:   "You are embedded in Go.",
		NoContextFiles: true,
		ExtraMCPEntries: []mcp.ServerEntry{
			{
				Name: "lite",
				Config: mcp.ServerConfig{
					InMemoryServer: mcpSrv,
					Exposure:       agent.ExposureCodemode,
				},
			},
		},
		AutoEnableCodemode: &autoCM,
		StreamFn:           fakeStream,
		TrimToolPrefix:     "mcp__lite__",
	})
	if err := b.Start(ctx); err != nil {
		t.Fatalf("Backend.Start failed: %v", err)
	}
	defer b.Close()

	if b.Status() != sdk.Ready {
		t.Fatalf("expected Ready, got %s", b.Status())
	}

	if err := b.Prompt("compute sums"); err != nil {
		t.Fatalf("Prompt failed: %v", err)
	}

	var gotText strings.Builder
	var toolsStarted []string
	deadline := time.After(10 * time.Second)
	for {
		select {
		case ev := <-b.Events():
			switch ev.Kind {
			case sdk.TextDelta:
				gotText.WriteString(ev.Text)
			case sdk.ToolStart:
				toolsStarted = append(toolsStarted, ev.Tool)
			case sdk.TurnDone:
				if ev.Aborted {
					t.Fatalf("unexpected Aborted=true")
				}
				goto finished
			}
		case <-deadline:
			t.Fatalf("timed out waiting for TurnDone")
		}
	}
finished:
	if !strings.Contains(gotText.String(), "sums=30,7") {
		t.Errorf("expected codemode nested MCP sums=30,7 in final text, got:\n%s", gotText.String())
	}
	// Both parent `codemode` and nested `sum_pair` (trimmed from `mcp__lite__sum_pair`) should appear in ToolStart!
	joinedTools := strings.Join(toolsStarted, ",")
	if !strings.Contains(joinedTools, "codemode") || !strings.Contains(joinedTools, "sum_pair") {
		t.Errorf("expected codemode and sum_pair tool events, got: %v", toolsStarted)
	}
}

func TestBackendCloseTerminatesEventsRangeCleanly(t *testing.T) {
	b := sdk.New(sdk.Config{
		Cwd:       t.TempDir(),
		NoSession: true,
		Provider:  "deepseek",
		Model:     "deepseek-v4-flash",
		APIKey:    "dummy",
	})
	if err := b.Start(context.Background()); err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		for range b.Events() {
		}
	}()

	// Restart keeps Events() open
	if err := b.Restart(); err != nil {
		t.Fatalf("Restart failed: %v", err)
	}
	select {
	case <-done:
		t.Fatalf("Events() closed prematurely during Restart()")
	default:
	}

	// Close terminates Events() range cleanly without leaking goroutines
	if err := b.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatalf("for range b.Events() did not terminate after Close()")
	}
}

func TestSDKBackendStartupDiagnosticsAndLogf(t *testing.T) {
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(agentDir, "settings.json"), []byte(`{ bad settings`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(agentDir, "auth.json"), []byte(`{ bad auth`), 0o600); err != nil {
		t.Fatal(err)
	}

	var logMu sync.Mutex
	var logs []string
	b := sdk.New(sdk.Config{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-v4-flash",
		APIKey:         "dummy",
		NoContextFiles: true,
		NoSkills:       true,
		Logf: func(format string, args ...any) {
			logMu.Lock()
			logs = append(logs, fmt.Sprintf(format, args...))
			logMu.Unlock()
		},
	})
	if err := b.Start(context.Background()); err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	defer b.Close()

	diags := b.Diagnostics()
	hasSettings := false
	hasAuth := false
	for _, d := range diags {
		if strings.Contains(d.Path, "settings.json") {
			hasSettings = true
		}
		if strings.Contains(d.Path, "auth.json") {
			hasAuth = true
		}
	}
	if !hasSettings || !hasAuth {
		t.Fatalf("expected settings.json and auth.json in Backend.Diagnostics(), got: %+v", diags)
	}

	logMu.Lock()
	joinedLogs := strings.Join(logs, "\n")
	logMu.Unlock()
	if !strings.Contains(joinedLogs, "settings.json") || !strings.Contains(joinedLogs, "auth.json") {
		t.Fatalf("expected Config.Logf to log settings.json and auth.json diagnostics, got:\n%s", joinedLogs)
	}
}


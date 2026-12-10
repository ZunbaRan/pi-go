package runtime_test

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/compaction"
	"pi-go/pkg/extensions"
	"pi-go/pkg/mcp"
	"pi-go/pkg/runtime"
)

func TestCodemodeSectionModeOnAndOnlyAndMCPDeduplication(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	_ = os.WriteFile(filepath.Join(work, "hello.txt"), []byte("hello from mode only"), 0o600)

	memSrv := gomcp.NewServer(&gomcp.Implementation{Name: "notes", Version: "1.0.0"}, &gomcp.ServerOptions{
		Instructions: "Notes instructions:\nSearch personal notes quickly.",
	})
	gomcp.AddTool(memSrv, &gomcp.Tool{
		Name:        "find_note",
		Description: "Find a note by tag",
	}, func(_ context.Context, _ *gomcp.CallToolRequest, in struct {
		Tag string `json:"tag"`
	}) (*gomcp.CallToolResult, any, error) {
		return &gomcp.CallToolResult{
			Content: []gomcp.Content{&gomcp.TextContent{Text: "note:" + in.Tag}},
		}, nil, nil
	})

	// 1. Mode "on" (default, inlineBudget = 0)
	var capturedSysOn string
	var capturedToolsOn []ai.ToolDeclaration
	streamOn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(4)
		go func() {
			capturedSysOn = ai.GetCurrentSystemPrompt(tx.Messages)
			capturedToolsOn = ai.GetCurrentTools(tx.Messages)
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("ok")},
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	rtOn, err := runtime.New(ctx, runtime.Options{
		Cwd:       work,
		AgentDir:  filepath.Join(work, "agent_on"),
		NoSession: true,
		Provider:  "deepseek",
		Model:     "deepseek-flash",
		ExtraMCPEntries: []mcp.ServerEntry{
			{
				Name: "notes",
				Config: mcp.ServerConfig{
					InMemoryServer: memSrv,
					Exposure:       agent.ExposureCodemode,
				},
			},
		},
		StreamFn: streamOn,
	})
	if err != nil {
		t.Fatalf("runtime.New(on) failed: %v", err)
	}
	defer rtOn.Close()

	if _, err := rtOn.Prompt(ctx, "check prompt", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Prompt(on) failed: %v", err)
	}

	// <codemode> section must be present and list mcp__notes with api("<namespace>") guidance
	if !strings.Contains(capturedSysOn, "<codemode>") || !strings.Contains(capturedSysOn, "mcp__notes: Search personal notes quickly.") || !strings.Contains(capturedSysOn, `api("<namespace>")`) {
		t.Errorf("expected <codemode> section with mcp__notes summary and api(\"<namespace>\"), got:\n%s", capturedSysOn)
	}
	// <mcp_servers> must NOT duplicate mcp__notes since it is already connected and listed in <codemode>!
	if strings.Contains(capturedSysOn, "<mcp_servers>") {
		t.Errorf("expected connected server in <codemode> to be omitted from <mcp_servers>, got:\n%s", capturedSysOn)
	}
	// In mode "on", bash has structured OutputSchema so its declaration gets "Codemode: `tools.bash(args)` resolves to...",
	// while write (plain string output) does NOT get redundant "resolves to a string"!
	var bashDesc, writeDesc string
	for _, td := range capturedToolsOn {
		switch td.Name {
		case "bash":
			bashDesc = td.Description
		case "write":
			writeDesc = td.Description
		}
	}
	if !strings.Contains(bashDesc, "Codemode: `tools.bash(args)` resolves to") {
		t.Errorf("expected bash declaration to include Codemode output hint, got: %q", bashDesc)
	}
	if strings.Contains(writeDesc, "Codemode:") {
		t.Errorf("expected plain-text write declaration NOT to include redundant Codemode suffix, got: %q", writeDesc)
	}

	// 2. Mode "only": direct tools hidden from declarations & <tools>, listed with full TS declarations in <codemode>, and callable from scripts!
	var capturedSysOnly string
	var capturedToolsOnly []ai.ToolDeclaration
	turn := 0
	streamOnly := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(4)
		go func() {
			turn++
			if turn == 1 {
				capturedSysOnly = ai.GetCurrentSystemPrompt(tx.Messages)
				capturedToolsOnly = ai.GetCurrentTools(tx.Messages)
				tc := ai.ToolCallBlock("cm_call_1", "codemode", map[string]any{
					"code": `const txt = await tools.read({ path: "hello.txt" }); return txt.trim();`,
				})
				msg := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{tc},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopToolUse,
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopToolUse, Message: &msg})
				s.End(&msg)
				return
			}
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("done-only")},
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	tr := true
	rtOnly, err := runtime.New(ctx, runtime.Options{
		Cwd:                work,
		AgentDir:           filepath.Join(work, "agent_only"),
		NoSession:          true,
		Provider:           "deepseek",
		Model:              "deepseek-flash",
		AutoEnableCodemode: &tr,
		CodemodeMode:       "only",
		StreamFn:           streamOnly,
	})
	if err != nil {
		t.Fatalf("runtime.New(only) failed: %v", err)
	}
	defer rtOnly.Close()

	if _, err := rtOnly.Prompt(ctx, "read hello via codemode", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Prompt(only) failed: %v", err)
	}

	var declaredNames []string
	for _, td := range capturedToolsOnly {
		declaredNames = append(declaredNames, td.Name)
	}
	if !slices.Equal(declaredNames, []string{"codemode"}) {
		t.Errorf("mode='only' declared tools = %v, want only [codemode]", declaredNames)
	}
	if !strings.Contains(capturedSysOnly, "read(args:") || !strings.Contains(capturedSysOnly, "bash(args:") {
		t.Errorf("mode='only' <codemode> section should include full declarations for hidden direct tools:\n%s", capturedSysOnly)
	}
	// Verify the codemode tool execution actually read hello.txt!
	foundReadOutput := false
	for _, m := range rtOnly.Agent().Messages() {
		if m.Role == ai.RoleToolResult && strings.Contains(m.TextContent(), "hello from mode only") {
			foundReadOutput = true
		}
	}
	if !foundReadOutput {
		t.Errorf("expected codemode script in mode='only' to read hello.txt successfully")
	}
}

func TestAppendUsageSessionStatsExcludedBashTokensAndNonFatalModelsJSON(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	_ = os.MkdirAll(agentDir, 0o700)

	// Invalid models.json must NOT abort startup; must surface in rt.Diagnostics() (#12523)
	_ = os.WriteFile(filepath.Join(agentDir, "models.json"), []byte(`{ invalid json `), 0o600)

	var extAPI extensions.API
	usageExt := extensions.InlineExtension{
		Name: "usage-test",
		Factory: func(pi extensions.API) error {
			extAPI = pi
			return nil
		},
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoMCP:          true,
		Extensions:     []extensions.InlineExtension{usageExt},
	})
	if err != nil {
		t.Fatalf("expected non-fatal models.json warning, got error: %v", err)
	}
	defer rt.Close()

	diags := rt.Diagnostics()
	hasModelsWarn := false
	for _, d := range diags {
		if strings.Contains(d.Path, "models.json") {
			hasModelsWarn = true
		}
	}
	if !hasModelsWarn {
		t.Errorf("expected models.json warning in rt.Diagnostics(), got: %+v", diags)
	}

	// Extension records out-of-turn usage via pi.AppendUsage (#12654)
	extAPI.AppendUsage(extensions.UsageRecord{
		Kind:     "classifier",
		Provider: "deepseek",
		Model:    "deepseek-flash",
		Usage: ai.Usage{
			Input:     120,
			Output:    30,
			CacheRead: 50,
			Cost:      ai.UsageCost{Total: 0.0042},
		},
		Note: "background tagger",
	})

	stats := rt.GetSessionStats()
	if stats.Tokens.Input != 120 || stats.Tokens.Output != 30 || stats.Tokens.CacheRead != 50 || stats.Tokens.Total != 200 {
		t.Errorf("unexpected GetSessionStats tokens after AppendUsage: %+v", stats.Tokens)
	}
	if stats.Cost < 0.0041 || stats.Cost > 0.0043 {
		t.Errorf("unexpected GetSessionStats cost: %v", stats.Cost)
	}

	// Excluded bash execution (`!!`) must contribute 0 tokens to compaction.EstimateTokens (#12513)
	bashRes, err := rt.ExecuteBash(ctx, "echo "+strings.Repeat("X", 400), true)
	if err != nil || bashRes.Cancelled {
		t.Fatalf("ExecuteBash failed: res=%+v err=%v", bashRes, err)
	}
	msgs := rt.Agent().Messages()
	lastMsg := msgs[len(msgs)-1]
	if lastMsg.Role != ai.RoleBashExecution || !lastMsg.ExcludeFromContext {
		t.Fatalf("expected excluded RoleBashExecution message, got %+v", lastMsg)
	}
	if tok := compaction.EstimateTokens(lastMsg); tok != 0 {
		t.Errorf("EstimateTokens(excluded bash) = %d, want 0", tok)
	}
}

func TestNavigateTreeLeafUserMessageMovesToParentAndReturnsEditorText(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       filepath.Join(work, "agent"),
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoMCP:          true,
		Extensions: []extensions.InlineExtension{
			{
				Name: "tree-sum",
				Factory: func(pi extensions.API) error {
					pi.OnSessionBeforeTree(func(_ extensions.Context, ev extensions.SessionBeforeTreeEvent) (*extensions.SessionBeforeTreeResult, error) {
						if ev.Preparation.UserWantsSummary {
							return &extensions.SessionBeforeTreeResult{
								Summary: &extensions.BranchSummaryOverride{
									Summary: "Summarized abandoned leaf user message: " + ev.Preparation.EntriesToSummarize[0].ID,
								},
							}, nil
						}
						return nil, nil
					})
					return nil
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	sm := rt.SessionManager()
	u1, _ := sm.AppendMessage(ai.NewUserTextMessage("First question"))
	a1, _ := sm.AppendMessage(ai.Message{
		Role:            ai.RoleAssistant,
		Content:         []ai.ContentBlock{ai.TextBlock("First answer")},
		ContentIsBlocks: true,
		StopReason:      ai.StopComplete,
	})
	u2, _ := sm.AppendMessage(ai.NewUserTextMessage("Second unanswered leaf question"))

	// Navigating to leaf user message u2 MUST NOT no-op (#12576):
	// It must move leaf to parent (a1) -> attach summary -> and return u2's text as EditorText!
	navRes, err := rt.NavigateTreeWithResult(ctx, u2.ID, extensions.NavigateTreeOptions{
		Summarize: true,
		Label:     "retry-u2",
	})
	if err != nil {
		t.Fatalf("NavigateTreeWithResult(u2) failed: %v", err)
	}
	if navRes.Cancelled || navRes.EditorText != "Second unanswered leaf question" {
		t.Errorf("unexpected navRes for leaf user message: %+v", navRes)
	}
	if navRes.SummaryEntry == nil || navRes.SummaryEntry.ParentID == nil || *navRes.SummaryEntry.ParentID != a1.ID {
		t.Errorf("expected branch_summary attached to a1 (%s), got %+v", a1.ID, navRes.SummaryEntry)
	}

	// Navigating to first user message u1 without summary moves leaf to u1.ParentID (initial model_change entry) and returns u1's text!
	rootRes, err := rt.NavigateTreeWithResult(ctx, u1.ID, extensions.NavigateTreeOptions{})
	if err != nil {
		t.Fatalf("NavigateTreeWithResult(u1) failed: %v", err)
	}
	if rootRes.EditorText != "First question" {
		t.Errorf("expected EditorText='First question', got %q", rootRes.EditorText)
	}
	if sm.LeafID() == nil || u1.ParentID == nil || *sm.LeafID() != *u1.ParentID {
		t.Errorf("expected LeafID() == u1.ParentID (%v) after navigating to u1, got %v", u1.ParentID, sm.LeafID())
	}
}

func TestModelRankLabelFuzzyMatchAndDeepSeekMidConvoSystem(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	_ = os.MkdirAll(agentDir, 0o700)

	_ = os.WriteFile(filepath.Join(agentDir, "models.json"), []byte(`{
  "providers": {
    "acme": {
      "baseUrl": "http://127.0.0.1:9999/v1",
      "api": "openai-completions",
      "apiKey": "k",
      "models": [
        { "id": "Nova-20260101", "name": "Nova Jan Snapshot", "rank": 50 },
        { "id": "nova-pro", "name": "Nova Pro", "label": "Acme Flagship", "rank": 10 }
      ]
    }
  }
}`), 0o600)

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoMCP:          true,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	// 1. Verify deepseek-flash supports mid-conversation system messages (#12658)
	dsFlash, ok := rt.Registry().ResolveModel("deepseek", "deepseek-flash")
	if !ok || dsFlash.Compat == nil || dsFlash.Compat.SupportsMidConvoSystemMessages == nil || !*dsFlash.Compat.SupportsMidConvoSystemMessages {
		t.Errorf("expected deepseek-flash SupportsMidConvoSystemMessages == true, got %+v", dsFlash.Compat)
	}

	// 2. Fuzzy match "nova" prefers lower rank (10 < 50) -> nova-pro
	m1, err := rt.SetModel("", "nova")
	if err != nil || m1.ID != "nova-pro" {
		t.Errorf("SetModel('nova') = %+v, err=%v; want nova-pro (rank 10)", m1, err)
	}

	// 3. Fuzzy match by Model.Label ("Flagship") resolves nova-pro!
	m2, err := rt.SetModel("", "flagship")
	if err != nil || m2.ID != "nova-pro" {
		t.Errorf("SetModel('flagship') = %+v, err=%v; want nova-pro via Label", m2, err)
	}
}

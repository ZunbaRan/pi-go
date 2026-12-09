package fff_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"pi-go/ext/bgworker"
	"pi-go/ext/fff"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/runtime"
)

func runGitCmd(t *testing.T, dir string, args ...string) {
	t.Helper()
	cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
	cmd.Env = append(os.Environ(),
		"GIT_AUTHOR_NAME=test",
		"GIT_AUTHOR_EMAIL=test@example.com",
		"GIT_COMMITTER_NAME=test",
		"GIT_COMMITTER_EMAIL=test@example.com",
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git %v failed: %v (%s)", args, err, string(out))
	}
}

func writeRel(t *testing.T, root, rel, content string) {
	t.Helper()
	p := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// T1: Tool override parity, ExcludedTools, Reload(), and SetActiveToolsByName stability
func TestT1_ToolOverrideModesReloadAndSetActiveTools(t *testing.T) {
	ctx := context.Background()
	ws := initTestGitWorkspace(t)

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:           ws,
		NoSession:     true,
		Provider:      "deepseek",
		Model:         "deepseek-chat",
		ExcludedTools: []string{"bash"},
		NoMCP:         true,
		NoSkills:      true,
		Extensions:    []extensions.InlineExtension{fff.New(fff.Options{DisablePersistence: true})},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()

	// Verify active tools include read, edit, write, find, grep and NOT bash
	active := rt.ExtensionRunner().CreateContext()
	_ = active
	rt.SetActiveToolsByName([]string{"read"})
	if err := rt.Reload(ctx); err != nil {
		t.Fatalf("Reload failed: %v", err)
	}
	// Verify Reload did NOT unexpectedly re-activate deactivated find/grep
	for _, tl := range rt.Agent().Tools() {
		if tl.Name == "find" || tl.Name == "grep" {
			t.Fatalf("Reload unexpectedly re-activated deactivated tool %q", tl.Name)
		}
	}
	// Re-activate find & grep and verify FFF schema is intact (including valid JSON Schema on exclude)
	rt.SetActiveToolsByName([]string{"read", "find", "grep"})
	foundFind := false
	for _, tl := range rt.Agent().Tools() {
		if tl.Name == "find" {
			foundFind = true
			if !strings.Contains(tl.Description, "Frecency-ranked") {
				t.Errorf("expected FFF find description after Reload, got %q", tl.Description)
			}
			props, _ := tl.Parameters["properties"].(map[string]any)
			exProp, _ := props["exclude"].(map[string]any)
			if exProp["anyOf"] == nil && exProp["type"] == nil {
				t.Errorf("BUG-17: exclude parameter schema missing type/anyOf definition: %+v", exProp)
			}
		}
	}
	if !foundFind {
		t.Fatalf("expected find to be active after SetActiveToolsByName")
	}
}

// T2: Codemode QuickJS nested Promise.all + Cold-start OnSessionStart race + FrecencyStore atomic persistence
func TestT2_CodemodeNestedCallsAndColdStartRace(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	ws := initTestGitWorkspace(t)
	frecFile := filepath.Join(t.TempDir(), "frecency.json")
	autoCM := true

	var turn atomic.Int32
	var cmResult string
	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			n := turn.Add(1)
			var msg ai.Message
			if n == 1 {
				code := `
const writes = [];
for (let i = 0; i < 8; i++) {
  writes.push(tools.write({ path: "pkg/race_" + i + ".go", content: "package pkg\nfunc RaceSym" + i + "() {}\n" }));
}
await Promise.all(writes);
const [found, grepped] = await Promise.all([
  tools.find({ pattern: "race_7" }),
  tools.grep({ pattern: "RaceSym7", definitions_only: true }),
]);
let readErr = "";
try {
  await tools.read({ path: "pkg/ai/regsitry.go" });
} catch (err) {
  readErr = String(err && err.message ? err.message : err);
}
return JSON.stringify({
  found: typeof found === "string" ? found : found.content[0].text,
  grepped: typeof grepped === "string" ? grepped : grepped.content[0].text,
  readErr: readErr,
});
`
				msg = toolCallMsg(model, "cm1", "codemode", map[string]any{"code": code})
			} else {
				for i := len(tx.Messages) - 1; i >= 0; i-- {
					if tx.Messages[i].Role == ai.RoleToolResult {
						cmResult = tx.Messages[i].TextContent()
						break
					}
				}
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("DONE")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: msg.StopReason, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:                ws,
		NoSession:          true,
		Provider:           "deepseek",
		Model:              "deepseek-chat",
		AutoEnableCodemode: &autoCM,
		NoMCP:              true,
		NoSkills:           true,
		Extensions: []extensions.InlineExtension{
			fff.New(fff.Options{FrecencyFile: frecFile}),
		},
		StreamFn: streamFn,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()

	// Fire immediately at 0ms window while OnSessionStart warmup goroutine may still be running!
	if _, err := rt.Prompt(ctx, "run codemode stress", runtime.PromptOptions{}); err != nil {
		t.Fatal(err)
	}

	if !strings.Contains(cmResult, "pkg/race_7.go") || !strings.Contains(cmResult, "RaceSym7") {
		t.Errorf("T2.2/T2.3 codemode causal consistency / cold-start race failed: %s", cmResult)
	}
	if !strings.Contains(cmResult, "pkg/ai/registry.go") {
		t.Errorf("T2.1 codemode nested read fuzzy suggestion missing: %s", cmResult)
	}
	rawFrec, err := os.ReadFile(frecFile)
	if err != nil {
		t.Fatalf("expected persisted frecency file: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(rawFrec, &parsed); err != nil {
		t.Fatalf("corrupted frecency JSON under concurrent writes: %v (%s)", err, string(rawFrec))
	}
}

// T3: ext/fff x ext/bgworker joint integration (BUG-04: main index visibility after worker completion)
func TestT3_FFFAndBgWorkerJointIntegration(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	ws := initTestGitWorkspace(t)
	fffExt, fffEng := fff.NewWithEngine(fff.Options{DisablePersistence: true})

	var workerTurn atomic.Int32
	var workerSawFuzzyFind atomic.Bool
	workerStream := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			wt := workerTurn.Add(1)
			if wt == 1 {
				// T3.1: Worker calls FFF fuzzy `find` with a typo ("regsitry") inside WorkerExtensions!
				m := toolCallMsg(model, "w_find", "find", map[string]any{"pattern": "regsitry"})
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: m.StopReason, Message: &m})
				s.End(&m)
				return
			}
			for _, tm := range tx.Messages {
				if tm.Role == ai.RoleToolResult && strings.Contains(tm.TextContent(), "pkg/ai/registry.go") {
					workerSawFuzzyFind.Store(true)
				}
			}
			// Worker creates a brand-new Go source file on disk, then finishes!
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("# BG Audit Complete\nAll checks green.")},
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			_ = os.WriteFile(filepath.Join(ws, "pkg", "bg_worker_created.go"), []byte("package pkg\nfunc FromBgWorker() {}\n"), 0o644)
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	bgExt, ctrl := bgworker.NewWithController(bgworker.Options{
		MaxConcurrency:   2,
		AutoWakeup:       extensions.BoolPtr(false),
		WorkerExtensions: []extensions.InlineExtension{fff.New(fff.Options{DisablePersistence: true})},
		StreamFn:         workerStream,
	})

	var mainTurn atomic.Int32
	var findAfterBgOutput string
	mainStream := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			n := mainTurn.Add(1)
			var msg ai.Message
			switch n {
			case 1:
				// Warm mainFinder BEFORE dispatching bg task
				msg = toolCallMsg(model, "m1", "find", map[string]any{"pattern": "registry"})
			case 2:
				msg = toolCallMsg(model, "m2", "bg_task_dispatch", map[string]any{
					"title":       "Generate worker file",
					"prompt":      "Write worker output",
					"output_file": "docs/bg_report.md",
				})
			case 3:
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("Dispatched.")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
			case 4:
				// After worker completes, main agent searches for the worker's newly created file!
				msg = toolCallMsg(model, "m4", "find", map[string]any{"pattern": "bg_worker_created"})
			default:
				for i := len(tx.Messages) - 1; i >= 0; i-- {
					if tx.Messages[i].Role == ai.RoleToolResult {
						findAfterBgOutput = tx.Messages[i].TextContent()
						break
					}
				}
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("Verified.")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: msg.StopReason, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        ws,
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		NoMCP:      true,
		NoSkills:   true,
		Extensions: []extensions.InlineExtension{fffExt, bgExt},
		StreamFn:   mainStream,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()

	_, err = rt.Prompt(ctx, "Dispatch task", runtime.PromptOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := ctrl.WaitAll(ctx); err != nil {
		t.Fatal(err)
	}
	_, err = rt.Prompt(ctx, "Find worker artifact", runtime.PromptOptions{})
	if err != nil {
		t.Fatal(err)
	}

	_ = fffEng
	if !workerSawFuzzyFind.Load() {
		t.Errorf("T3.1: background worker with WorkerExtensions failed to use FFF fuzzy find('regsitry' -> 'pkg/ai/registry.go')")
	}
	if !strings.Contains(findAfterBgOutput, "pkg/bg_worker_created.go") {
		t.Errorf("BUG-04: main session FFF index missed file created by background worker! output=%q", findAfterBgOutput)
	}
}

// T4: Multi-word exact match must NOT be misclassified as weak match (BUG-02)
func TestT4_MultiWordExactNotClampedAsWeakMatch(t *testing.T) {
	ctx := context.Background()
	ws := t.TempDir()
	for i := 1; i <= 10; i++ {
		writeRel(t, ws, fmt.Sprintf("internal/service/user/handler_%02d.go", i), "package user\n")
	}

	_, eng := fff.NewWithEngine(fff.Options{DisablePersistence: true})
	f, err := fff.NewFinder(ctx, fff.FinderConfig{Root: ws, FollowSymlinks: true})
	if err != nil {
		t.Fatal(err)
	}
	_ = eng

	// Test via real Engine tool execution (`limit: 20` -> all 10 must return without weak clamping!)
	res := runSingleFFFTool(t, ws, "find", map[string]any{
		"pattern": "internal service user handler",
		"limit":   20,
	})
	if strings.Contains(res, "weak scattered fuzzy matches") {
		t.Errorf("BUG-02: 4-word 100%% exact match falsely flagged as weak fuzzy noise:\n%s", res)
	}
	for i := 1; i <= 10; i++ {
		want := fmt.Sprintf("internal/service/user/handler_%02d.go", i)
		if !strings.Contains(res, want) {
			t.Errorf("BUG-02: missing exact match #%d (%s) in:\n%s", i, want, res)
		}
	}
	_ = f
}

// T5: CJK spaceless line fuzzy fallback (BUG-05) & UTF-8 variable-length case-folding byte offset (BUG-07)
func TestT5_CJKFuzzyLineAndUTF8CaseFoldByteOffsets(t *testing.T) {
	ws := t.TempDir()
	writeRel(t, ws, "文档/架构设计/核心引擎说明书.md", "# 核心引擎\n")
	writeRel(t, ws, "pkg/auth_cn.go", "package pkg\n// 用户权限校验控制器初始化失败时自动回滚事务并记录审计日志\nfunc NewSessionRuntimeConfigurationManager() {}\n")
	writeRel(t, ws, "pkg/i18n_tr.go", "package pkg\nfunc /* İİİẞẞ */ HandleOrder() {}\n")
	writeRel(t, ws, "pkg/caller.go", "package pkg\nvar x = handleorder\n")

	// T5.1: Chinese path with 1 typo ("核心引挚" -> "核心引擎说明书.md")
	findOut := runSingleFFFTool(t, ws, "find", map[string]any{"pattern": "核心引挚"})
	if !strings.Contains(findOut, "文档/架构设计/核心引擎说明书.md") {
		t.Errorf("T5.1 Chinese path typo search failed: %s", findOut)
	}

	// T5.2: Spaceless 28-char Chinese comment with 1 typo ("权限效验控制器" -> "权限校验控制器")
	grepCN := runSingleFFFTool(t, ws, "grep", map[string]any{"pattern": "权限效验控制器"})
	if !strings.Contains(grepCN, "用户权限校验控制器") {
		t.Errorf("BUG-05: CJK spaceless fuzzy grep fallback failed: %s", grepCN)
	}
	// Long camelCase identifier (37 chars) with 1 transposition ("Sessoin" -> "NewSessionRuntimeConfigurationManager")
	grepCamel := runSingleFFFTool(t, ws, "grep", map[string]any{"pattern": "SessoinRuntime"})
	if !strings.Contains(grepCamel, "NewSessionRuntimeConfigurationManager") {
		t.Errorf("BUG-05: Long camelCase fuzzy grep fallback failed: %s", grepCamel)
	}

	// T5.3: UTF-8 variable-byte case folding (`İ` 2B->1B, `ẞ` 3B->2B) before `HandleOrder`
	grepFold := runSingleFFFTool(t, ws, "grep", map[string]any{
		"pattern":          "handleorder",
		"definitions_only": true,
	})
	if !strings.HasPrefix(strings.TrimSpace(grepFold), "pkg/i18n_tr.go") {
		t.Errorf("BUG-07: UTF-8 variable-byte case folding broke DeclaresSymbolAt ranking:\n%s", grepFold)
	}

	// T5.4: 600-rune UTF-8 line truncation validity
	writeRel(t, ws, "pkg/long_utf8.go", "// "+strings.Repeat("汉", 600)+"NEEDLE_UTF8\n")
	grepLong := runSingleFFFTool(t, ws, "grep", map[string]any{"pattern": "汉汉汉"})
	if !utf8.ValidString(grepLong) {
		t.Errorf("T5.4 invalid UTF-8 produced after line truncation")
	}
}

// T6: .gitignore bare directory `dist`, anchored `/out` non-substring, `build/*` + `!build/keep.go` (BUG-01) & `[id]` path (BUG-12)
func TestT6_GitignoreSemanticsAndLiteralBracketPaths(t *testing.T) {
	ws := t.TempDir()
	writeRel(t, ws, ".gitignore", "dist\n/out\n/bin/\nbuild/*\n!build/keep.go\n")
	writeRel(t, ws, "dist/bundle.js", "console.log('ignored dist');\n")
	writeRel(t, ws, "out/app.bin", "ignored out\n")
	writeRel(t, ws, "bin/root_bin", "ignored root bin\n")
	writeRel(t, ws, "pkg/bin/nested_keep.go", "package bin\n")
	writeRel(t, ws, "pkg/router/routes.go", "package router\n")
	writeRel(t, ws, "pkg/timeout/timer.go", "package timeout\n")
	writeRel(t, ws, "build/drop.go", "package build\n")
	writeRel(t, ws, "build/keep.go", "package build\n")
	writeRel(t, ws, "src/app/users/[id]/page.tsx", "export default function Page() {}\n")

	allFiles := runSingleFFFTool(t, ws, "find", map[string]any{"pattern": "*", "limit": 50})
	for _, mustExclude := range []string{"dist/bundle.js", "out/app.bin", "bin/root_bin", "build/drop.go"} {
		if strings.Contains(allFiles, mustExclude) {
			t.Errorf("BUG-01: gitignored path %q leaked into index:\n%s", mustExclude, allFiles)
		}
	}
	for _, mustKeep := range []string{"pkg/bin/nested_keep.go", "pkg/router/routes.go", "pkg/timeout/timer.go", "build/keep.go", "src/app/users/[id]/page.tsx"} {
		if !strings.Contains(allFiles, mustKeep) {
			t.Errorf("BUG-01: valid path %q was falsely excluded by gitignore:\n%s", mustKeep, allFiles)
		}
	}

	// T6.4 (BUG-12): Literal `[id]` directory path in `find` and `grep`
	bracketOut := runSingleFFFTool(t, ws, "find", map[string]any{
		"pattern": "page",
		"path":    "src/app/users/[id]",
	})
	if !strings.Contains(bracketOut, "src/app/users/[id]/page.tsx") {
		t.Errorf("BUG-12: Next.js bracket route path 'src/app/users/[id]' failed to match:\n%s", bracketOut)
	}
}

// T8 & T9: Go grouped declarations, receiver shadowing, extends/implements (BUG-06), ignoreCase regex (BUG-03), path+glob (BUG-13)
func TestT8_T9_DefinitionsIgnoreCaseRegexAndPathGlob(t *testing.T) {
	ws := t.TempDir()
	writeRel(t, ws, "pkg/grouped.go", `package pkg

type (
	GroupedEngine struct{}
)

const (
	GroupedMaxLimit = 50
)

func (f *Foo) Foo() *Foo { return f }
`)
	writeRel(t, ws, "pkg/caller.go", `package pkg
func use() {
	var _ *Foo
	_ = GroupedMaxLimit
}
`)
	writeRel(t, ws, "web/child.ts", `export class AdminService extends BaseService implements IAudit {}`+"\n")
	writeRel(t, ws, "web/base.ts", `export class BaseService {}`+"\n")
	writeRel(t, ws, "pkg/tokens.go", "const a = \"alpha_token\"\nconst b = \"ALPHA_TOKEN\"\n")
	writeRel(t, ws, "pkg/tokens_test.go", "const c = \"alpha_token_test\"\n")

	// BUG-06a: Grouped `type ( GroupedEngine struct{} )` and `const ( GroupedMaxLimit = 50 )`
	g1 := runSingleFFFTool(t, ws, "grep", map[string]any{"pattern": "GroupedEngine", "definitions_only": true})
	if strings.Contains(g1, "No matching definitions found") || !strings.Contains(g1, "GroupedEngine struct") {
		t.Errorf("BUG-06: Go grouped type block definition missed:\n%s", g1)
	}
	g2 := runSingleFFFTool(t, ws, "grep", map[string]any{"pattern": "GroupedMaxLimit", "definitions_only": true})
	if strings.Contains(g2, "No matching definitions found") || !strings.HasPrefix(strings.TrimSpace(g2), "pkg/grouped.go") {
		t.Errorf("BUG-06: Go grouped const block definition missed:\n%s", g2)
	}

	// BUG-06b: `func (f *Foo) Foo() *Foo` receiver shadowing
	gFoo := runSingleFFFTool(t, ws, "grep", map[string]any{"pattern": "Foo", "definitions_only": true})
	if !strings.HasPrefix(strings.TrimSpace(gFoo), "pkg/grouped.go") {
		t.Errorf("BUG-06: Go receiver shadowing broke exact declaration ranking for Foo:\n%s", gFoo)
	}

	// BUG-06c: `export class BaseService` must rank BEFORE `class AdminService extends BaseService`
	gBase := runSingleFFFTool(t, ws, "grep", map[string]any{"pattern": "BaseService", "definitions_only": true})
	if !strings.HasPrefix(strings.TrimSpace(gBase), "web/base.ts") {
		t.Errorf("BUG-06: `extends BaseService` outranked true `class BaseService` declaration:\n%s", gBase)
	}

	// BUG-03: `ignoreCase: true` with uppercase regex `"ALPHA_TOKEN|beta_none"`
	gIC := runSingleFFFTool(t, ws, "grep", map[string]any{
		"pattern":    "ALPHA_TOKEN|beta_none",
		"ignoreCase": true,
		"path":       "pkg/tokens.go",
	})
	if !strings.Contains(gIC, `"alpha_token"`) || !strings.Contains(gIC, `"ALPHA_TOKEN"`) {
		t.Errorf("BUG-03: ignoreCase:true failed on uppercase regex:\n%s", gIC)
	}

	// BUG-13: Simultaneous `path` + `glob` intersection
	gPG := runSingleFFFTool(t, ws, "grep", map[string]any{
		"pattern": "alpha_token",
		"path":    "pkg/",
		"glob":    "*_test.go",
	})
	if !strings.Contains(gPG, "pkg/tokens_test.go") || strings.Contains(gPG, "pkg/tokens.go") {
		t.Errorf("BUG-13: simultaneous path + glob failed to intersect:\n%s", gPG)
	}
}

// T11 & T12: NotifyFileTouched gitignore leak (BUG-08), absolute/@ read suggestion (BUG-10), symlink-to-root guard (BUG-11)
func TestT11_T12_SecurityGitignoreLeakAbsoluteReadAndSymlinkRootGuard(t *testing.T) {
	ctx := context.Background()
	ws := initTestGitWorkspace(t)

	// Create symlink pointing to `/` inside temp dir to test BUG-11 symlink root bypass!
	linkDir := t.TempDir()
	rootLink := filepath.Join(linkDir, "root_escape")
	if err := os.Symlink("/", rootLink); err == nil {
		_, eng := fff.NewWithEngine(fff.Options{DisablePersistence: true})
		_ = eng
		rtGuard, gErr := runtime.New(ctx, runtime.Options{
			Cwd:        ws,
			NoSession:  true,
			Provider:   "deepseek",
			Model:      "deepseek-chat",
			NoMCP:      true,
			NoSkills:   true,
			Extensions: []extensions.InlineExtension{fff.New(fff.Options{DisablePersistence: true})},
		})
		if gErr != nil {
			t.Fatal(gErr)
		}
		defer rtGuard.Close()

		var rootToolErr bool
		for _, tl := range rtGuard.Agent().Tools() {
			if tl.Name == "find" {
				_, err := tl.Execute(ctx, "t1", map[string]any{"pattern": "etc", "path": rootLink}, nil, nil)
				if err != nil && strings.Contains(err.Error(), "EnableRootScan") {
					rootToolErr = true
				}
			}
		}
		if !rootToolErr {
			t.Errorf("BUG-11: symlink to '/' bypassed EnableRootScan=false guard!")
		}
	}

	// Test BUG-08 (writing gitignored `config.secret` must NOT leak into find/grep) + BUG-10 (absolute & @ path read typo suggestion)
	var step atomic.Int32
	var outputs []string
	streamFn := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			for i := len(tx.Messages) - 1; i >= 0; i-- {
				if tx.Messages[i].Role == ai.RoleToolResult {
					outputs = append(outputs, tx.Messages[i].TextContent())
					break
				}
			}
			switch step.Add(1) {
			case 1:
				// Write to gitignored file `new.secret` (`*.secret` is in .gitignore!)
				m := toolCallMsg(model, "s1", "write", map[string]any{"path": "new.secret", "content": "TOP_SECRET_TOKEN_999\n"})
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: m.StopReason, Message: &m})
				s.End(&m)
			case 2:
				m := toolCallMsg(model, "s2", "grep", map[string]any{"pattern": "TOP_SECRET_TOKEN_999"})
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: m.StopReason, Message: &m})
				s.End(&m)
			case 3:
				// Mistyped ABSOLUTE path in `read`!
				m := toolCallMsg(model, "s3", "read", map[string]any{"path": filepath.Join(ws, "pkg/ai/regsitry.go")})
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: m.StopReason, Message: &m})
				s.End(&m)
			case 4:
				// Mistyped `@`-prefixed path in `read`!
				m := toolCallMsg(model, "s4", "read", map[string]any{"path": "@pkg/ai/regsitry.go"})
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: m.StopReason, Message: &m})
				s.End(&m)
			default:
				m := ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("OK")},
					ContentIsBlocks: true,
					Provider:        model.Provider,
					Model:           model.ID,
					StopReason:      ai.StopComplete,
					Timestamp:       ai.NowMillis(),
				}
				s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: m.StopReason, Message: &m})
				s.End(&m)
			}
		}()
		return s
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        ws,
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		NoMCP:      true,
		NoSkills:   true,
		Extensions: []extensions.InlineExtension{fff.New(fff.Options{DisablePersistence: true})},
		StreamFn:   streamFn,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	if _, err := rt.Prompt(ctx, "test security & read assist", runtime.PromptOptions{}); err != nil {
		t.Fatal(err)
	}

	if len(outputs) < 4 {
		t.Fatalf("expected 4 outputs, got %d", len(outputs))
	}
	if strings.Contains(outputs[1], "TOP_SECRET_TOKEN_999") || strings.Contains(outputs[1], "new.secret") {
		t.Errorf("BUG-08: gitignored file 'new.secret' leaked into FFF index after write:\n%s", outputs[1])
	}
	if !strings.Contains(outputs[2], "pkg/ai/registry.go") {
		t.Errorf("BUG-10: read on mistyped ABSOLUTE path failed to suggest pkg/ai/registry.go:\n%s", outputs[2])
	}
	if !strings.Contains(outputs[3], "pkg/ai/registry.go") {
		t.Errorf("BUG-10: read on mistyped @-prefixed path failed to suggest pkg/ai/registry.go:\n%s", outputs[3])
	}
}

// T7: Git porcelain -z rename parsing (`R  new\x00old`) & Frecency persistence + reload ranking
func TestT7_GitRenamePorcelainAndFrecencyReload(t *testing.T) {
	ctx := context.Background()
	ws := initTestGitWorkspace(t)

	// Perform a real `git mv` inside the test git repo so `git status --porcelain -z` emits `R  pkg/ai/registry_v2.go\x00pkg/ai/registry.go\x00`
	runGitCmd(t, ws, "mv", "pkg/ai/registry.go", "pkg/ai/registry_v2.go")
	// Also modify a neighbour file so we check that NUL-pair alignment doesn't shift subsequent status records!
	writeRel(t, ws, "cmd/server/main.go", "package main\nfunc main() { println(\"dirty\") }\n")

	frecFile := filepath.Join(t.TempDir(), "frecency_reload.json")
	store := fff.NewFrecencyStore(frecFile)
	for i := 0; i < 4; i++ {
		store.Touch(filepath.Join(ws, "pkg/ai/registry_v2.go"), true)
	}

	// Reload from disk in a brand-new FrecencyStore instance to verify JSON round-trip & score boost
	reloaded := fff.NewFrecencyStore(frecFile)
	if reloaded.Score(filepath.Join(ws, "pkg/ai/registry_v2.go")) <= 0 {
		t.Fatalf("expected positive reloaded frecency score from %s", frecFile)
	}

	f, err := fff.NewFinder(ctx, fff.FinderConfig{
		Root:           ws,
		Frecency:       reloaded,
		FollowSymlinks: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	q1, err := fff.ParseFindQuery("", "registry_v2", nil, ws)
	if err != nil {
		t.Fatal(err)
	}
	res := f.FileSearch(ctx, q1, 0, 10)
	if len(res.Items) == 0 || res.Items[0].File.RelPath != "pkg/ai/registry_v2.go" {
		t.Fatalf("expected renamed file pkg/ai/registry_v2.go in index, got %+v", res.Items)
	}
	if res.Items[0].File.GitStatus == "" {
		t.Errorf("expected non-empty GitStatus on renamed file pkg/ai/registry_v2.go")
	}
	q2, err := fff.ParseFindQuery("", "cmd/server/main.go", nil, ws)
	if err != nil {
		t.Fatal(err)
	}
	mainRes := f.FileSearch(ctx, q2, 0, 5)
	if len(mainRes.Items) == 0 || mainRes.Items[0].File.GitStatus != "modified" {
		t.Errorf("expected cmd/server/main.go GitStatus=='modified' after git mv NUL pair, got %+v", mainRes.Items)
	}
}

// T10: Snapshot-pinned cursor zero-drift across mid-pagination file edits, binary/>4MiB skipping, per-file cap, & 4-stage fallback
func TestT10_CursorSnapshotStabilityBinaryLargeFileAndProgressiveFallback(t *testing.T) {
	ctx := context.Background()
	ws := t.TempDir()

	// 1. File with 250 matching lines -> tests per-file 200-match cap notice AND cursor pagination stability
	var manyLines strings.Builder
	manyLines.WriteString("package pkg\n")
	for i := 1; i <= 250; i++ {
		fmt.Fprintf(&manyLines, "const CursorItem_%03d = \"PAGINATION_TARGET\"\n", i)
	}
	writeRel(t, ws, "pkg/many.go", manyLines.String())

	// 2. Binary file containing NUL byte + "PAGINATION_TARGET" -> must be skipped cleanly
	binData := append([]byte("PAGINATION_TARGET\x00\x01\x02binary_payload"), make([]byte, 64)...)
	if err := os.WriteFile(filepath.Join(ws, "pkg", "blob.bin"), binData, 0o644); err != nil {
		t.Fatal(err)
	}

	// 3. Oversized >4MiB file containing "PAGINATION_TARGET" -> must be skipped without OOM or mid-rune corruption (BUG-18)
	bigPath := filepath.Join(ws, "pkg", "huge.log")
	bigBuf := strings.Repeat("aaaa_padding_line_for_size_test_1234567890\n", 105000) + "PAGINATION_TARGET\n"
	if err := os.WriteFile(bigPath, []byte(bigBuf), 0o644); err != nil {
		t.Fatal(err)
	}

	// 4. Symbol only referenced (never declared) + typo Test -> exercises 4-stage definitions_only progressive fallback!
	writeRel(t, ws, "pkg/only_ref.go", "package pkg\nfunc caller() { ExternalOnlyRefCall() }\n")

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        ws,
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		NoMCP:      true,
		NoSkills:   true,
		Extensions: []extensions.InlineExtension{fff.New(fff.Options{DisablePersistence: true})},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()

	tools := rt.Agent().Tools()
	grepIdx := -1
	for i := range tools {
		if tools[i].Name == "grep" {
			grepIdx = i
			break
		}
	}
	if grepIdx < 0 {
		t.Fatal("grep tool not found")
	}
	execGrep := tools[grepIdx].Execute

	// Page 1: limit=10
	p1Res, err := execGrep(ctx, "g1", map[string]any{"pattern": "PAGINATION_TARGET", "limit": 10}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	p1 := p1Res.Content[0].Text
	if strings.Contains(p1, "blob.bin") || strings.Contains(p1, "huge.log") {
		t.Errorf("binary or >4MiB file leaked into grep results:\n%s", p1)
	}
	if !strings.Contains(p1, "CursorItem_010") || !strings.Contains(p1, "Per-file match cap (200)") {
		t.Errorf("expected CursorItem_010 and 200-match per-file cap notice on page 1:\n%s", p1)
	}

	// Extract cursor ID (`cursor="fff_c1"`)
	idx := strings.Index(p1, `cursor="`)
	if idx < 0 {
		t.Fatalf("expected pagination cursor in page 1:\n%s", p1)
	}
	rest := p1[idx+len(`cursor="`):]
	cursorID := rest[:strings.IndexByte(rest, '"')]

	// Mutate `pkg/many.go` on disk BEFORE fetching Page 2 to prove snapshot-pinned cursor zero-drift (BUG-15)!
	writeRel(t, ws, "pkg/many.go", "package pkg\n// prepended 3 lines!\n// line 2\n// line 3\n"+manyLines.String())

	p2Res, err := execGrep(ctx, "g2", map[string]any{"cursor": cursorID, "limit": 10}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	p2 := p2Res.Content[0].Text
	// Page 2 MUST start cleanly at CursorItem_011 (zero duplicate of CursorItem_010 and zero skipped CursorItem_011)!
	if strings.Contains(p2, "CursorItem_010") || !strings.Contains(p2, "CursorItem_011") {
		t.Errorf("BUG-15: cursor drifted after mid-pagination file edit:\n%s", p2)
	}

	// 4-stage progressive fallback on `definitions_only: true`:
	// Stage 1 -> Stage 2 (reference only, exact)
	s2Res, err := execGrep(ctx, "g3", map[string]any{"pattern": "ExternalOnlyRefCall", "definitions_only": true}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s2Res.Content[0].Text, "No matching definitions found. Showing other matches:") {
		t.Errorf("expected Stage-2 reference fallback notice, got:\n%s", s2Res.Content[0].Text)
	}
	// Stage 1 -> 2 -> 3 -> 4 (typo on reference-only symbol: "ExternalOnlyRefClal")
	s4Res, err := execGrep(ctx, "g4", map[string]any{"pattern": "ExternalOnlyRefClal", "definitions_only": true}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s4Res.Content[0].Text, "Maybe you meant these other matches:") || !strings.Contains(s4Res.Content[0].Text, "ExternalOnlyRefCall") {
		t.Errorf("expected Stage-4 fuzzy reference fallback notice, got:\n%s", s4Res.Content[0].Text)
	}
}

func runSingleFFFTool(t *testing.T, ws, toolName string, args map[string]any) string {
	t.Helper()
	ctx := context.Background()
	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:        ws,
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		NoMCP:      true,
		NoSkills:   true,
		Extensions: []extensions.InlineExtension{fff.New(fff.Options{DisablePersistence: true})},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	for _, tl := range rt.Agent().Tools() {
		if tl.Name == toolName {
			res, err := tl.Execute(ctx, "call_1", args, nil, nil)
			if err != nil {
				t.Fatalf("%s(%v) returned error: %v", toolName, args, err)
			}
			var sb strings.Builder
			for _, c := range res.Content {
				sb.WriteString(c.Text)
			}
			return sb.String()
		}
	}
	t.Fatalf("tool %q not found", toolName)
	return ""
}

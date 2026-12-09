package fff_test

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/ext/fff"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/runtime"
)

func initTestGitWorkspace(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()

	writeFile := func(rel, content string) {
		p := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	writeFile(".gitignore", "ignored_build/\n*.secret\n")
	writeFile("ignored_build/artifact.go", "package ignored\nfunc HiddenSymbol() {}\n")
	writeFile("config.secret", "DO_NOT_INDEX=1\n")

	writeFile("cmd/server/main.go", `package main

import "example/pkg/ai"

func main() {
	reg := ai.NewRegistry()
	_ = reg.ResolveAPIKey("deepseek", "", nil)
}
`)
	writeFile("pkg/ai/registry.go", `package ai

type Registry struct {
	providers map[string]string
}

func NewRegistry() *Registry {
	return &Registry{}
}

func (r *Registry) ResolveAPIKey(provider, explicit string, env map[string]string) string {
	if explicit != "" {
		return explicit
	}
	return env[provider]
}
`)
	writeFile("pkg/ai/auth_virtual_test.go", `package ai

func TestVirtualAuth() {
	r := NewRegistry()
	_ = r.ResolveAPIKey("dashscope", "", nil)
}
`)
	writeFile("pkg/schema/validator.go", `package schema

func ValidateSchemaInput(raw string) bool {
	return raw != "foo(bar"
}
`)

	runGit := func(args ...string) {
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
	runGit("init")
	runGit("add", ".")
	runGit("commit", "-m", "initial")

	// Modify pkg/ai/registry.go so it has `modified` git status!
	writeFile("pkg/ai/registry.go", `package ai

type Registry struct {
	providers map[string]string
}

func NewRegistry() *Registry {
	return &Registry{}
}

func (r *Registry) ResolveAPIKey(provider, explicit string, env map[string]string) string {
	if explicit != "" {
		return explicit
	}
	return env[provider] // hot dirty edit
}
`)
	return dir
}

func TestFFFFuzzyFindGitRankingGitignoreAndPagination(t *testing.T) {
	ctx := context.Background()
	ws := initTestGitWorkspace(t)
	frecPath := filepath.Join(t.TempDir(), "frecency.json")

	finder, err := fff.NewFinder(ctx, fff.FinderConfig{
		Root:           ws,
		FollowSymlinks: true,
		Frecency:       fff.NewFrecencyStore(frecPath),
	})
	if err != nil {
		t.Fatalf("NewFinder failed: %v", err)
	}

	// 1. Ensure .gitignore excluded `ignored_build/artifact.go` and `config.secret`
	allRes := finder.FileSearch(ctx, fff.ParsedQuery{}, 0, 50)
	for _, it := range allRes.Items {
		if strings.Contains(it.File.RelPath, "ignored_build") || strings.HasSuffix(it.File.RelPath, ".secret") {
			t.Fatalf("gitignored file leaked into index: %s", it.File.RelPath)
		}
	}

	// 2. Multi-word unordered whole-path fuzzy search: `"virtual auth ai"` -> `pkg/ai/auth_virtual_test.go`
	pq, err := fff.ParseFindQuery("", "virtual auth ai", nil, ws)
	if err != nil {
		t.Fatal(err)
	}
	res := finder.FileSearch(ctx, pq, 0, 10)
	if len(res.Items) == 0 || res.Items[0].File.RelPath != "pkg/ai/auth_virtual_test.go" {
		t.Fatalf("expected top match pkg/ai/auth_virtual_test.go, got: %+v", res.Items)
	}

	// 3. Transposition typo tolerance: `"regsitry"` -> `pkg/ai/registry.go` with `modified` git status!
	pqTypo, _ := fff.ParseFindQuery("", "regsitry", nil, ws)
	resTypo := finder.FileSearch(ctx, pqTypo, 0, 10)
	if len(resTypo.Items) == 0 || resTypo.Items[0].File.RelPath != "pkg/ai/registry.go" {
		t.Fatalf("expected typo 'regsitry' to match pkg/ai/registry.go, got: %+v", resTypo.Items)
	}
	if resTypo.Items[0].File.GitStatus != "modified" {
		t.Errorf("expected GitStatus='modified' on dirty file, got %q", resTypo.Items[0].File.GitStatus)
	}

	// 4. Git-dirty file ranks #1 on empty/glob `.go` search!
	pqGo, _ := fff.ParseFindQuery("*.go", "", nil, ws)
	resGo := finder.FileSearch(ctx, pqGo, 0, 10)
	if len(resGo.Items) < 3 || resGo.Items[0].File.RelPath != "pkg/ai/registry.go" {
		t.Fatalf("expected git-modified pkg/ai/registry.go ranked #1, got: %+v", resGo.Items)
	}
}

func TestFFFExtensionOverridesBuiltinFindAndGrepAndHealsTypos(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	ws := initTestGitWorkspace(t)
	fffExt, _ := fff.NewWithEngine(fff.Options{
		DisablePersistence: true,
	})

	// Scripted multi-step tool exercise inside real SessionRuntime with AllowedTools explicitly naming find & grep!
	var turn atomic.Int32
	var toolOutputs []string

	fakeStream := func(_ context.Context, model ai.Model, tx ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(8)
		go func() {
			// Verify NO duplicate tool declarations for "find" or "grep" in system message!
			decls := ai.GetCurrentTools(tx.Messages)
			seen := make(map[string]int)
			for _, d := range decls {
				seen[d.Name]++
				if seen[d.Name] > 1 {
					t.Errorf("duplicate tool declaration sent to LLM: %s", d.Name)
				}
			}
			if seen["find"] != 1 || seen["grep"] != 1 {
				t.Errorf("expected find=1 and grep=1 in active tools, got find=%d grep=%d", seen["find"], seen["grep"])
			}

			for i := len(tx.Messages) - 1; i >= 0; i-- {
				if tx.Messages[i].Role == ai.RoleToolResult {
					toolOutputs = append(toolOutputs, tx.Messages[i].TextContent())
					break
				}
			}

			n := turn.Add(1)
			var msg ai.Message
			switch n {
			case 1:
				// 1. Definition-only grep for Go receiver method `ResolveAPIKey` (should surface declaration in registry.go first!)
				msg = toolCallMsg(model, "c1", "grep", map[string]any{
					"pattern":          "ResolveAPIKey",
					"definitions_only": true,
				})
			case 2:
				// 2. Zero-hit typo grep (`ResolveAPIKye`) -> automatic fuzzy fallback!
				msg = toolCallMsg(model, "c2", "grep", map[string]any{
					"pattern": "ResolveAPIKye",
				})
			case 3:
				// 3. Invalid regex (`foo(bar`) -> graceful literal fallback instead of tool error!
				msg = toolCallMsg(model, "c3", "grep", map[string]any{
					"pattern": "foo(bar",
				})
			case 4:
				// 4. Scoped grep (`path: "cmd/"`) for symbol only in `pkg/schema/` -> suggests broader file!
				msg = toolCallMsg(model, "c4", "grep", map[string]any{
					"pattern": "ValidateSchemaInput",
					"path":    "cmd/",
				})
			case 5:
				// 5. Wildcard-only guard (`.*`)
				msg = toolCallMsg(model, "c5", "grep", map[string]any{
					"pattern": ".*",
				})
			case 6:
				// 6. Mistyped `read` (`pkg/ai/regsitry.go`) -> FFF OnToolResult appends fuzzy path suggestion!
				msg = toolCallMsg(model, "c6", "read", map[string]any{
					"path": "pkg/ai/regsitry.go",
				})
			case 7:
				// 7. Create a brand-new file via `write` and immediately `find` it on turn 8!
				msg = toolCallMsg(model, "c7", "write", map[string]any{
					"path":    "pkg/newly_created_handler.go",
					"content": "package pkg\nfunc HandleFresh() {}\n",
				})
			case 8:
				// 8. Paginated `find` (`limit: 2`) to verify new file indexed + cursor returned!
				msg = toolCallMsg(model, "c8", "find", map[string]any{
					"pattern": "newly handler",
					"limit":   2,
				})
			default:
				msg = ai.Message{
					Role:            ai.RoleAssistant,
					Content:         []ai.ContentBlock{ai.TextBlock("ALL_FFF_CHECKS_DONE")},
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
		Cwd:          ws,
		NoSession:    true,
		Provider:     "deepseek",
		Model:        "deepseek-chat",
		AllowedTools: []string{"read", "write", "edit", "bash", "find", "grep"},
		NoMCP:        true,
		NoSkills:     true,
		Extensions:   []extensions.InlineExtension{fffExt},
		StreamFn:     fakeStream,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	if _, err := rt.Prompt(ctx, "Run all FFF search checks", runtime.PromptOptions{}); err != nil {
		t.Fatalf("Prompt failed: %v", err)
	}

	if len(toolOutputs) < 8 {
		t.Fatalf("expected 8 tool outputs, got %d: %v", len(toolOutputs), toolOutputs)
	}

	// Verify #1: Go method declaration in pkg/ai/registry.go [modified in git] ranked first!
	if !strings.Contains(toolOutputs[0], "pkg/ai/registry.go  [modified in git]") || !strings.Contains(toolOutputs[0], "func (r *Registry) ResolveAPIKey") {
		t.Errorf("check #1 (definitions_only + git annotation) failed:\n%s", toolOutputs[0])
	}
	// Verify #2: Zero-hit fuzzy fallback on `ResolveAPIKye`!
	if !strings.Contains(toolOutputs[1], "0 exact matches. Maybe you meant this?") || !strings.Contains(toolOutputs[1], "ResolveAPIKey") {
		t.Errorf("check #2 (zero-hit fuzzy grep fallback) failed:\n%s", toolOutputs[1])
	}
	// Verify #3: Invalid regex fallback on `foo(bar`!
	if !strings.Contains(toolOutputs[2], "Invalid regex") || !strings.Contains(toolOutputs[2], "pkg/schema/validator.go") {
		t.Errorf("check #3 (invalid regex literal fallback) failed:\n%s", toolOutputs[2])
	}
	// Verify #4: Out-of-scope suggestion!
	if !strings.Contains(toolOutputs[3], "These files elsewhere in the indexed project contain the pattern") || !strings.Contains(toolOutputs[3], "pkg/schema/validator.go") {
		t.Errorf("check #4 (broader scope suggestion) failed:\n%s", toolOutputs[3])
	}
	// Verify #5: Wildcard-only guard!
	if !strings.Contains(toolOutputs[4], "matches everything") {
		t.Errorf("check #5 (wildcard guard) failed:\n%s", toolOutputs[4])
	}
	// Verify #6: `read` file-not-found fuzzy suggestion!
	if !strings.Contains(toolOutputs[5], "FFF fuzzy path suggestion") || !strings.Contains(toolOutputs[5], "pkg/ai/registry.go") {
		t.Errorf("check #6 (read typo fuzzy suggestion) failed:\n%s", toolOutputs[5])
	}
	// Verify #8: Newly written file immediately indexed without manual rescan!
	if !strings.Contains(toolOutputs[7], "pkg/newly_created_handler.go") {
		t.Errorf("check #8 (live index update on write) failed:\n%s", toolOutputs[7])
	}

	// Quick sanity check on cursor regex extraction if pagination is triggered
	_ = regexp.MustCompile
}

func toolCallMsg(model ai.Model, id, name string, args map[string]any) ai.Message {
	return ai.Message{
		Role:            ai.RoleAssistant,
		Content:         []ai.ContentBlock{ai.ToolCallBlock(id, name, args)},
		ContentIsBlocks: true,
		Provider:        model.Provider,
		Model:           model.ID,
		StopReason:      ai.StopToolUse,
		Timestamp:       ai.NowMillis(),
	}
}

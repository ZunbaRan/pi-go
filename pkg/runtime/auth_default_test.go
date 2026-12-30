package runtime_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/acp"
	"pi-go/pkg/ai/deepseek"
	"pi-go/pkg/ai/openai"
	"pi-go/pkg/runtime"
	"pi-go/pkg/session"
)

func isolatedDefaultRegistry(antigravityAuthed bool) *ai.Registry {
	reg := runtime.DefaultRegistry()
	if p, ok := reg.Provider(acp.ProviderID); ok {
		p.HasAuth = func(map[string]string) bool { return antigravityAuthed }
		reg.RegisterProvider(*p)
	}
	return reg
}

func TestResolveInitialModelSelectsAuthenticatedProvider(t *testing.T) {
	t.Setenv("DEEPSEEK_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")

	t.Run("selects openai when OPENAI_API_KEY is set and DEEPSEEK_API_KEY is unset", func(t *testing.T) {
		dir := t.TempDir()
		rt, err := runtime.New(context.Background(), runtime.Options{
			Cwd:            dir,
			AgentDir:       dir,
			NoSession:      true,
			NoContextFiles: true,
			NoExtensions:   true,
			NoSkills:       true,
			Registry:       isolatedDefaultRegistry(false),
			Env:            map[string]string{"OPENAI_API_KEY": "sk-test-openai"},
		})
		if err != nil {
			t.Fatalf("runtime.New failed: %v", err)
		}
		defer rt.Close()

		got := rt.GetState().Model
		if got.Provider != openai.OpenAIProviderID {
			t.Fatalf("expected provider %q, got %q (model=%q)", openai.OpenAIProviderID, got.Provider, got.ID)
		}
		if got.ID == "" {
			t.Fatal("expected non-empty openai model ID")
		}
	})

	t.Run("selects openai-codex when auth.json holds openai-codex OAuth token", func(t *testing.T) {
		dir := t.TempDir()
		store, err := ai.LoadAuthStorage(filepath.Join(dir, "auth.json"))
		if err != nil {
			t.Fatalf("LoadAuthStorage: %v", err)
		}
		if err := store.Set(openai.OpenAICodexProviderID, ai.Credential{
			Type:    ai.CredentialOAuth,
			Access:  "codex-access-token",
			Refresh: "codex-refresh-token",
			Expires: ai.NowMillis() + 3_600_000,
		}); err != nil {
			t.Fatalf("store.Set: %v", err)
		}

		rt, err := runtime.New(context.Background(), runtime.Options{
			Cwd:            dir,
			AgentDir:       dir,
			NoSession:      true,
			NoContextFiles: true,
			NoExtensions:   true,
			NoSkills:       true,
			Registry:       isolatedDefaultRegistry(false),
		})
		if err != nil {
			t.Fatalf("runtime.New failed: %v", err)
		}
		defer rt.Close()

		got := rt.GetState().Model
		if got.Provider != openai.OpenAICodexProviderID {
			t.Fatalf("expected provider %q, got %q (model=%q)", openai.OpenAICodexProviderID, got.Provider, got.ID)
		}
	})

	t.Run("selects antigravity when antigravity HasAuth is true", func(t *testing.T) {
		dir := t.TempDir()
		rt, err := runtime.New(context.Background(), runtime.Options{
			Cwd:            dir,
			AgentDir:       dir,
			NoSession:      true,
			NoContextFiles: true,
			NoExtensions:   true,
			NoSkills:       true,
			Registry:       isolatedDefaultRegistry(true),
		})
		if err != nil {
			t.Fatalf("runtime.New failed: %v", err)
		}
		defer rt.Close()

		got := rt.GetState().Model
		if got.Provider != acp.ProviderID {
			t.Fatalf("expected provider %q, got %q (model=%q)", acp.ProviderID, got.Provider, got.ID)
		}
	})

	t.Run("keeps deepseek when DEEPSEEK_API_KEY is set", func(t *testing.T) {
		dir := t.TempDir()
		rt, err := runtime.New(context.Background(), runtime.Options{
			Cwd:            dir,
			AgentDir:       dir,
			NoSession:      true,
			NoContextFiles: true,
			NoExtensions:   true,
			NoSkills:       true,
			Registry:       isolatedDefaultRegistry(true),
			Env: map[string]string{
				"DEEPSEEK_API_KEY": "sk-test-deepseek",
				"OPENAI_API_KEY":   "sk-test-openai",
			},
		})
		if err != nil {
			t.Fatalf("runtime.New failed: %v", err)
		}
		defer rt.Close()

		got := rt.GetState().Model
		if got.Provider != deepseek.ProviderID || got.ID != deepseek.DefaultModelID {
			t.Fatalf("expected %s/%s, got %s/%s", deepseek.ProviderID, deepseek.DefaultModelID, got.Provider, got.ID)
		}
	})

	t.Run("falls back to deepseek/deepseek-flash when no provider has credentials", func(t *testing.T) {
		dir := t.TempDir()
		rt, err := runtime.New(context.Background(), runtime.Options{
			Cwd:            dir,
			AgentDir:       dir,
			NoSession:      true,
			NoContextFiles: true,
			NoExtensions:   true,
			NoSkills:       true,
			Registry:       isolatedDefaultRegistry(false),
		})
		if err != nil {
			t.Fatalf("runtime.New failed: %v", err)
		}
		defer rt.Close()

		got := rt.GetState().Model
		if got.Provider != deepseek.ProviderID || got.ID != deepseek.DefaultModelID {
			t.Fatalf("expected fallback %s/%s, got %s/%s", deepseek.ProviderID, deepseek.DefaultModelID, got.Provider, got.ID)
		}
	})
}

func TestResolveInitialModelPrecedenceOverAuthenticatedDefault(t *testing.T) {
	t.Setenv("DEEPSEEK_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")

	t.Run("explicit provider/model overrides authenticated default", func(t *testing.T) {
		dir := t.TempDir()
		rt, err := runtime.New(context.Background(), runtime.Options{
			Cwd:            dir,
			AgentDir:       dir,
			NoSession:      true,
			NoContextFiles: true,
			NoExtensions:   true,
			NoSkills:       true,
			Provider:       deepseek.ProviderID,
			Model:          "deepseek-chat",
			Registry:       isolatedDefaultRegistry(false),
			Env:            map[string]string{"OPENAI_API_KEY": "sk-test-openai"},
		})
		if err != nil {
			t.Fatalf("runtime.New failed: %v", err)
		}
		defer rt.Close()

		got := rt.GetState().Model
		if got.Provider != deepseek.ProviderID || got.ID != "deepseek-chat" {
			t.Fatalf("expected deepseek/deepseek-chat, got %s/%s", got.Provider, got.ID)
		}
	})

	t.Run("settings.json defaultProvider overrides authenticated default", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{"defaultProvider":"deepseek","defaultModel":"deepseek-reasoner"}`), 0o600); err != nil {
			t.Fatalf("write settings.json: %v", err)
		}
		rt, err := runtime.New(context.Background(), runtime.Options{
			Cwd:            dir,
			AgentDir:       dir,
			NoSession:      true,
			NoContextFiles: true,
			NoExtensions:   true,
			NoSkills:       true,
			Registry:       isolatedDefaultRegistry(false),
			Env:            map[string]string{"OPENAI_API_KEY": "sk-test-openai"},
		})
		if err != nil {
			t.Fatalf("runtime.New failed: %v", err)
		}
		defer rt.Close()

		got := rt.GetState().Model
		if got.Provider != deepseek.ProviderID || got.ID != "deepseek-reasoner" {
			t.Fatalf("expected deepseek/deepseek-reasoner, got %s/%s", got.Provider, got.ID)
		}
	})

	t.Run("restored session model overrides authenticated default", func(t *testing.T) {
		dir := t.TempDir()
		mgr, err := session.Create(dir, dir, nil)
		if err != nil {
			t.Fatalf("session.Create: %v", err)
		}
		if _, err := mgr.AppendModelChange(deepseek.ProviderID, "deepseek-chat"); err != nil {
			t.Fatalf("AppendModelChange: %v", err)
		}
		if _, err := mgr.AppendMessage(ai.NewUserTextMessage("hello")); err != nil {
			t.Fatalf("AppendMessage user: %v", err)
		}
		if _, err := mgr.AppendMessage(ai.Message{
			Role:            ai.RoleAssistant,
			Content:         []ai.ContentBlock{ai.TextBlock("hi")},
			ContentIsBlocks: true,
			Provider:        deepseek.ProviderID,
			Model:           "deepseek-chat",
			StopReason:      ai.StopComplete,
			Timestamp:       ai.NowMillis(),
		}); err != nil {
			t.Fatalf("AppendMessage assistant: %v", err)
		}

		rt, err := runtime.New(context.Background(), runtime.Options{
			Cwd:            dir,
			AgentDir:       dir,
			SessionFile:    mgr.SessionFile(),
			NoContextFiles: true,
			NoExtensions:   true,
			NoSkills:       true,
			Registry:       isolatedDefaultRegistry(false),
			Env:            map[string]string{"OPENAI_API_KEY": "sk-test-openai"},
		})
		if err != nil {
			t.Fatalf("runtime.New failed: %v", err)
		}
		defer rt.Close()

		got := rt.GetState().Model
		if got.Provider != deepseek.ProviderID || got.ID != "deepseek-chat" {
			t.Fatalf("expected restored deepseek/deepseek-chat, got %s/%s", got.Provider, got.ID)
		}
	})
}

func TestEnsureDefaultProvider(t *testing.T) {
	dir := t.TempDir()
	settingsPath := filepath.Join(dir, "settings.json")

	// Seed with another setting but no defaultProvider
	if err := os.WriteFile(settingsPath, []byte("{\n  \"defaultThinkingLevel\": \"high\"\n}\n"), 0o600); err != nil {
		t.Fatalf("write settings.json: %v", err)
	}

	updated, active, err := runtime.EnsureDefaultProvider(dir, "openai-codex")
	if err != nil {
		t.Fatalf("EnsureDefaultProvider: %v", err)
	}
	if !updated || active != "openai-codex" {
		t.Fatalf("expected updated=true active=openai-codex, got updated=%v active=%q", updated, active)
	}

	raw, err := os.ReadFile(settingsPath)
	if err != nil {
		t.Fatalf("read settings.json: %v", err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal settings.json: %v", err)
	}
	if doc["defaultProvider"] != "openai-codex" {
		t.Fatalf("expected defaultProvider=openai-codex, got %v", doc["defaultProvider"])
	}
	if doc["defaultThinkingLevel"] != "high" {
		t.Fatalf("expected existing defaultThinkingLevel=high to be preserved, got %v", doc["defaultThinkingLevel"])
	}

	// Second call must NOT overwrite existing defaultProvider
	updated, active, err = runtime.EnsureDefaultProvider(dir, "openai")
	if err != nil {
		t.Fatalf("EnsureDefaultProvider second call: %v", err)
	}
	if updated || active != "openai-codex" {
		t.Fatalf("expected updated=false active=openai-codex, got updated=%v active=%q", updated, active)
	}
}

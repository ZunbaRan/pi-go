package builtins

import (
	"context"
	"strings"
	"testing"

	"pi-go/pkg/ai"
)

func TestEveryBuiltinModelHasADriver(t *testing.T) {
	r := ai.NewRegistry()
	Register(r)
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // nothing may reach the network
	providers := map[string]bool{}
	for _, m := range r.AllModels() {
		providers[m.Provider] = true
		if m.ContextWindow <= 0 || m.MaxTokens <= 0 || len(m.Input) == 0 {
			t.Errorf("%s/%s lacks capabilities: %+v", m.Provider, m.ID, m)
		}
		res := r.Stream(ctx, m, ai.TranscriptContext{}, ai.StreamOptions{APIKey: "k"}).Result()
		if strings.Contains(res.ErrorMessage, "No API driver") {
			t.Errorf("%s/%s: %s", m.Provider, m.ID, res.ErrorMessage)
		}
	}
	for _, id := range []string{"deepseek", "openai", "openai-codex", "anthropic", "kimi-coding", "google", "openrouter", "github-copilot", "moonshot", "zai-coding-plan", "volcengine", "opencode-go", "aihubmix"} {
		if !providers[id] {
			t.Errorf("provider %s has no models", id)
		}
	}
	for _, id := range []string{"azure", "ollama", "cloudflare-ai-gateway"} {
		if _, ok := r.Provider(id); !ok {
			t.Errorf("provider %s is not registered", id)
		}
	}
	if first := r.AllModels()[0].Provider; first != "deepseek" {
		t.Errorf("the default provider is %s, want deepseek", first)
	}
}

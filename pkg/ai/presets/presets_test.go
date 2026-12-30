package presets

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"pi-go/pkg/ai/anthropic"
	"pi-go/pkg/ai/google"
	"pi-go/pkg/ai/openai"
)

func TestPresets(t *testing.T) {
	t.Setenv("CLOUDFLARE_ACCOUNT_ID", "")
	t.Setenv("CLOUDFLARE_GATEWAY_ID", "")
	t.Setenv("OLLAMA_HOST", "")
	seen := map[string]bool{}
	for _, p := range All() {
		if p.ID == "" || seen[p.ID] {
			t.Errorf("bad or repeated ID %q", p.ID)
		}
		seen[p.ID] = true
		for name := range p.Headers {
			if strings.EqualFold(name, "APP-Code") {
				t.Errorf("%s sends an APP-Code header", p.ID)
			}
		}
		if p.ID != CloudflareAIGatewayID && p.BaseURL == "" {
			t.Errorf("%s has no base URL", p.ID)
		}
	}
	if len(seen) != 7 {
		t.Errorf("%d presets, want 7", len(seen))
	}
}

func TestCloudflare(t *testing.T) {
	p := CloudflareAIGateway("acct", "gw")
	if p.BaseURL != "https://api.cloudflare.com/client/v4/accounts/acct/ai/v1" || len(p.Models) == 0 || p.Models[0].Headers["cf-aig-gateway-id"] != "gw" {
		t.Errorf("provider = %+v", p)
	}
}

func TestOllamaBaseURL(t *testing.T) {
	for in, want := range map[string]string{
		"":                      "http://localhost:11434/v1",
		"0.0.0.0":               "http://127.0.0.1:11434/v1",
		"box:9000":              "http://box:9000/v1",
		"https://ollama.corp/":  "https://ollama.corp/v1",
		"http://h:1/custom/v1/": "http://h:1/custom/v1",
	} {
		if got := ollamaBaseURL(in); got != want {
			t.Errorf("%q -> %q, want %q", in, got, want)
		}
	}
}

func TestURLAndProtocolMapping(t *testing.T) {
	for _, old := range []string{"", "https://opencode.ai/zen/go/v1/", "https://opencode.ai/zen/v1", "https://opencode.ai/inference/v1"} {
		if got := ResolveOpenCodeGoBaseURL(old); got != OpenCodeGoBaseURL {
			t.Errorf("%q -> %q", old, got)
		}
	}
	if got := ResolveOpenCodeGoBaseURL("https://mine.example/v1"); got != "https://mine.example/v1" {
		t.Errorf("custom URL became %q", got)
	}
	if got := ResolveAIHubMixBaseURL("https://aihubmix.com/v1"); got != AIHubMixBaseURL {
		t.Errorf("aihubmix -> %q", got)
	}
	for id, want := range map[string]string{
		"glm-5.4": openai.DriverName, "qwen4-max": anthropic.DriverName, "minimax-m4": anthropic.DriverName,
		"gpt-6-sol": openai.ResponsesDriverName, "grok-4.7": openai.ResponsesDriverName, "gemini-4-neon": google.DriverName,
	} {
		if got := OpenCodeGoAPI(id); got != want {
			t.Errorf("%s -> %s, want %s", id, got, want)
		}
	}
	if OpenCodeGo().SessionHeader == "" {
		t.Error("OpenCode Go rejects requests without a session header")
	}
}

func TestDiscoverModels(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			w.WriteHeader(404)
			return
		}
		io.WriteString(w, `{"data":[{"id":"llama3.2-vision:latest"},{"id":"unknown-model"}]}`)
	}))
	defer srv.Close()
	p := Ollama()
	p.BaseURL = srv.URL + "/v1"
	models, err := DiscoverModels(context.Background(), nil, p, "")
	if err != nil || len(models) != 2 {
		t.Fatalf("models = %+v, %v", models, err)
	}
	if !models[0].SupportsImages() || models[1].SupportsImages() || models[1].ContextWindow <= 0 || models[0].Provider != OllamaID {
		t.Errorf("models = %+v", models)
	}
}

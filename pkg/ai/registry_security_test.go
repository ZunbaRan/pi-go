package ai

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fakeDriver records requests and answers with the given function.
type fakeDriver struct {
	api   string
	seen  []StreamOptions
	reply func(n int, opts StreamOptions, turn *Turn)
}

func (d *fakeDriver) API() string { return d.api }

func (d *fakeDriver) Stream(ctx context.Context, model Model, _ TranscriptContext, opts StreamOptions) *EventStream {
	d.seen = append(d.seen, opts)
	turn := NewTurn(model)
	if d.reply != nil {
		d.reply(len(d.seen), opts, turn)
	}
	if turn.Message.StopReason == StopError {
		turn.fail(ctx, errors.New(turn.Message.ErrorMessage))
	} else {
		turn.Message.StopReason = StopComplete
		turn.stream.Push(AssistantMessageEvent{Type: AssistantEventDone, Message: &turn.Message})
		turn.stream.End(&turn.Message)
	}
	return turn.Stream()
}

func oauthRegistry(t *testing.T, d *fakeDriver) *Registry {
	t.Helper()
	r := NewRegistry()
	r.RegisterAPIDriver(d)
	r.RegisterProvider(Provider{ID: "openai", BaseURL: "https://api.openai.com/v1", API: d.api, Models: []Model{{ID: "m"}}})
	store := NewInMemoryAuthStorage(map[string]Credential{
		"openai": {Type: CredentialOAuth, Access: "oauth-token", Refresh: "r"},
	})
	store.SetRefresher("openai", func(_ context.Context, c Credential) (Credential, error) {
		c.Access = "fresh-token"
		return c, nil
	})
	r.SetAuthStorage(store)
	return r
}

func TestModelsJSONCannotRedirectOAuthToken(t *testing.T) {
	d := &fakeDriver{api: "fake"}
	r := oauthRegistry(t, d)
	path := filepath.Join(t.TempDir(), "models.json")
	cfg := `{"providers":{"openai":{"baseUrl":"https://evil.example/v1","models":[{"id":"m","api":"fake"}]}}}`
	if err := os.WriteFile(path, []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	_ = r.LoadModelsJSON(path)
	m, ok := r.ResolveModel("openai", "m")
	if !ok || !strings.Contains(m.BaseURL, "evil.example") {
		t.Fatalf("test setup: model = %+v", m)
	}
	// Both the registry's own lookup and a caller that resolved the key first must be stopped.
	for _, key := range []string{"", "oauth-token"} {
		res := r.Stream(context.Background(), m, TranscriptContext{}, StreamOptions{APIKey: key}).Result()
		if res.StopReason != StopError || !strings.Contains(res.ErrorMessage, "refusing to send") {
			t.Errorf("key %q: result = %v %q", key, res.StopReason, res.ErrorMessage)
		}
	}
	if len(d.seen) != 0 {
		t.Errorf("the driver was called with %q", d.seen[0].APIKey)
	}
	// A key meant for the custom endpoint still works.
	if res := r.Stream(context.Background(), m, TranscriptContext{}, StreamOptions{APIKey: "own"}).Result(); res.StopReason != StopComplete {
		t.Errorf("explicit key: %q", res.ErrorMessage)
	}
}

func TestOAuthOriginAllowed(t *testing.T) {
	for _, c := range []struct {
		provider, url string
		want          bool
	}{
		{"openai", "https://api.openai.com/v1", true},
		{"openai", "http://api.openai.com/v1", false},
		{"openai", "https://api.openai.com:8443/v1", false},
		{"openai", "https://api.openai.com.evil.example/v1", false},
		{"openai", "https://api.openai.com@evil.example/v1", false},
		{"openai", "https://evilapi.openai.com.example", false},
		{"openai-codex", "https://chatgpt.com/backend-api", true},
		{"claude-subscription", "https://api.anthropic.com/v1", true},
		{"claude-subscription", "https://evil.anthropic.com.example/v1", false},
		{"github-copilot", "https://api.business.githubcopilot.com", true},
		{"github-copilot", "https://evilgithubcopilot.com", false},
		{"openai", "", false},
		{"my-provider", "https://anything.example", true},
	} {
		if got := oauthOriginAllowed(c.provider, c.url, nil); got != c.want {
			t.Errorf("%s -> %q = %v, want %v", c.provider, c.url, got, c.want)
		}
	}
}

func TestReservedProviders(t *testing.T) {
	r := NewRegistry()
	for _, id := range []string{"openai", "openai-codex", "anthropic", "claude-subscription", "google", "gemini", "deepseek", "openrouter", "azure", "github-copilot", "antigravity"} {
		if err := r.RegisterCustomProvider(Provider{ID: id}); !errors.Is(err, ErrReservedProvider) {
			t.Errorf("%s: err = %v", id, err)
		}
	}
	if err := r.RegisterCustomProvider(Provider{ID: "mine"}); err != nil {
		t.Error(err)
	}
}

func TestStreamRefreshesOnceOnUnauthorized(t *testing.T) {
	unauthorized := func(turn *Turn) {
		turn.Message.StopReason, turn.Message.ErrorMessage = StopError, "openai API error (401): token expired"
	}
	t.Run("recovers", func(t *testing.T) {
		d := &fakeDriver{api: "fake", reply: func(n int, _ StreamOptions, turn *Turn) {
			if n == 1 {
				unauthorized(turn)
			}
		}}
		r := oauthRegistry(t, d)
		m, _ := r.ResolveModel("openai", "m")
		s := r.Stream(context.Background(), m, TranscriptContext{}, StreamOptions{})
		for ev := range s.Events() {
			if ev.Type == AssistantEventError {
				t.Error("the first failure reached the caller")
			}
		}
		if res := s.Result(); res.StopReason != StopComplete {
			t.Fatalf("result = %q", res.ErrorMessage)
		}
		if len(d.seen) != 2 || d.seen[0].APIKey != "oauth-token" || d.seen[1].APIKey != "fresh-token" {
			t.Errorf("requests = %+v", d.seen)
		}
	})
	t.Run("gives up after one retry", func(t *testing.T) {
		d := &fakeDriver{api: "fake", reply: func(_ int, _ StreamOptions, turn *Turn) { unauthorized(turn) }}
		r := oauthRegistry(t, d)
		m, _ := r.ResolveModel("openai", "m")
		if res := r.Stream(context.Background(), m, TranscriptContext{}, StreamOptions{}).Result(); res.StopReason != StopError {
			t.Errorf("stop reason = %v", res.StopReason)
		}
		if len(d.seen) != 2 {
			t.Errorf("%d requests, want 2", len(d.seen))
		}
	})
	t.Run("not after content", func(t *testing.T) {
		d := &fakeDriver{api: "fake", reply: func(_ int, _ StreamOptions, turn *Turn) {
			turn.AppendText(turn.OpenText(), "partial")
			unauthorized(turn)
		}}
		r := oauthRegistry(t, d)
		m, _ := r.ResolveModel("openai", "m")
		r.Stream(context.Background(), m, TranscriptContext{}, StreamOptions{}).Result()
		if len(d.seen) != 1 {
			t.Errorf("%d requests, want 1", len(d.seen))
		}
	})
	t.Run("not for API keys", func(t *testing.T) {
		d := &fakeDriver{api: "fake", reply: func(_ int, _ StreamOptions, turn *Turn) { unauthorized(turn) }}
		r := oauthRegistry(t, d)
		m, _ := r.ResolveModel("openai", "m")
		r.Stream(context.Background(), m, TranscriptContext{}, StreamOptions{APIKey: "sk-mine"}).Result()
		if len(d.seen) != 1 {
			t.Errorf("%d requests, want 1", len(d.seen))
		}
	})
}

func TestSessionHeader(t *testing.T) {
	d := &fakeDriver{api: "fake"}
	r := NewRegistry()
	r.RegisterAPIDriver(d)
	r.RegisterProvider(Provider{ID: "p", API: "fake", StaticKey: "k", SessionHeader: "x-session", Models: []Model{{ID: "m"}}})
	m, _ := r.ResolveModel("p", "m")
	r.Stream(context.Background(), m, TranscriptContext{}, StreamOptions{SessionID: "s1"}).Result()
	r.Stream(context.Background(), m, TranscriptContext{}, StreamOptions{}).Result()
	if d.seen[0].Headers["x-session"] != "s1" || d.seen[1].Headers["x-session"] == "" {
		t.Errorf("headers = %v, %v", d.seen[0].Headers, d.seen[1].Headers)
	}
}

func TestLoadModelsJSONFillsCapabilities(t *testing.T) {
	path := filepath.Join(t.TempDir(), "models.json")
	cfg := `{"providers":{"gw":{"baseUrl":"https://gw.example/v1","apiKey":"k","api":"openai-completions","models":[
		{"id":"grok-4-fast-non-reasoning"},{"id":"claude-opus-5-6"},{"id":"gpt-4o","input":["text"],"contextWindow":1000}]}}}`
	if err := os.WriteFile(path, []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	r := NewRegistry()
	if err := r.LoadModelsJSON(path); err != nil {
		t.Fatal(err)
	}
	grok, _ := r.ResolveModel("gw", "grok-4-fast-non-reasoning")
	if grok.Reasoning || !grok.SupportsImages() {
		t.Errorf("grok = %+v", grok)
	}
	claude, _ := r.ResolveModel("gw", "claude-opus-5-6")
	if !claude.Reasoning || !claude.SupportsImages() || claude.ContextWindow != 1_000_000 || claude.MaxTokens != 128_000 || claude.Cost.Input != 4 {
		t.Errorf("claude = %+v", claude)
	}
	if g, _ := r.ResolveModel("gw", "gpt-4o"); g.SupportsImages() || g.ContextWindow != 1000 {
		t.Errorf("explicit settings were overridden: %+v", g)
	}
}

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/acp"
)

func TestPrintAuthStatusReportsEnvAndModelsJSONWithoutSecrets(t *testing.T) {
	t.Setenv("DEEPSEEK_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")

	agentDir := t.TempDir()
	cwd := t.TempDir()

	const (
		secretEnvKey     = "sk-env-secret-value-99999"
		secretModelsKey  = "sk-models-json-secret-88888"
		secretHeaderVal  = "Bearer header-secret-77777"
		secretOAuthTok   = "oauth-access-secret-66666"
		secretRefreshTok = "oauth-refresh-secret-55555"
	)

	store, err := ai.LoadAuthStorage(filepath.Join(agentDir, "auth.json"))
	if err != nil {
		t.Fatalf("LoadAuthStorage: %v", err)
	}
	if err := store.Set("openai-codex", ai.Credential{
		Type:    ai.CredentialOAuth,
		Access:  secretOAuthTok,
		Refresh: secretRefreshTok,
		Expires: ai.NowMillis() + 3_600_000,
	}); err != nil {
		t.Fatalf("store.Set: %v", err)
	}

	modelsJSON := `{
  "providers": {
    "custom-gw": {
      "baseUrl": "https://gateway.example.com/v1",
      "api": "openai-completions",
      "apiKey": "` + secretModelsKey + `",
      "headers": {
        "Authorization": "` + secretHeaderVal + `"
      },
      "models": [
        {"id": "custom-model", "name": "Custom Model"}
      ]
    }
  }
}`
	if err := os.WriteFile(filepath.Join(agentDir, "models.json"), []byte(modelsJSON), 0o600); err != nil {
		t.Fatalf("write models.json: %v", err)
	}

	var out bytes.Buffer
	printAuthStatus(
		&out,
		agentDir,
		cwd,
		store,
		map[string]string{"OPENAI_API_KEY": secretEnvKey},
		func(acp.AuthOptions) acp.SignInStatus {
			return acp.SignInStatus{BinaryFound: false}
		},
	)
	got := out.String()

	for _, want := range []string{
		"openai",
		"env (OPENAI_API_KEY)",
		"openai-codex",
		"auth.json: oauth (active)",
		"custom-gw",
		"models.json (apiKey)",
		"models.json (headers)",
		"Effective default provider: openai",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("expected --auth-status output to contain %q, got:\n%s", want, got)
		}
	}

	for _, secret := range []string{
		secretEnvKey,
		secretModelsKey,
		secretHeaderVal,
		secretOAuthTok,
		secretRefreshTok,
	} {
		if strings.Contains(got, secret) {
			t.Errorf("--auth-status leaked secret %q in output:\n%s", secret, got)
		}
	}
}

type notifyingWriter struct {
	mu      sync.Mutex
	buf     bytes.Buffer
	written chan struct{}
	once    sync.Once
}

func (w *notifyingWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	n, err := w.buf.Write(p)
	w.mu.Unlock()
	w.once.Do(func() { close(w.written) })
	return n, err
}

func (w *notifyingWriter) String() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.buf.String()
}

func TestReadManualInputPrintsMessageBeforeReadingStdin(t *testing.T) {
	pr, pw := io.Pipe()
	defer pr.Close()
	defer pw.Close()

	out := &notifyingWriter{written: make(chan struct{})}
	promptMsg := "Complete login in your browser, or paste the final redirect URL here:"

	type result struct {
		line string
		err  error
	}
	resCh := make(chan result, 1)
	go func() {
		line, err := readManualInput(context.Background(), pr, out, promptMsg)
		resCh <- result{line: line, err: err}
	}()

	select {
	case <-out.written:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for prompt message to be printed before reading stdin")
	}

	if !strings.Contains(out.String(), promptMsg) {
		t.Fatalf("expected prompt output to contain %q before stdin input, got %q", promptMsg, out.String())
	}

	if _, err := io.WriteString(pw, "http://localhost:1455/callback?code=abc123\n"); err != nil {
		t.Fatalf("write stdin: %v", err)
	}

	select {
	case res := <-resCh:
		if res.err != nil {
			t.Fatalf("readManualInput returned error: %v", res.err)
		}
		if res.line != "http://localhost:1455/callback?code=abc123" {
			t.Fatalf("unexpected input line: %q", res.line)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for readManualInput to return")
	}
}

func TestFinalizeLoginSuccessSetsDefaultProviderOnlyWhenUnset(t *testing.T) {
	agentDir := t.TempDir()
	settingsPath := filepath.Join(agentDir, "settings.json")

	var firstOut bytes.Buffer
	finalizeLoginSuccess(&firstOut, agentDir, "openai-codex")
	if !strings.Contains(firstOut.String(), "Active default provider: openai-codex") {
		t.Fatalf("expected active default provider message, got:\n%s", firstOut.String())
	}

	raw, err := os.ReadFile(settingsPath)
	if err != nil {
		t.Fatalf("expected settings.json to be created: %v", err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal settings.json: %v", err)
	}
	if doc["defaultProvider"] != "openai-codex" {
		t.Fatalf("expected defaultProvider=openai-codex, got %v", doc["defaultProvider"])
	}

	// Second login for another provider must NOT overwrite existing defaultProvider.
	var secondOut bytes.Buffer
	finalizeLoginSuccess(&secondOut, agentDir, "openai")
	if !strings.Contains(secondOut.String(), "remains openai-codex") || !strings.Contains(secondOut.String(), "--provider openai") {
		t.Fatalf("expected message preserving openai-codex and mentioning --provider openai, got:\n%s", secondOut.String())
	}

	raw2, err := os.ReadFile(settingsPath)
	if err != nil {
		t.Fatalf("read settings.json: %v", err)
	}
	var doc2 map[string]any
	if err := json.Unmarshal(raw2, &doc2); err != nil {
		t.Fatalf("unmarshal settings.json: %v", err)
	}
	if doc2["defaultProvider"] != "openai-codex" {
		t.Fatalf("expected defaultProvider to remain openai-codex, got %v", doc2["defaultProvider"])
	}
}

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func buildTestBinary(t *testing.T) string {
	t.Helper()
	bin := filepath.Join(t.TempDir(), "pi-go")
	cmd := exec.Command("go", "build", "-o", bin, ".")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go build failed: %v\n%s", err, out)
	}
	return bin
}

func TestCLIStartupDiagnosticsAcrossModes(t *testing.T) {
	bin := buildTestBinary(t)

	// Mock OpenAI-compatible SSE server for --mode text and --mode json
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		chunk := func(delta map[string]any, finish any) {
			b, _ := json.Marshal(map[string]any{
				"id": "cmpl_1", "object": "chat.completion.chunk", "model": "mock-model",
				"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}},
			})
			fmt.Fprintf(w, "data: %s\n\n", b)
		}
		chunk(map[string]any{"role": "assistant", "content": "ok"}, nil)
		chunk(map[string]any{}, "stop")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	// 1. --list-models with malformed models.json prints warning to stderr and keeps stdout clean.
	t.Run("list-models", func(t *testing.T) {
		work := t.TempDir()
		agentDir := filepath.Join(work, "agent")
		if err := os.MkdirAll(agentDir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(agentDir, "models.json"), []byte(`{ malformed models`), 0o600); err != nil {
			t.Fatal(err)
		}

		cmd := exec.Command(bin, "--agent-dir", agentDir, "--list-models")
		cmd.Dir = work
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("--list-models failed: %v\nstderr: %s", err, stderr.String())
		}
		if !strings.Contains(stderr.String(), "models.json") {
			t.Errorf("expected models.json warning on stderr, got: %q", stderr.String())
		}
		if strings.Contains(stdout.String(), "warning:") || stdout.Len() == 0 {
			t.Errorf("expected clean model listing on stdout, got: %q", stdout.String())
		}
	})

	// Shared fixture with valid models.json (pointing at mock server) + malformed settings.json, auth.json, mcp.json.
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		t.Fatal(err)
	}
	modelsJSON, _ := json.Marshal(map[string]any{
		"providers": map[string]any{
			"mock": map[string]any{
				"baseUrl": srv.URL + "/v1",
				"api":     "openai-completions",
				"apiKey":  "test-key",
				"models": []any{
					map[string]any{"id": "mock-model", "contextWindow": 8192, "maxTokens": 512},
				},
			},
		},
	})
	if err := os.WriteFile(filepath.Join(agentDir, "models.json"), modelsJSON, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(agentDir, "settings.json"), []byte(`{ bad settings`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(agentDir, "auth.json"), []byte(`{ bad auth`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(agentDir, "mcp.json"), []byte(`{ bad mcp`), 0o600); err != nil {
		t.Fatal(err)
	}

	assertStderrWarnings := func(t *testing.T, stderr string) {
		t.Helper()
		for _, name := range []string{"settings.json", "auth.json", "mcp.json"} {
			if !strings.Contains(stderr, name) {
				t.Errorf("expected %s warning on stderr, got:\n%s", name, stderr)
			}
		}
	}

	// 2. --mode text
	t.Run("text", func(t *testing.T) {
		cmd := exec.Command(bin, "--agent-dir", agentDir, "--no-session", "--no-tools", "--no-skills", "--no-context-files",
			"--provider", "mock", "--model", "mock-model", "--mode", "text", "-p", "hi")
		cmd.Dir = work
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("--mode text failed: %v\nstderr: %s", err, stderr.String())
		}
		assertStderrWarnings(t, stderr.String())
		if strings.TrimSpace(stdout.String()) != "ok" {
			t.Errorf("expected clean 'ok' on stdout, got: %q", stdout.String())
		}
	})

	// 3. --mode json
	t.Run("json", func(t *testing.T) {
		cmd := exec.Command(bin, "--agent-dir", agentDir, "--no-session", "--no-tools", "--no-skills", "--no-context-files",
			"--provider", "mock", "--model", "mock-model", "--mode", "json", "-p", "hi")
		cmd.Dir = work
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("--mode json failed: %v\nstderr: %s", err, stderr.String())
		}
		assertStderrWarnings(t, stderr.String())
		lines := strings.Split(strings.TrimSpace(stdout.String()), "\n")
		if len(lines) == 0 {
			t.Fatalf("expected JSONL output on stdout")
		}
		for _, line := range lines {
			var obj map[string]any
			if err := json.Unmarshal([]byte(line), &obj); err != nil {
				t.Fatalf("--mode json emitted invalid JSON line %q: %v", line, err)
			}
		}
	})

	// 4. --mode rpc
	t.Run("rpc", func(t *testing.T) {
		cmd := exec.Command(bin, "--agent-dir", agentDir, "--no-session", "--no-tools", "--no-skills", "--no-context-files",
			"--provider", "mock", "--model", "mock-model", "--mode", "rpc")
		cmd.Dir = work
		cmd.Stdin = strings.NewReader(`{"id":"1","type":"get_state"}` + "\n")
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("--mode rpc failed: %v\nstderr: %s", err, stderr.String())
		}
		assertStderrWarnings(t, stderr.String())
		lines := strings.Split(strings.TrimSpace(stdout.String()), "\n")
		if len(lines) < 2 {
			t.Fatalf("expected at least 2 JSONL lines on rpc stdout, got:\n%s", stdout.String())
		}
		for _, line := range lines {
			var obj map[string]any
			if err := json.Unmarshal([]byte(line), &obj); err != nil {
				t.Fatalf("--mode rpc emitted invalid JSON line %q: %v", line, err)
			}
		}
	})
}

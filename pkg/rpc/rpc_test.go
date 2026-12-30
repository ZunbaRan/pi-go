package rpc_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/rpc"
	"pi-go/pkg/runtime"
)

func TestRPCProtocolLifecycleForkAndAutoRetry(t *testing.T) {
	var reqCount atomic.Int32

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := reqCount.Add(1)
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)

		// Request #1: simulate transient 503 overload to exercise session-level auto-retry!
		if n == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":{"message":"503 server overloaded"}}`))
			return
		}

		w.Header().Set("Content-Type", "text/event-stream")
		chunk := func(delta map[string]any, finish any) {
			b, _ := json.Marshal(map[string]any{
				"id": "cmpl_1", "object": "chat.completion.chunk", "model": "fake-reasoner",
				"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}},
				"usage":   map[string]any{"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35},
			})
			fmt.Fprintf(w, "data: %s\n\n", b)
			w.(http.Flusher).Flush()
		}
		chunk(map[string]any{"role": "assistant", "reasoning_content": "thinking..."}, nil)
		chunk(map[string]any{"content": "Hello\u2028RPC world!"}, nil)
		chunk(map[string]any{}, "stop")
		fmt.Fprint(w, "data: [DONE]\n\n")
	})}
	go srv.Serve(ln)
	t.Cleanup(func() { srv.Close() })

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	modelsJSON, _ := json.Marshal(map[string]any{
		"providers": map[string]any{
			"fake": map[string]any{
				"baseUrl": "http://" + ln.Addr().String() + "/v1",
				"api":     "openai-completions",
				"apiKey":  "test-key",
				"models": []any{
					map[string]any{"id": "fake-reasoner", "reasoning": true, "contextWindow": 32000, "maxTokens": 1024},
				},
			},
		},
	})
	_ = os.WriteFile(filepath.Join(agentDir, "models.json"), modelsJSON, 0o600)
	_ = os.WriteFile(filepath.Join(agentDir, "SYSTEM.md"), []byte("Custom RPC system prompt."), 0o600)

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		Provider:       "fake",
		Model:          "fake-reasoner",
		ThinkingLevel:  ai.ThinkingLow,
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoMCP:          true,
		RetrySettings: &runtime.RetrySettings{
			Enabled:    true,
			MaxRetries: 2,
			BaseDelay:  20, // fast 20ms backoff for unit test
			MaxDelay:   100,
		},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	rpcSrv := rpc.NewServer(rt, outW)

	doneSrv := make(chan error, 1)
	go func() {
		err := rpcSrv.Serve(ctx, inR)
		_ = outW.Close()
		doneSrv <- err
	}()

	linesCh := make(chan map[string]any, 128)
	go func() {
		br := bufio.NewReader(outR)
		for {
			raw, err := br.ReadBytes('\n')
			raw = bytes.TrimSpace(raw)
			if len(raw) > 0 {
				var m map[string]any
				if json.Unmarshal(raw, &m) == nil {
					linesCh <- m
				}
			}
			if err != nil {
				close(linesCh)
				return
			}
		}
	}()

	send := func(m map[string]any) {
		b, _ := json.Marshal(m)
		_, _ = inW.Write(append(b, '\n'))
	}

	waitResp := func(id string) map[string]any {
		t.Helper()
		for m := range linesCh {
			if m["type"] == "response" && m["id"] == id {
				return m
			}
		}
		t.Fatalf("EOF waiting for response %s", id)
		return nil
	}

	// 1. get_state
	send(map[string]any{"id": "1", "type": "get_state"})
	stResp := waitResp("1")
	if stResp["success"] != true {
		t.Fatalf("get_state failed: %+v", stResp)
	}

	// 2. prompt -> triggers 503 -> auto_retry_start -> retry -> auto_retry_end -> text_delta -> agent_settled!
	send(map[string]any{"id": "2", "type": "prompt", "message": "ping\u2028line"})

	var sawRetryStart, sawRetryEnd, sawTextDelta bool
	var collectedText strings.Builder
	for m := range linesCh {
		switch m["type"] {
		case "auto_retry_start":
			sawRetryStart = true
		case "auto_retry_end":
			if m["success"] == true {
				sawRetryEnd = true
			}
		case "message_update":
			ame, _ := m["assistantMessageEvent"].(map[string]any)
			if ame["type"] == "text_delta" {
				sawTextDelta = true
				s, _ := ame["delta"].(string)
				collectedText.WriteString(s)
			}
		case "agent_settled":
			if m["aborted"] != false {
				t.Errorf("expected aborted=false on agent_settled, got %+v", m)
			}
			goto settled
		}
	}
settled:
	if !sawRetryStart || !sawRetryEnd {
		t.Errorf("expected auto_retry_start and auto_retry_end, got start=%v end=%v", sawRetryStart, sawRetryEnd)
	}
	if !sawTextDelta || collectedText.String() != "Hello\u2028RPC world!" {
		t.Errorf("unexpected streamed text: %q", collectedText.String())
	}

	// 3. get_fork_messages & fork & get_session_stats
	send(map[string]any{"id": "3", "type": "get_fork_messages"})
	fmResp := waitResp("3")
	fmData, _ := fmResp["data"].(map[string]any)
	fMsgs, _ := fmData["messages"].([]any)
	if len(fMsgs) != 1 {
		t.Fatalf("expected 1 forkable user message, got %+v", fMsgs)
	}
	entryID := fMsgs[0].(map[string]any)["entryId"].(string)

	send(map[string]any{"id": "4", "type": "get_session_stats"})
	statsResp := waitResp("4")
	if statsResp["success"] != true {
		t.Fatalf("get_session_stats failed: %+v", statsResp)
	}

	send(map[string]any{"id": "5", "type": "fork", "entryId": entryID})
	forkResp := waitResp("5")
	if forkResp["success"] != true {
		t.Fatalf("fork failed: %+v", forkResp)
	}

	_ = inW.Close()
	if err := <-doneSrv; err != nil {
		t.Errorf("rpc server returned error: %v", err)
	}
}

func TestRPCStartupDiagnosticsAndGetState(t *testing.T) {
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		t.Fatal(err)
	}
	settingsPath := filepath.Join(agentDir, "settings.json")
	mcpPath := filepath.Join(agentDir, "mcp.json")
	if err := os.WriteFile(settingsPath, []byte(`{ broken settings`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mcpPath, []byte(`{ broken mcp`), 0o600); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoSkills:       true,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	var outBuf bytes.Buffer
	inBuf := bytes.NewBufferString(`{"id":"st-1","type":"get_state"}` + "\n")
	srv := rpc.NewServer(rt, &outBuf)
	if err := srv.Serve(ctx, inBuf); err != nil {
		t.Fatalf("Serve failed: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(outBuf.String()), "\n")
	if len(lines) < 2 {
		t.Fatalf("expected startup_diagnostics event and get_state response, got %d lines:\n%s", len(lines), outBuf.String())
	}

	sawStartupEvent := false
	sawStateDiags := false
	for _, raw := range lines {
		var obj map[string]any
		if err := json.Unmarshal([]byte(raw), &obj); err != nil {
			t.Fatalf("RPC stdout emitted non-JSON line %q: %v", raw, err)
		}
		if obj["type"] == "startup_diagnostics" {
			diags, _ := obj["diagnostics"].([]any)
			if len(diags) >= 2 {
				sawStartupEvent = true
			}
		}
		if obj["type"] == "response" && obj["id"] == "st-1" && obj["command"] == "get_state" {
			data, _ := obj["data"].(map[string]any)
			diags, _ := data["diagnostics"].([]any)
			rawData, _ := json.Marshal(diags)
			if strings.Contains(string(rawData), "settings.json") && strings.Contains(string(rawData), "mcp.json") {
				sawStateDiags = true
			}
		}
	}
	if !sawStartupEvent {
		t.Errorf("expected startup_diagnostics event on RPC stdout, got:\n%s", outBuf.String())
	}
	if !sawStateDiags {
		t.Errorf("expected get_state data.diagnostics to include settings.json and mcp.json, got:\n%s", outBuf.String())
	}
}

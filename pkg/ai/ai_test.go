package ai_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/deepseek"
)

func TestDeepSeekThinkingAndReasoningContentReplay(t *testing.T) {
	var reqCount atomic.Int32
	var capturedBodies []map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer sk-test-deepseek" {
			t.Errorf("Authorization = %q, want Bearer sk-test-deepseek", got)
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		capturedBodies = append(capturedBodies, body)
		n := reqCount.Add(1)

		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)

		if n == 1 {
			// Turn 1: emit reasoning_content + tool_call chunks + usage with prompt_cache_hit_tokens
			chunks := []string{
				`{"id":"cmpl-1","model":"deepseek-v4-flash","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Let me check "}}]}`,
				`{"id":"cmpl-1","model":"deepseek-v4-flash","choices":[{"index":0,"delta":{"reasoning_content":"the weather."}}]}`,
				`{"id":"cmpl-1","model":"deepseek-v4-flash","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_w1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":"}}]}}]}`,
				`{"id":"cmpl-1","model":"deepseek-v4-flash","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Shenzhen\"}"}}]}}]}`,
				`{"id":"cmpl-1","model":"deepseek-v4-flash","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":30,"prompt_cache_hit_tokens":60,"completion_tokens_details":{"reasoning_tokens":12}}}`,
			}
			for _, c := range chunks {
				fmt.Fprintf(w, "data: %s\n\n", c)
				flusher.Flush()
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
			flusher.Flush()
			return
		}

		// Turn 2: verify assistant message replayed reasoning_content
		chunks := []string{
			`{"id":"cmpl-2","model":"deepseek-v4-flash","choices":[{"index":0,"delta":{"role":"assistant","content":"26°C and sunny."}}]}`,
			`{"id":"cmpl-2","model":"deepseek-v4-flash","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":150,"completion_tokens":10}}`,
		}
		for _, c := range chunks {
			fmt.Fprintf(w, "data: %s\n\n", c)
			flusher.Flush()
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer srv.Close()

	reg := deepseek.NewDefaultRegistry()
	model, ok := reg.ResolveModel("deepseek", "deepseek-v4-flash")
	if !ok {
		t.Fatal("deepseek-v4-flash not found")
	}
	model.BaseURL = srv.URL

	tools := []ai.ToolDeclaration{{
		Name:        "get_weather",
		Description: "Get city weather",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"city": map[string]any{"type": "string"},
			},
			"required": []any{"city"},
		},
	}}
	tx := ai.NormalizeContext("You are helpful.", tools, []ai.Message{
		ai.NewUserTextMessage("Weather in Shenzhen?"),
	})

	var thinkBuf strings.Builder
	stream1 := reg.Stream(context.Background(), model, tx, ai.StreamOptions{
		Env:       map[string]string{"DEEPSEEK_API_KEY": "sk-test-deepseek"},
		Reasoning: ai.ThinkingLow,
	})
	for ev := range stream1.Events() {
		if ev.Type == ai.AssistantEventThinkingDelta {
			thinkBuf.WriteString(ev.Delta)
		}
	}
	msg1 := stream1.Result()
	if msg1.StopReason != ai.StopToolUse {
		t.Fatalf("msg1 StopReason = %q, err = %q", msg1.StopReason, msg1.ErrorMessage)
	}
	if thinkBuf.String() != "Let me check the weather." {
		t.Errorf("thinking = %q", thinkBuf.String())
	}
	if msg1.Usage == nil || msg1.Usage.Input != 40 || msg1.Usage.CacheRead != 60 || msg1.Usage.Reasoning != 12 {
		t.Errorf("unexpected usage: %+v", msg1.Usage)
	}

	// Verify request 1 had DeepSeek thinking enabled + max_tokens
	thinkingField, _ := capturedBodies[0]["thinking"].(map[string]any)
	if thinkingField["type"] != "enabled" {
		t.Errorf("thinking payload = %#v, want enabled", capturedBodies[0]["thinking"])
	}
	if _, hasMaxTok := capturedBodies[0]["max_tokens"]; !hasMaxTok {
		t.Errorf("expected max_tokens field for deepseek")
	}

	// Turn 2: append assistant message + toolResult, plus an assistant message with NO thinking to test empty "" fallback
	tx.Messages = append(tx.Messages, msg1, ai.Message{
		Role:            ai.RoleToolResult,
		ToolCallID:      "call_w1",
		ToolName:        "get_weather",
		Content:         []ai.ContentBlock{ai.TextBlock("26C sunny")},
		ContentIsBlocks: true,
		Timestamp:       ai.NowMillis(),
	})

	stream2 := reg.Stream(context.Background(), model, tx, ai.StreamOptions{
		Env:       map[string]string{"DEEPSEEK_API_KEY": "sk-test-deepseek"},
		Reasoning: ai.ThinkingOff,
	})
	msg2 := stream2.Result()
	if msg2.StopReason != ai.StopComplete || msg2.TextContent() != "26°C and sunny." {
		t.Fatalf("msg2 = %+v", msg2)
	}

	// Verify request 2 sent reasoning_content on the assistant message and thinking disabled
	thinkingField2, _ := capturedBodies[1]["thinking"].(map[string]any)
	if thinkingField2["type"] != "disabled" {
		t.Errorf("turn 2 thinking = %#v, want disabled", capturedBodies[1]["thinking"])
	}
	msgs2, _ := capturedBodies[1]["messages"].([]any)
	foundAssistant := false
	for _, rawM := range msgs2 {
		m, _ := rawM.(map[string]any)
		if m["role"] == "assistant" {
			foundAssistant = true
			if m["reasoning_content"] != "Let me check the weather." {
				t.Errorf("replayed reasoning_content = %#v", m["reasoning_content"])
			}
		}
	}
	if !foundAssistant {
		t.Fatal("assistant message missing in turn 2 payload")
	}
}

func TestParseStreamingAndRepairJSON(t *testing.T) {
	partial := ai.ParseStreamingJSON(`{"path": "/tmp/a.txt", "edits": [{"oldText": "foo`)
	if partial["path"] != "/tmp/a.txt" {
		t.Errorf("partial path = %#v", partial["path"])
	}

	// Raw newline inside JSON string repaired automatically
	args, errStr := ai.ParseToolCallArguments("{\"note\": \"line1\nline2\"}")
	if errStr != "" || args["note"] != "line1\nline2" {
		t.Errorf("repaired args = %#v, err = %q", args, errStr)
	}

	// Invalid complete JSON sets argumentsError
	_, errStr2 := ai.ParseToolCallArguments(`{"broken": [1, 2}`)
	if errStr2 == "" {
		t.Error("expected non-empty argumentsError for malformed JSON")
	}
}

func TestModelsJSONAndOverflowDetection(t *testing.T) {
	dir := t.TempDir()
	modelsPath := filepath.Join(dir, "models.json")
	data := `{"providers":{"fake":{"baseUrl":"http://127.0.0.1:9999/v1","api":"openai-completions","apiKey":"none","models":[{"id":"fake-model","contextWindow":32000,"maxTokens":1024}]}}}`
	if err := os.WriteFile(modelsPath, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
	reg := deepseek.NewDefaultRegistry()
	if err := reg.LoadModelsJSON(modelsPath); err != nil {
		t.Fatal(err)
	}
	m, ok := reg.ResolveModel("fake", "fake-model")
	if !ok || m.ContextWindow != 32000 {
		t.Fatalf("loaded model = %+v, ok=%v", m, ok)
	}

	// Overflow check: exact request_too_large matches, plugin_request_too_large does NOT (#12343)
	if !ai.IsContextOverflow(ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopError, ErrorMessage: `{"type":"request_too_large"}`}, 32000) {
		t.Error("expected request_too_large to match overflow")
	}
	if ai.IsContextOverflow(ai.Message{Role: ai.RoleAssistant, StopReason: ai.StopError, ErrorMessage: `{"code":"plugin_request_too_large"}`}, 32000) {
		t.Error("plugin_request_too_large should NOT match context overflow")
	}
}

func TestProviderLevelCompatJSONCAndOffThinkingMapping(t *testing.T) {
	var captured map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&captured)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	dir := t.TempDir()
	modelsPath := filepath.Join(dir, "models.json")
	jsonc := fmt.Sprintf("\uFEFF"+`{
  // Provider-level compat & slash model ID test
  "providers": {
    "dashscope": {
      "baseUrl": %q,
      "api": "openai-completions",
      "apiKey": "sk-dash",
      /* Ensure developer role is disabled at provider level */
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true
      },
      "models": [
        {
          "id": "deepseek/deepseek-flash",
          "reasoning": true,
          "thinkingLevelMap": {
            "off": "none",
            "low": "low",
            "high": "high",
            "xhigh": "xhigh"
          }
        }
      ]
    }
  }
}`, srv.URL)
	if err := os.WriteFile(modelsPath, []byte(jsonc), 0o600); err != nil {
		t.Fatal(err)
	}

	reg := deepseek.NewDefaultRegistry()
	if err := reg.LoadModelsJSON(modelsPath); err != nil {
		t.Fatalf("LoadModelsJSON with JSONC failed: %v", err)
	}
	m, ok := reg.ResolveModel("dashscope", "deepseek/deepseek-flash")
	if !ok {
		t.Fatal("failed to resolve slash model ID")
	}
	if got := ai.ClampThinkingLevel(m, ai.ThinkingXHigh); got != ai.ThinkingXHigh {
		t.Errorf("ClampThinkingLevel(xhigh) = %q, want xhigh", got)
	}

	tx := ai.NormalizeContext("System rule.", nil, []ai.Message{ai.NewUserTextMessage("hi")})
	res := reg.Stream(context.Background(), m, tx, ai.StreamOptions{Reasoning: ai.ThinkingOff}).Result()
	if res.StopReason != ai.StopComplete {
		t.Fatalf("unexpected StopReason %q: %s", res.StopReason, res.ErrorMessage)
	}

	// Verify system role (never "developer") and reasoning_effort: "none" when ThinkingOff!
	msgs, _ := captured["messages"].([]any)
	firstMsg, _ := msgs[0].(map[string]any)
	if firstMsg["role"] != "system" {
		t.Errorf("instruction role = %#v, want \"system\"", firstMsg["role"])
	}
	if captured["reasoning_effort"] != "none" {
		t.Errorf("reasoning_effort on ThinkingOff = %#v, want \"none\"", captured["reasoning_effort"])
	}
}

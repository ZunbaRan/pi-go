package openai_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/oauth"
	"pi-go/pkg/ai/openai"
	"pi-go/pkg/runtime"
)

func makeCodexTestJWT(accountID string) string {
	hdr := base64.RawURLEncoding.EncodeToString([]byte(`{"alg":"RS256","typ":"JWT"}`))
	payloadBytes, _ := json.Marshal(map[string]any{
		oauth.OpenAIJWTAuthClaim: map[string]any{
			"chatgpt_account_id": accountID,
		},
	})
	return hdr + "." + base64.RawURLEncoding.EncodeToString(payloadBytes) + ".sig"
}

func writeSSEEvent(w http.ResponseWriter, payload any) {
	b, _ := json.Marshal(payload)
	_, _ = fmt.Fprintf(w, "data: %s\n\n", string(b))
}

func TestOpenAIResponsesCatalogAndChatGPTSignInFieldOmission(t *testing.T) {
	reg := runtime.DefaultRegistry()
	m, ok := reg.ResolveModel("openai", "gpt-5.4")
	if !ok {
		t.Fatal("expected built-in openai/gpt-5.4 model in DefaultRegistry")
	}
	if m.API != openai.ResponsesDriverName || !m.Reasoning {
		t.Fatalf("unexpected gpt-5.4 metadata: %+v", m)
	}

	var mu sync.Mutex
	var lastReq map[string]any
	var lastHeaders http.Header

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		lastHeaders = r.Header.Clone()
		_ = json.NewDecoder(r.Body).Decode(&lastReq)
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		writeSSEEvent(w, map[string]any{
			"type":     "response.created",
			"response": map[string]any{"id": "resp_1", "model": "gpt-5.4"},
		})
		writeSSEEvent(w, map[string]any{
			"type":         "response.output_item.added",
			"output_index": 0,
			"item":         map[string]any{"id": "msg_1", "type": "message", "phase": "final_answer"},
		})
		writeSSEEvent(w, map[string]any{
			"type":         "response.output_text.delta",
			"output_index": 0,
			"delta":        "Hello from Responses!",
		})
		writeSSEEvent(w, map[string]any{
			"type":         "response.output_item.done",
			"output_index": 0,
			"item": map[string]any{
				"id":    "msg_1",
				"type":  "message",
				"phase": "final_answer",
				"content": []map[string]any{
					{"type": "output_text", "text": "Hello from Responses!"},
				},
			},
		})
		writeSSEEvent(w, map[string]any{
			"type": "response.completed",
			"response": map[string]any{
				"id":     "resp_1",
				"status": "completed",
				"usage": map[string]any{
					"input_tokens":          1000,
					"output_tokens":         50,
					"total_tokens":          1050,
					"input_tokens_details":  map[string]any{"cached_tokens": 800, "cache_write_tokens": 0},
					"output_tokens_details": map[string]any{"reasoning_tokens": 10},
				},
			},
		})
	}))
	defer srv.Close()

	// Point client transport to our test server even when BaseURL is https://api.openai.com/v1
	rewriteClient := &http.Client{
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			cloned := req.Clone(req.Context())
			cloned.URL.Scheme = "http"
			cloned.URL.Host = strings.TrimPrefix(srv.URL, "http://")
			return http.DefaultTransport.RoundTrip(cloned)
		}),
	}

	temp := 0.2
	tx := ai.NormalizeContext("Follow rules.", nil, []ai.Message{ai.NewUserTextMessage("Ping")})

	// Case 1: Sign in with ChatGPT OAuth access token (does NOT start with "sk-")
	// Must omit max_output_tokens, temperature, prompt_cache_retention, and prompt_cache_options!
	res1 := reg.Stream(context.Background(), m, tx, ai.StreamOptions{
		APIKey:         "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.chatgpt_oauth_token",
		MaxTokens:      8,
		Temperature:    &temp,
		CacheRetention: "long",
		SessionID:      "sess_affinity_1",
		Reasoning:      ai.ThinkingHigh,
		HTTPClient:     rewriteClient,
	}).Result()
	if res1.StopReason != ai.StopComplete || res1.TextContent() != "Hello from Responses!" {
		t.Fatalf("Case 1 failed: %+v", res1)
	}
	// Verify cached token subtraction: 1000 - 800 = 200 net input
	if res1.Usage == nil || res1.Usage.Input != 200 || res1.Usage.CacheRead != 800 || res1.Usage.Output != 50 {
		t.Fatalf("unexpected usage accounting: %+v", res1.Usage)
	}

	mu.Lock()
	for _, forbidden := range []string{"max_output_tokens", "temperature", "prompt_cache_retention", "prompt_cache_options"} {
		if _, exists := lastReq[forbidden]; exists {
			t.Errorf("ChatGPT Sign-In request must omit %q, got %#v", forbidden, lastReq[forbidden])
		}
	}
	if lastHeaders.Get("session_id") != "sess_affinity_1" || lastHeaders.Get("x-client-request-id") != "sess_affinity_1" {
		t.Errorf("missing OpenAI session affinity headers: %v", lastHeaders)
	}
	mu.Unlock()

	// Case 2: Standard `sk-` OpenAI API key
	// Must clamp max_output_tokens >= 16 and include temperature & prompt_cache_retention="24h"!
	res2 := reg.Stream(context.Background(), m, tx, ai.StreamOptions{
		APIKey:         "sk-proj-official-key",
		MaxTokens:      8, // clamped to 16
		Temperature:    &temp,
		CacheRetention: "long",
		Reasoning:      ai.ThinkingHigh,
		HTTPClient:     rewriteClient,
	}).Result()
	if res2.StopReason != ai.StopComplete {
		t.Fatalf("Case 2 failed: %+v", res2)
	}
	mu.Lock()
	if lastReq["max_output_tokens"] != float64(16) {
		t.Errorf("max_output_tokens = %#v, want 16", lastReq["max_output_tokens"])
	}
	if lastReq["temperature"] != 0.2 {
		t.Errorf("temperature = %#v, want 0.2", lastReq["temperature"])
	}
	if lastReq["prompt_cache_retention"] != "24h" {
		t.Errorf("prompt_cache_retention = %#v, want 24h", lastReq["prompt_cache_retention"])
	}
	mu.Unlock()
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestOpenAIResponsesStatelessReasoningBackfillToolReplayAndGuards(t *testing.T) {
	var turn int
	var turn2Input []any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		turn++
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "text/event-stream")

		if turn == 1 {
			writeSSEEvent(w, map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_t1"}})
			// Reasoning item WITHOUT encrypted_content in output_item.done (simulating Azure OpenAI #6409),
			// backfilled only in response.completed!
			writeSSEEvent(w, map[string]any{
				"type":         "response.output_item.added",
				"output_index": 0,
				"item":         map[string]any{"id": "rs_123", "type": "reasoning"},
			})
			writeSSEEvent(w, map[string]any{
				"type":         "response.reasoning_summary_text.delta",
				"output_index": 0,
				"delta":        "Checking target file",
			})
			writeSSEEvent(w, map[string]any{
				"type":         "response.output_item.done",
				"output_index": 0,
				"item": map[string]any{
					"id":      "rs_123",
					"type":    "reasoning",
					"summary": []map[string]any{{"type": "summary_text", "text": "Checking target file"}},
				},
			})
			// Commentary text block
			writeSSEEvent(w, map[string]any{
				"type":         "response.output_item.done",
				"output_index": 1,
				"item": map[string]any{
					"id":      "msg_comm_1",
					"type":    "message",
					"phase":   "commentary",
					"content": []map[string]any{{"type": "output_text", "text": "Reading file now."}},
				},
			})
			// Function call
			writeSSEEvent(w, map[string]any{
				"type":         "response.output_item.added",
				"output_index": 2,
				"item": map[string]any{
					"id":      "fc_999",
					"call_id": "call_999",
					"type":    "function_call",
					"name":    "read",
				},
			})
			writeSSEEvent(w, map[string]any{
				"type":         "response.function_call_arguments.delta",
				"output_index": 2,
				"delta":        `{"path":"go.mod"}`,
			})
			writeSSEEvent(w, map[string]any{
				"type":         "response.output_item.done",
				"output_index": 2,
				"item": map[string]any{
					"id":        "fc_999",
					"call_id":   "call_999",
					"type":      "function_call",
					"name":      "read",
					"arguments": `{"path":"go.mod"}`,
				},
			})
			writeSSEEvent(w, map[string]any{
				"type": "response.completed",
				"response": map[string]any{
					"id":     "resp_t1",
					"status": "completed",
					"output": []map[string]any{
						{
							"id":                "rs_123",
							"type":              "reasoning",
							"encrypted_content": "enc_backfilled_blob_xyz",
						},
					},
				},
			})
			return
		}

		if turn == 2 {
			turn2Input, _ = body["input"].([]any)
			writeSSEEvent(w, map[string]any{
				"type":         "response.output_item.done",
				"output_index": 0,
				"item": map[string]any{
					"id":      "msg_final_2",
					"type":    "message",
					"phase":   "final_answer",
					"content": []map[string]any{{"type": "output_text", "text": "Module is pi-go."}},
				},
			})
			writeSSEEvent(w, map[string]any{
				"type":     "response.completed",
				"response": map[string]any{"id": "resp_t2", "status": "completed"},
			})
			return
		}

		// Turn 3: simulate unfinished function_call (response.completed without output_item.done)
		writeSSEEvent(w, map[string]any{
			"type":         "response.output_item.added",
			"output_index": 0,
			"item":         map[string]any{"id": "fc_cut", "call_id": "call_cut", "type": "function_call", "name": "bash"},
		})
		writeSSEEvent(w, map[string]any{
			"type":         "response.function_call_arguments.delta",
			"output_index": 0,
			"delta":        `{"command":"echo hi`,
		})
		writeSSEEvent(w, map[string]any{
			"type":     "response.completed",
			"response": map[string]any{"id": "resp_t3", "status": "completed"},
		})
	}))
	defer srv.Close()

	drv := openai.NewResponses()
	model := ai.Model{
		ID:        "gpt-5.4",
		Name:      "GPT-5.4",
		API:       openai.ResponsesDriverName,
		Provider:  "openai",
		BaseURL:   srv.URL,
		Reasoning: true,
		Input:     []string{"text", "image"},
	}

	tools := []ai.ToolDeclaration{{
		Name:        "read",
		Description: "Read file",
		Parameters:  map[string]any{"type": "object", "properties": map[string]any{"path": map[string]any{"type": "string"}}},
	}}
	tx1 := ai.NormalizeContext("You are Pi.", tools, []ai.Message{ai.NewUserTextMessage("Read go.mod")})
	asst1 := drv.Stream(context.Background(), model, tx1, ai.StreamOptions{
		APIKey:    "sk-test",
		Reasoning: ai.ThinkingHigh,
	}).Result()

	if asst1.StopReason != ai.StopToolUse {
		t.Fatalf("Turn 1 StopReason = %q, want toolUse (err=%s)", asst1.StopReason, asst1.ErrorMessage)
	}
	if len(asst1.Content) != 3 || !strings.Contains(asst1.Content[0].ThinkingSignature, "enc_backfilled_blob_xyz") {
		t.Fatalf("expected backfilled encrypted_content in thinkingSignature, got %+v", asst1.Content)
	}
	if asst1.Content[2].ID != "call_999|fc_999" {
		t.Fatalf("toolCall ID = %q, want call_999|fc_999", asst1.Content[2].ID)
	}

	toolRes := ai.Message{
		Role:            ai.RoleToolResult,
		ToolCallID:      asst1.Content[2].ID,
		ToolName:        "read",
		Content:         []ai.ContentBlock{ai.TextBlock("module pi-go")},
		ContentIsBlocks: true,
	}
	tx2 := ai.NormalizeContext("You are Pi.", tools, []ai.Message{
		ai.NewUserTextMessage("Read go.mod"),
		asst1,
		toolRes,
	})
	asst2 := drv.Stream(context.Background(), model, tx2, ai.StreamOptions{
		APIKey:    "sk-test",
		Reasoning: ai.ThinkingHigh,
	}).Result()
	if asst2.StopReason != ai.StopComplete || asst2.TextContent() != "Module is pi-go." {
		t.Fatalf("Turn 2 failed: %+v", asst2)
	}

	// Verify Turn 2 replayed developer role, reasoning item with encrypted_content, commentary message phase, function_call fc_999, and function_call_output!
	rawReplay, _ := json.Marshal(turn2Input)
	replayStr := string(rawReplay)
	for _, needle := range []string{
		`"role":"developer"`,
		`"encrypted_content":"enc_backfilled_blob_xyz"`,
		`"phase":"commentary"`,
		`"type":"function_call"`,
		`"id":"fc_999"`,
		`"call_id":"call_999"`,
		`"type":"function_call_output"`,
		`"output":"module pi-go"`,
	} {
		if !strings.Contains(replayStr, needle) {
			t.Errorf("Turn 2 wire input missing %s in %s", needle, replayStr)
		}
	}

	// Turn 3: verify unfinished tool call is strictly rejected
	asst3 := drv.Stream(context.Background(), model, tx1, ai.StreamOptions{APIKey: "sk-test"}).Result()
	if asst3.StopReason != ai.StopError || !strings.Contains(asst3.ErrorMessage, "unfinished tool call") {
		t.Fatalf("expected unfinished tool call error, got %+v", asst3)
	}
}

func TestOpenAICodexResponsesDriverAndCustomModelsJSONEndToEnd(t *testing.T) {
	// 1. Verify CodexResponsesDriver wire contract
	var codexPath, codexAccountHeader, codexBetaHeader string
	var codexBody map[string]any
	codexSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		codexPath = r.URL.Path
		codexAccountHeader = r.Header.Get("chatgpt-account-id")
		codexBetaHeader = r.Header.Get("OpenAI-Beta")
		_ = json.NewDecoder(r.Body).Decode(&codexBody)
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSEEvent(w, map[string]any{
			"type":         "response.output_item.done",
			"output_index": 0,
			"item": map[string]any{
				"id":      "msg_cx1",
				"type":    "message",
				"content": []map[string]any{{"type": "output_text", "text": "Codex ready."}},
			},
		})
		writeSSEEvent(w, map[string]any{
			"type":     "response.completed",
			"response": map[string]any{"id": "resp_cx1", "status": "completed"},
		})
	}))
	defer codexSrv.Close()

	reg := runtime.DefaultRegistry()
	codexModel, ok := reg.ResolveModel("openai-codex", "gpt-5.3-codex")
	if !ok {
		t.Fatal("missing openai-codex/gpt-5.3-codex")
	}
	codexModel.BaseURL = codexSrv.URL + "/backend-api"
	jwt := makeCodexTestJWT("acct_codex_live_55")
	cxRes := reg.Stream(context.Background(), codexModel, ai.NormalizeContext("Codex instructions.", nil, []ai.Message{
		ai.NewUserTextMessage("Status?"),
	}), ai.StreamOptions{
		APIKey:    jwt,
		SessionID: "cx_sess_1",
		Reasoning: ai.ThinkingMedium,
	}).Result()
	if cxRes.StopReason != ai.StopComplete || cxRes.TextContent() != "Codex ready." {
		t.Fatalf("Codex stream failed: %+v", cxRes)
	}
	if codexPath != "/backend-api/codex/responses" || codexAccountHeader != "acct_codex_live_55" || codexBetaHeader != "responses=experimental" {
		t.Fatalf("unexpected Codex request: path=%q acct=%q beta=%q", codexPath, codexAccountHeader, codexBetaHeader)
	}
	if codexBody["instructions"] != "Codex instructions." || codexBody["store"] != false {
		t.Fatalf("unexpected Codex body: %+v", codexBody)
	}

	// 2. End-to-End SessionRuntime with Custom API (`openai-responses` + `authHeader: false` + `reasoningEfforts` + safe CustomCompatDefaults)
	workDir := t.TempDir()
	agentDir := t.TempDir()
	secretFile := filepath.Join(workDir, "target.txt")
	if err := os.WriteFile(secretFile, []byte("CUSTOM_RESPONSES_E2E_OK"), 0o600); err != nil {
		t.Fatal(err)
	}

	var gwTurn int
	var gwSawAuthHeader string
	var gwFirstRole string
	gwSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gwTurn++
		gwSawAuthHeader = r.Header.Get("Authorization")
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if inArr, ok := body["input"].([]any); ok && len(inArr) > 0 {
			if first, okM := inArr[0].(map[string]any); okM {
				if role, okR := first["role"].(string); okR {
					gwFirstRole = role
				}
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if gwTurn == 1 {
			writeSSEEvent(w, map[string]any{
				"type":         "response.output_item.added",
				"output_index": 0,
				"item":         map[string]any{"id": "fc_gw1", "call_id": "call_gw1", "type": "function_call", "name": "read"},
			})
			writeSSEEvent(w, map[string]any{
				"type":         "response.output_item.done",
				"output_index": 0,
				"item": map[string]any{
					"id":        "fc_gw1",
					"call_id":   "call_gw1",
					"type":      "function_call",
					"name":      "read",
					"arguments": `{"path":"target.txt"}`,
				},
			})
			writeSSEEvent(w, map[string]any{"type": "response.completed", "response": map[string]any{"id": "r1", "status": "completed"}})
			return
		}
		rawIn, _ := json.Marshal(body["input"])
		ans := "missing"
		if strings.Contains(string(rawIn), "CUSTOM_RESPONSES_E2E_OK") {
			ans = "Verified: CUSTOM_RESPONSES_E2E_OK"
		}
		writeSSEEvent(w, map[string]any{
			"type":         "response.output_item.done",
			"output_index": 0,
			"item": map[string]any{
				"id":      "msg_gw2",
				"type":    "message",
				"content": []map[string]any{{"type": "output_text", "text": ans}},
			},
		})
		writeSSEEvent(w, map[string]any{"type": "response.completed", "response": map[string]any{"id": "r2", "status": "completed"}})
	}))
	defer gwSrv.Close()

	modelsJSON := fmt.Sprintf(`{
  "providers": {
    "local-responses-gw": {
      "baseUrl": %q,
      "api": "openai-responses",
      "authHeader": false,
      "models": [
        {
          "id": "custom-r1",
          "reasoningEfforts": ["low", "high"],
          "contextWindow": 64000,
          "maxTokens": 8192
        }
      ]
    }
  }
}`, gwSrv.URL+"/v1")
	if err := os.WriteFile(filepath.Join(agentDir, "models.json"), []byte(modelsJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	rt, err := runtime.New(context.Background(), runtime.Options{
		Cwd:           workDir,
		AgentDir:      agentDir,
		NoSession:     true,
		NoExtensions:  true,
		NoContextFiles: true,
		Provider:      "local-responses-gw",
		Model:         "custom-r1:medium", // clamps to "low" from reasoningEfforts: ["low", "high"]
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	if _, err := rt.Prompt(context.Background(), "Read target.txt", runtime.PromptOptions{}); err != nil {
		t.Fatalf("rt.Prompt failed: %v", err)
	}

	if gwSawAuthHeader != "" {
		t.Errorf("expected empty Authorization header when authHeader:false, got %q", gwSawAuthHeader)
	}
	// CustomCompatDefaults ensures non-OpenAI third-party gateways default to "system" role instead of "developer"!
	if gwFirstRole != "system" {
		t.Errorf("expected custom gateway instruction role 'system', got %q", gwFirstRole)
	}
	msgs := rt.Agent().Messages()
	last := msgs[len(msgs)-1]
	if last.TextContent() != "Verified: CUSTOM_RESPONSES_E2E_OK" {
		t.Fatalf("unexpected final assistant message: %+v", last)
	}
}

func TestMissingAPIKeyErrorsIncludeRecoveryGuidance(t *testing.T) {
	tx := ai.NormalizeContext("", nil, []ai.Message{ai.NewUserTextMessage("hello")})
	cases := []struct {
		name      string
		driver    ai.APIDriver
		model     ai.Model
		wantParts []string
	}{
		{
			name:   "deepseek completions",
			driver: openai.New(),
			model: ai.Model{
				ID:       "deepseek-flash",
				API:      openai.DriverName,
				Provider: "deepseek",
				BaseURL:  "https://api.deepseek.com",
			},
			wantParts: []string{"No API key for provider: deepseek", "DEEPSEEK_API_KEY", "--login", "--provider", "--auth-status"},
		},
		{
			name:   "openai responses",
			driver: openai.NewResponses(),
			model: ai.Model{
				ID:       "gpt-5.4",
				API:      openai.ResponsesDriverName,
				Provider: openai.OpenAIProviderID,
				BaseURL:  openai.OpenAIDefaultBaseURL,
			},
			wantParts: []string{"No API key for provider: openai", "OPENAI_API_KEY", "--login openai", "--provider", "--auth-status"},
		},
		{
			name:   "openai-codex responses",
			driver: openai.NewCodexResponses(),
			model: ai.Model{
				ID:       "gpt-5.4",
				API:      openai.CodexResponsesDriverName,
				Provider: openai.OpenAICodexProviderID,
				BaseURL:  openai.OpenAICodexDefaultBaseURL,
			},
			wantParts: []string{"No API key for provider: openai-codex", "--login openai-codex", "--provider", "--auth-status"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := tc.driver.Stream(context.Background(), tc.model, tx, ai.StreamOptions{}).Result()
			if res.StopReason != ai.StopError {
				t.Fatalf("expected StopError, got %q (err=%q)", res.StopReason, res.ErrorMessage)
			}
			for _, part := range tc.wantParts {
				if !strings.Contains(res.ErrorMessage, part) {
					t.Errorf("expected error message to contain %q, got: %q", part, res.ErrorMessage)
				}
			}
		})
	}
}

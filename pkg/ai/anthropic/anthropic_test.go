package anthropic

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"pi-go/pkg/ai"
)

// sse renders events, taking each event's name from its type.
func sse(events ...string) string {
	return "data: " + strings.Join(events, "\n\ndata: ") + "\n\n"
}

type capture struct {
	path   string
	header http.Header
	body   map[string]any
}

// serve answers requests with the replies in turn. A reply starting with "4" is an HTTP 400.
func serve(t *testing.T, replies ...string) (*httptest.Server, *[]capture) {
	t.Helper()
	var got []capture
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c := capture{path: r.URL.Path, header: r.Header}
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &c.body); err != nil {
			t.Errorf("request body: %v", err)
		}
		got = append(got, c)
		reply := replies[min(len(got), len(replies))-1]
		if rest, bad := strings.CutPrefix(reply, "4"); bad {
			w.WriteHeader(400)
			io.WriteString(w, rest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, reply)
	}))
	t.Cleanup(srv.Close)
	return srv, &got
}

func testModel(id, base string) ai.Model {
	m := ai.DescribeModel(id, "")
	m.Provider, m.API, m.BaseURL = "anthropic", DriverName, base
	return m
}

const done = `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}`

func user(text string) ai.TranscriptContext {
	return ai.TranscriptContext{Messages: []ai.Message{ai.NewUserTextMessage(text)}}
}

func TestStreamDecodesAllBlocks(t *testing.T) {
	srv, got := serve(t, sse(
		`{"type":"message_start","message":{"id":"msg_1","model":"claude-opus-5-6","usage":{"input_tokens":100,"output_tokens":1,"cache_read_input_tokens":50,"cache_creation_input_tokens":20}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"blob"}}`,
		`{"type":"content_block_stop","index":1}`,
		`{"type":"ping"}`,
		`{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Hi"}}`,
		`{"type":"content_block_stop","index":2}`,
		`{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}}`,
		`{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}`,
		`{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"\"a\"}"}}`,
		`{"type":"content_block_stop","index":3}`,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":30}}`,
		`{"type":"message_stop"}`))
	s := New().Stream(context.Background(), testModel("claude-opus-5-6", srv.URL), user("hello"), ai.StreamOptions{APIKey: "key"})
	var types []string
	for ev := range s.Events() {
		types = append(types, string(ev.Type))
	}
	msg := s.Result()
	if msg.StopReason != ai.StopToolUse || len(msg.Content) != 4 {
		t.Fatalf("message = %+v", msg)
	}
	c := msg.Content
	if c[0].Thinking != "hmm" || c[0].ThinkingSignature != "sig" || !c[1].Redacted || c[1].ThinkingSignature != "blob" || c[2].Text != "Hi" || c[3].Arguments["path"] != "a" {
		t.Errorf("content = %+v", c)
	}
	u := msg.Usage
	if u.Input != 100 || u.Output != 30 || u.CacheRead != 50 || u.CacheWrite != 20 || u.TotalTokens != 200 || u.Cost.Total <= 0 {
		t.Errorf("usage = %+v", u)
	}
	if types[0] != "start" || types[len(types)-1] != "done" {
		t.Errorf("events = %v", types)
	}
	r := (*got)[0]
	if r.path != "/v1/messages" || r.header.Get("X-Api-Key") != "key" || r.header.Get("Anthropic-Version") != "2023-06-01" || r.header.Get("Authorization") != "" {
		t.Errorf("request = %s %v", r.path, r.header)
	}
	if b := r.header.Get("Anthropic-Beta"); !strings.Contains(b, "interleaved-thinking-2025-05-14") || !strings.Contains(b, "fine-grained-tool-streaming-2025-05-14") {
		t.Errorf("betas = %q", b)
	}
}

func TestReplayAndCaching(t *testing.T) {
	srv, got := serve(t, sse(done, `{"type":"message_stop"}`))
	model := testModel("claude-opus-5-6", srv.URL)
	assistant := ai.Message{Role: ai.RoleAssistant, ContentIsBlocks: true, Provider: model.Provider, API: model.API, Model: model.ID, StopReason: ai.StopToolUse,
		Content: []ai.ContentBlock{
			{Type: ai.ContentThinking, ThinkingSignature: "sig"},
			{Type: ai.ContentThinking, Redacted: true, ThinkingSignature: "blob", Thinking: redactedPlaceholder},
			ai.ToolCallBlock("t1", "read", nil), ai.ToolCallBlock("t2", "read", nil),
		}}
	result := func(id string, isErr bool) ai.Message {
		return ai.Message{Role: ai.RoleToolResult, ToolCallID: id, ContentIsBlocks: true, IsError: isErr,
			Content: []ai.ContentBlock{ai.TextBlock("out"), ai.ImageBlock("QUJD", "image/png")}}
	}
	tc := ai.NormalizeContext("be nice", []ai.ToolDeclaration{{Name: "a"}, {Name: "read", Parameters: map[string]any{"type": "object"}}},
		[]ai.Message{ai.NewUserTextMessage("go"), assistant, result("t1", false), result("t2", true)})
	res := New().Stream(context.Background(), model, tc, ai.StreamOptions{APIKey: "k"}).Result()
	if res.StopReason != ai.StopComplete {
		t.Fatal(res.ErrorMessage)
	}
	b, _ := json.Marshal((*got)[0].body)
	var p struct {
		System   []map[string]any `json:"system"`
		Tools    []map[string]any `json:"tools"`
		Messages []struct {
			Role    string           `json:"role"`
			Content []map[string]any `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(b, &p); err != nil {
		t.Fatal(err)
	}
	if len(p.Messages) != 3 {
		t.Fatalf("tool results must share one user message: %s", b)
	}
	replay := p.Messages[1].Content
	if replay[0]["type"] != "thinking" || replay[0]["signature"] != "sig" || replay[0]["thinking"] != "" ||
		replay[1]["type"] != "redacted_thinking" || replay[1]["data"] != "blob" || replay[2]["input"] == nil {
		t.Errorf("assistant replay = %v", replay)
	}
	results := p.Messages[2].Content
	if len(results) != 2 || len(results[0]["content"].([]any)) != 2 || len(results[1]["content"].([]any)) != 1 || results[1]["is_error"] != true {
		t.Errorf("tool results = %v", results)
	}
	if p.System[0]["cache_control"] == nil || p.Tools[0]["cache_control"] != nil || p.Tools[1]["cache_control"] == nil || results[1]["cache_control"] == nil {
		t.Errorf("cache breakpoints are misplaced: %s", b)
	}
	if n := strings.Count(string(b), "cache_control"); n != 3 {
		t.Errorf("%d cache breakpoints, want 3", n)
	}
}

func TestThinkingPerModel(t *testing.T) {
	temp := 0.5
	for _, c := range []struct {
		model, choice string
		level         ai.ThinkingLevel
		thinking      string
		effort        any
		temperature   bool
		toolChoice    string
	}{
		{"claude-opus-5-6", "any", ai.ThinkingHigh, "adaptive", "high", false, "auto"},
		{"claude-opus-5-6", "", ai.ThinkingOff, "adaptive", "low", false, ""},
		{"claude-fable-5-2", "", ai.ThinkingXHigh, "adaptive", "xhigh", false, ""},
		{"claude-sonnet-5-5", "", ai.ThinkingOff, "between_tools", nil, false, ""},
		{"claude-opus-4-8", "any", ai.ThinkingHigh, "disabled", nil, false, "any"},
		{"claude-opus-4-8", "", ai.ThinkingMinimal, "adaptive", "low", false, ""},
		{"claude-sonnet-4-6", "", ai.ThinkingXHigh, "adaptive", "high", false, ""},
		{"claude-haiku-5-5", "", ai.ThinkingOff, "disabled", nil, false, ""},
		{"claude-haiku-4-5", "", ai.ThinkingLow, "enabled", nil, false, ""},
		{"claude-haiku-4-5", "", ai.ThinkingOff, "", nil, true, ""},
		{"claude-sonnet-4-20250514", "read", ai.ThinkingHigh, "", nil, true, "tool"},
		{"kimi-for-coding", "", ai.ThinkingMedium, "enabled", nil, false, ""},
	} {
		m := testModel(c.model, "https://api.anthropic.com")
		m.Reasoning = true
		msgs := ai.NormalizeContext("", []ai.ToolDeclaration{{Name: "read"}}, []ai.Message{ai.NewUserTextMessage("x")}).Messages
		p, betas := buildPayload(m, msgs, ai.StreamOptions{Reasoning: c.level, Temperature: &temp, ToolChoice: c.choice})
		thinking, _ := p["thinking"].(map[string]any)
		typ, _ := thinking["type"].(string)
		var effort any
		if o, ok := p["output_config"].(map[string]any); ok {
			effort = o["effort"]
		}
		choice := ""
		if tc, ok := p["tool_choice"].(map[string]any); ok {
			choice = tc["type"].(string)
		}
		_, hasTemp := p["temperature"]
		if typ != c.thinking || effort != c.effort || hasTemp != c.temperature || choice != c.toolChoice {
			t.Errorf("%s at %q: thinking=%q effort=%v temperature=%v tool_choice=%q", c.model, c.level, typ, effort, hasTemp, choice)
		}
		if budget, ok := thinking["budget_tokens"].(int); ok && (budget < 1024 || budget >= p["max_tokens"].(int)) {
			t.Errorf("%s: budget %d does not fit max_tokens %v", c.model, budget, p["max_tokens"])
		}
		if (thinking["block_binding"] != nil) != strings.Contains(betas, bindingControlsBeta) {
			t.Errorf("%s: block_binding needs its beta header", c.model)
		}
	}
}

func TestErrors(t *testing.T) {
	for name, c := range map[string]struct{ reply, want string }{
		"inline error": {sse(`{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`), "[overloaded_error]: Overloaded"},
		"refusal":      {sse(`{"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"category":"cyber"}}}`), "cyber"},
		"cut short":    {sse(`{"type":"message_start","message":{"id":"m"}}`), "ended before message_stop"},
		"http":         {`4{"type":"error","error":{"type":"invalid_request_error","message":"nope"}}`, "(400) [invalid_request_error]: nope"},
	} {
		srv, _ := serve(t, c.reply)
		res := New().Stream(context.Background(), testModel("claude-opus-5-6", srv.URL), user("x"), ai.StreamOptions{APIKey: "k"}).Result()
		if res.StopReason != ai.StopError || !strings.Contains(res.ErrorMessage, c.want) {
			t.Errorf("%s: %v %q", name, res.StopReason, res.ErrorMessage)
		}
	}
	for _, key := range []string{"", "sk-ant-oat01-x"} {
		srv, got := serve(t, "")
		res := New().Stream(context.Background(), testModel("claude-opus-5-6", srv.URL), user("x"), ai.StreamOptions{APIKey: key}).Result()
		if res.StopReason != ai.StopError || len(*got) != 0 {
			t.Errorf("key %q was sent", key)
		}
	}
}

func TestTruncatedToolInputIsReported(t *testing.T) {
	srv, _ := serve(t, sse(
		`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"write","input":{}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"a"}}`,
		`{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}`, `{"type":"message_stop"}`))
	res := New().Stream(context.Background(), testModel("claude-opus-5-6", srv.URL), user("x"), ai.StreamOptions{APIKey: "k"}).Result()
	if res.StopReason != ai.StopLength || res.Content[0].ArgumentsError == "" {
		t.Errorf("result = %+v", res)
	}
}

func TestInvalidSignatureRetriesWithoutThinking(t *testing.T) {
	srv, got := serve(t,
		"4{\"error\":{\"message\":\"messages.1.content.0: Invalid `signature` in `thinking` block.\"}}",
		sse(done, `{"type":"message_stop"}`))
	m := testModel("claude-opus-5-6", srv.URL)
	tc := user("x")
	tc.Messages = append(tc.Messages, ai.Message{Role: ai.RoleAssistant, ContentIsBlocks: true, Provider: m.Provider, API: m.API, Model: m.ID,
		Content: []ai.ContentBlock{ai.ThinkingBlock("t", "sig"), ai.TextBlock("a")}}, ai.NewUserTextMessage("y"))
	res := New().Stream(context.Background(), m, tc, ai.StreamOptions{APIKey: "k"}).Result()
	if res.StopReason != ai.StopComplete || len(*got) != 2 {
		t.Fatalf("%d requests: %q", len(*got), res.ErrorMessage)
	}
	if b, _ := json.Marshal((*got)[1].body["messages"]); strings.Contains(string(b), "thinking") {
		t.Errorf("retry still has thinking: %s", b)
	}
}

func TestKimiCodingPlan(t *testing.T) {
	srv, got := serve(t, sse(done, `{"type":"message_stop"}`))
	p := KimiCodingProvider()
	if messagesURL(p.BaseURL) != "https://api.kimi.com/coding/v1/messages" {
		t.Errorf("url = %s", messagesURL(p.BaseURL))
	}
	r := ai.NewRegistry()
	r.RegisterAPIDriver(New())
	p.BaseURL = srv.URL + "/coding/v1"
	r.RegisterProvider(p)
	m, _ := r.ResolveModel(KimiCodingProviderID, "")
	res := r.Stream(context.Background(), m, user("x"), ai.StreamOptions{Env: map[string]string{"KIMI_API_KEY": "k"}}).Result()
	if res.StopReason != ai.StopComplete || (*got)[0].path != "/coding/v1/messages" || (*got)[0].header.Get("X-Api-Key") != "k" {
		t.Errorf("result %q, request %+v", res.ErrorMessage, *got)
	}
}

func TestNormalizeToolID(t *testing.T) {
	long := "call_abc|" + strings.Repeat("x", 100)
	a, b := normalizeToolID(long), normalizeToolID(long+"y")
	if len(a) > 64 || a == b || strings.ContainsAny(a, "|") {
		t.Errorf("%q, %q", a, b)
	}
}

func TestClaudeSubscriptionCloaking(t *testing.T) {
	srv, got := serve(t, sse(done, `{"type":"message_stop"}`))
	m := testModel("claude-opus-5-6", srv.URL)
	m.Provider = ai.ProviderClaudeSubscription
	res := New().Stream(context.Background(), m, user("hello claude sub"), ai.StreamOptions{
		APIKey:    "sk-ant-oat01-testtoken",
		SessionID: "sess-1",
		Env:       map[string]string{"PI_CODING_AGENT_DIR": t.TempDir(), "CLAUDE_SUBSCRIPTION_ACCOUNT_UUID": "acc-123"},
	}).Result()
	if res.StopReason != ai.StopComplete || len(*got) != 1 {
		t.Fatalf("stop=%s err=%q", res.StopReason, res.ErrorMessage)
	}
	req := (*got)[0]
	if req.header.Get("Authorization") != "Bearer sk-ant-oat01-testtoken" {
		t.Errorf("Authorization = %q", req.header.Get("Authorization"))
	}
	if !strings.HasPrefix(req.header.Get("User-Agent"), "claude-cli/") {
		t.Errorf("User-Agent = %q", req.header.Get("User-Agent"))
	}
	sysRaw, _ := json.Marshal(req.body["system"])
	if !strings.Contains(string(sysRaw), "x-anthropic-billing-header:") || strings.Contains(string(sysRaw), "cch=00000;") {
		t.Errorf("expected signed cch billing header in system, got %s", sysRaw)
	}
}

package google

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"pi-go/pkg/ai"
)

func testModel(id, base string) ai.Model {
	m := ai.DescribeModel(id, "")
	m.Provider, m.API, m.BaseURL = "google", DriverName, base
	return m
}

func run(t *testing.T, id, reply string, tc ai.TranscriptContext) (ai.Message, *http.Request, map[string]any) {
	t.Helper()
	var req *http.Request
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		req = r
		json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, reply)
	}))
	defer srv.Close()
	res := New().Stream(context.Background(), testModel(id, srv.URL+"/v1beta"), tc, ai.StreamOptions{APIKey: "k", Reasoning: ai.ThinkingHigh}).Result()
	return res, req, body
}

func TestStream(t *testing.T) {
	reply := `data: {"responseId":"r1","candidates":[{"content":{"parts":[{"text":"plan","thought":true}]}}]}

data: {"candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}

data: {"candidates":[{"content":{"parts":[{"text":"lo","thoughtSignature":"ts"},{"functionCall":{"name":"read","args":{"p":1}},"thoughtSignature":"fs"},{"functionCall":{"id":"x2","name":"now"}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"cachedContentTokenCount":40,"candidatesTokenCount":10,"thoughtsTokenCount":5}}

`
	tc := ai.NormalizeContext("sys", []ai.ToolDeclaration{{Name: "read", Parameters: map[string]any{"type": "object", "additionalProperties": false,
		"properties": map[string]any{"p": map[string]any{"type": "integer"}}}}, {Name: "now"}}, []ai.Message{ai.NewUserBlocksMessage([]ai.ContentBlock{ai.TextBlock("hi"), ai.ImageBlock("QUJD", "image/png")})})
	res, req, body := run(t, "gemini-3.1-pro-preview", reply, tc)
	if res.StopReason != ai.StopToolUse || len(res.Content) != 4 {
		t.Fatalf("result = %+v", res)
	}
	c := res.Content
	if c[0].Thinking != "plan" || c[1].Text != "Hello" || c[1].TextSignature != "ts" || c[2].ThoughtSignature != "fs" || c[2].Arguments["p"] != 1.0 || c[2].ID == "" || c[3].ID != "x2" {
		t.Errorf("content = %+v", c)
	}
	if u := res.Usage; u.Input != 60 || u.CacheRead != 40 || u.Output != 15 || u.Reasoning != 5 || u.TotalTokens != 115 {
		t.Errorf("usage = %+v", u)
	}
	if req.URL.String() != "/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent?alt=sse" || req.Header.Get("X-Goog-Api-Key") != "k" || req.Header.Get("Authorization") != "" {
		t.Errorf("request = %s %v", req.URL, req.Header)
	}
	b, _ := json.Marshal(body)
	for _, want := range []string{`"systemInstruction":{"parts":[{"text":"sys"}]}`, `"inlineData":{"data":"QUJD","mimeType":"image/png"}`, `"thinkingConfig":{"includeThoughts":true,"thinkingLevel":"high"}`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("request lacks %s\n%s", want, b)
		}
	}
	if strings.Contains(string(b), "additionalProperties") || strings.Contains(string(b), `"name":"now","parameters"`) {
		t.Errorf("schema was not sanitized: %s", b)
	}
}

func TestErrors(t *testing.T) {
	for reply, want := range map[string]string{
		`data: {"promptFeedback":{"blockReason":"SAFETY"}}` + "\n\n":                                       "blocked the prompt (SAFETY)",
		`data: {"candidates":[{"finishReason":"MALFORMED_FUNCTION_CALL","finishMessage":"bad"}]}` + "\n\n": "(MALFORMED_FUNCTION_CALL): bad",
		`data: {"candidates":[{"content":{"parts":[{"text":"a"}]}}]}` + "\n\n":                             "without a finish reason",
		`data: {"error":{"code":503,"message":"overloaded","status":"UNAVAILABLE"}}` + "\n\n":              "API error (503): overloaded",
	} {
		res, _, _ := run(t, "gemini-3.8-flash", reply, ai.TranscriptContext{Messages: []ai.Message{ai.NewUserTextMessage("x")}})
		if res.StopReason != ai.StopError || !strings.Contains(res.ErrorMessage, want) {
			t.Errorf("%s: %q", reply, res.ErrorMessage)
		}
	}
}

func replay(id string, sig string) []map[string]any {
	m := testModel(id, "")
	a := ai.Message{Role: ai.RoleAssistant, ContentIsBlocks: true, Provider: m.Provider, API: m.API, Model: m.ID,
		Content: []ai.ContentBlock{ai.ToolCallBlock("c1", "shot", nil), ai.ToolCallBlock("c2", "shot", nil)}}
	a.Content[0].ThoughtSignature = sig
	msgs := []ai.Message{ai.NewUserTextMessage("x"), a}
	for _, id := range []string{"c1", "c2"} {
		msgs = append(msgs, ai.Message{Role: ai.RoleToolResult, ToolCallID: id, ToolName: "shot", ContentIsBlocks: true,
			Content: []ai.ContentBlock{ai.TextBlock("ok"), ai.ImageBlock("QUJD", "image/png")}})
	}
	return convertMessages(m, msgs)
}

func TestThoughtSignatureRoundTrip(t *testing.T) {
	sigs := func(c []map[string]any) (out []any) {
		for _, p := range c[1]["parts"].([]any) {
			out = append(out, p.(map[string]any)["thoughtSignature"])
		}
		return out
	}
	if got := sigs(replay("gemini-3.8-flash", "real")); !reflect.DeepEqual(got, []any{"real", nil}) {
		t.Errorf("signed: %v", got)
	}
	if got := sigs(replay("gemini-3.8-flash", "")); !reflect.DeepEqual(got, []any{skipThoughtSignature, nil}) {
		t.Errorf("unsigned: %v", got)
	}
	if got := sigs(replay("gemini-2.5-pro", "")); !reflect.DeepEqual(got, []any{nil, nil}) {
		t.Errorf("Gemini 2.5: %v", got)
	}
}

func TestToolResultImages(t *testing.T) {
	three := replay("gemini-3.8-flash", "")
	if len(three) != 3 || len(three[2]["parts"].([]any)) != 2 {
		t.Fatalf("both responses belong in one content: %v", three)
	}
	fr := three[2]["parts"].([]any)[0].(map[string]any)["functionResponse"].(map[string]any)
	if fr["id"] != "c1" || fr["name"] != "shot" || len(fr["parts"].([]any)) != 1 {
		t.Errorf("function response = %v", fr)
	}
	if two := replay("gemini-2.5-pro", ""); len(two) != 4 {
		t.Errorf("Gemini 2.5 takes images in a separate content: %v", two)
	}
}

func TestThinkingConfig(t *testing.T) {
	for _, c := range []struct {
		id    string
		level ai.ThinkingLevel
		want  map[string]any
	}{
		{"gemini-3.5-flash-lite", ai.ThinkingOff, map[string]any{"thinkingLevel": "minimal"}},
		{"gemini-3.8-flash", ai.ThinkingOff, map[string]any{"thinkingLevel": "low"}},
		{"gemini-4-neon", ai.ThinkingXHigh, map[string]any{"thinkingLevel": "xhigh", "includeThoughts": true}},
		{"gemini-3.8-flash", ai.ThinkingMax, map[string]any{"thinkingLevel": "high", "includeThoughts": true}},
		{"gemini-2.5-flash", ai.ThinkingOff, map[string]any{"thinkingBudget": 0}},
		{"gemini-2.5-pro", ai.ThinkingOff, map[string]any{"thinkingBudget": 128}},
		{"gemini-2.5-pro", ai.ThinkingHigh, map[string]any{"thinkingBudget": 32768, "includeThoughts": true}},
		{"gemini-2.5-flash", ai.ThinkingHigh, map[string]any{"thinkingBudget": 24576, "includeThoughts": true}},
	} {
		if got := thinkingConfig(testModel(c.id, ""), c.level); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s at %s = %v, want %v", c.id, c.level, got, c.want)
		}
	}
}

func TestSanitizeSchema(t *testing.T) {
	var in map[string]any
	json.Unmarshal([]byte(`{"$schema":"x","type":"object","additionalProperties":false,"required":["a","ghost"],
		"$defs":{"P":{"type":"object","properties":{"x":{"type":"number","exclusiveMinimum":0}}},"R":{"type":"object","properties":{"next":{"$ref":"#/$defs/R"}}}},
		"properties":{
			"a":{"type":["string","null"],"format":"uri","pattern":"^x","default":"q"},
			"b":{"const":"only"},
			"c":{"type":"integer","enum":[1,2]},
			"d":{"anyOf":[{"$ref":"#/$defs/P"},{"type":"null"}],"description":"pt"},
			"e":{"type":"array"},
			"f":{"oneOf":[{"type":"string"},{"type":"number"}]},
			"g":{"allOf":[{"type":"object","properties":{"m":{"type":"string"}},"required":["m"]},{"properties":{"n":{"type":"string"}}}]},
			"h":{"$ref":"#/$defs/R"}}}`), &in)
	out := sanitizeSchema(in)
	delete(out["properties"].(map[string]any), "h") // recursion only has to end
	got, _ := json.Marshal(out)
	want := `{"properties":{` +
		`"a":{"nullable":true,"type":"string"},` +
		`"b":{"enum":["only"],"type":"string"},` +
		`"c":{"description":"Allowed values: [1,2]","type":"integer"},` +
		`"d":{"description":"pt","nullable":true,"properties":{"x":{"type":"number"}},"type":"object"},` +
		`"e":{"items":{"type":"string"},"type":"array"},` +
		`"f":{"anyOf":[{"type":"string"},{"type":"number"}]},` +
		`"g":{"properties":{"m":{"type":"string"},"n":{"type":"string"}},"required":["m"],"type":"object"}` +
		`},"required":["a"],"type":"object"}`
	if string(got) != want {
		t.Errorf("got  %s\nwant %s", got, want)
	}
	if sanitizeSchema(map[string]any{"type": "object"}) != nil {
		t.Error("a tool without parameters must omit its schema")
	}
}

func TestGemmaAndAlias(t *testing.T) {
	m := testModel("gemma-4-31b-it", "")
	p := buildPayload(m, ai.NormalizeContext("sys", nil, []ai.Message{ai.NewUserTextMessage("x")}), ai.StreamOptions{Reasoning: ai.ThinkingHigh})
	b, _ := json.Marshal(p)
	if strings.Contains(string(b), "systemInstruction") || strings.Contains(string(b), "thinkingConfig") || !strings.Contains(string(b), `[{"text":"sys"},{"text":"x"}]`) {
		t.Errorf("payload = %s", b)
	}
	r := ai.NewRegistry()
	Register(r)
	m.API, m.Provider, m.BaseURL = DriverAlias, "custom", "http://127.0.0.1:1"
	res := r.Stream(context.Background(), m, ai.TranscriptContext{}, ai.StreamOptions{}).Result()
	if !strings.Contains(res.ErrorMessage, "No API key") {
		t.Errorf("alias is not registered: %q", res.ErrorMessage)
	}
}

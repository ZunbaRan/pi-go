package openai

import (
	"context"
	"encoding/base64"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"pi-go/pkg/ai"
)

// codexToken is a JWT carrying only the account ID the Codex driver needs.
var codexToken = "e30." + base64.RawURLEncoding.EncodeToString([]byte(`{"https://api.openai.com/auth":{"chatgpt_account_id":"a"}}`)) + ".s"

func reply(t *testing.T, driver ai.APIDriver, body string) ai.Message {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, body)
	}))
	defer srv.Close()
	m := ai.Model{ID: "m", Provider: "gw", API: driver.API(), BaseURL: srv.URL, Input: []string{"text"}}
	return driver.Stream(context.Background(), m, ai.TranscriptContext{Messages: []ai.Message{ai.NewUserTextMessage("x")}}, ai.StreamOptions{APIKey: codexToken, MaxRetries: -1}).Result()
}

func TestCompletionsInlineError(t *testing.T) {
	for body, want := range map[string]string{
		`data: {"error":{"message":"upstream died","code":502}}` + "\n\n":                                                  "upstream died",
		`data: {"choices":[{"delta":{"content":"a"}}]}` + "\n\n" + `data: {"error":"quota gone"}` + "\n\ndata: [DONE]\n\n": "quota gone",
	} {
		if res := reply(t, New(), body); res.StopReason != ai.StopError || !strings.Contains(res.ErrorMessage, want) {
			t.Errorf("%s: %v %q", body, res.StopReason, res.ErrorMessage)
		}
	}
}

func TestCompletionsNewToolCallAtSameIndex(t *testing.T) {
	res := reply(t, New(), `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{\"x\":"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"arguments":"1}"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"b","function":{"name":"g","arguments":"{\"y\":"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"","function":{"arguments":"2}"}}]},"finish_reason":"tool_calls"}]}

data: [DONE]

`)
	calls := res.ToolCalls()
	if len(calls) != 2 || calls[0].Name != "f" || calls[0].Arguments["x"] != 1.0 || calls[1].Name != "g" || calls[1].Arguments["y"] != 2.0 {
		t.Errorf("calls = %+v (%s)", calls, res.ErrorMessage)
	}
}

func TestResponsesKeepsMalformedArgumentsError(t *testing.T) {
	const body = `data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"c1","name":"f","arguments":""}}

data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"{\"path\": oops"}

data: {"type":"response.function_call_arguments.done","output_index":0,"item_id":"fc_1","arguments":"{\"path\": oops"}

data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"c1","name":"f","arguments":"{\"path\": oops"}}

data: {"type":"response.completed","response":{"id":"r","status":"completed"}}

`
	for _, d := range []ai.APIDriver{NewResponses(), NewCodexResponses()} {
		res := reply(t, d, body)
		if calls := res.ToolCalls(); len(calls) != 1 || calls[0].ArgumentsError == "" {
			t.Errorf("%s: calls = %+v (%s)", d.API(), calls, res.ErrorMessage)
		}
	}
}

func TestResponsesErrors(t *testing.T) {
	for body, want := range map[string]string{
		`{"type":"error","error":{"code":1234,"message":"nested numeric"}}`:                                                     "1234",
		`{"type":"error","code":"rate_limit_exceeded","message":"flat"}`:                                                        "flat",
		`{"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"response failed"}}}`: "response failed",
	} {
		if res := reply(t, NewResponses(), "data: "+body+"\n\n"); res.StopReason != ai.StopError || !strings.Contains(res.ErrorMessage, want) {
			t.Errorf("%s: %v %q", body, res.StopReason, res.ErrorMessage)
		}
	}
}

func TestResponsesWithoutOutputIndex(t *testing.T) {
	res := reply(t, NewResponses(), `data: {"type":"response.output_item.added","item":{"type":"message","id":"msg_1","role":"assistant","content":[]}}

data: {"type":"response.output_text.delta","item_id":"msg_1","delta":"Hello"}

data: {"type":"response.output_item.done","item":{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"Hello"}]}}

data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"c1","name":"f","arguments":""}}

data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"a\":1}"}

data: {"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"c1","name":"f","arguments":"{\"a\":1}"}}

data: {"type":"response.completed","response":{"id":"r","status":"completed"}}

`)
	calls := res.ToolCalls()
	if res.TextContent() != "Hello" || len(calls) != 1 || calls[0].Arguments["a"] != 1.0 {
		t.Errorf("result = %+v", res)
	}
}

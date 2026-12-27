package copilot

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"pi-go/pkg/ai"
)

func TestUsesResponses(t *testing.T) {
	for id, want := range map[string]bool{
		"gpt-5": true, "gpt-5.3-codex": true, "gpt-6.3-astra": true, "gpt-10": true,
		"gpt-5-mini": false, "gpt-4o": false, "gpt-4.1": false, "claude-opus-5.6": false, "gemini-4-neon": false,
	} {
		if UsesResponses(id) != want {
			t.Errorf("UsesResponses(%q) = %v", id, !want)
		}
	}
}

type seen struct {
	path   string
	header http.Header
}

func server(t *testing.T) (*httptest.Server, *[]seen) {
	t.Helper()
	var got []seen
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = append(got, seen{r.URL.Path, r.Header})
		switch r.URL.Path {
		case "/exchange":
			json.NewEncoder(w).Encode(map[string]any{"token": "tid=1;exp=2", "expires_at": 4_000_000_000})
		case "/responses": // Copilot leaves out output_index
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, `data: {"type":"response.output_item.added","item":{"type":"message","id":"m","content":[]}}

data: {"type":"response.output_text.delta","item_id":"m","delta":"R"}

data: {"type":"response.output_item.done","item":{"type":"message","id":"m","content":[{"type":"output_text","text":"R"}]}}

data: {"type":"response.completed","response":{"id":"r","status":"completed"}}

`)
		case "/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"C\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &got
}

func TestRoutingAndHeaders(t *testing.T) {
	srv, got := server(t)
	d := New()
	send := func(id string, msgs ...ai.Message) ai.Message {
		m := describe(id, "")
		m.BaseURL = srv.URL
		return d.Stream(context.Background(), m, ai.TranscriptContext{Messages: msgs}, ai.StreamOptions{APIKey: "tid=1"}).Result()
	}
	if res := send("gpt-6.3-astra", ai.NewUserTextMessage("x")); res.TextContent() != "R" {
		t.Errorf("responses: %+v", res)
	}
	image := ai.NewUserBlocksMessage([]ai.ContentBlock{ai.ImageBlock("QUJD", "image/png")})
	call := ai.Message{Role: ai.RoleAssistant, ContentIsBlocks: true, Content: []ai.ContentBlock{ai.ToolCallBlock("c", "f", nil)}}
	result := ai.Message{Role: ai.RoleToolResult, ToolCallID: "c", ContentIsBlocks: true, Content: []ai.ContentBlock{ai.TextBlock("ok")}}
	if res := send("claude-opus-5.6", image, call, result); res.TextContent() != "C" {
		t.Errorf("chat: %+v", res)
	}
	first, second := (*got)[0], (*got)[1]
	if first.path != "/responses" || first.header.Get("X-Initiator") != "user" || first.header.Get("Copilot-Vision-Request") != "" {
		t.Errorf("first request = %+v", first)
	}
	if second.path != "/chat/completions" || second.header.Get("X-Initiator") != "agent" || second.header.Get("Copilot-Vision-Request") != "true" || second.header.Get("Anthropic-Beta") == "" {
		t.Errorf("second request = %+v", second)
	}
	h := first.header
	if h.Get("Authorization") != "Bearer tid=1" || h.Get("Copilot-Integration-Id") == "" || !strings.HasPrefix(h.Get("Editor-Version"), "pi-go/") || !strings.HasPrefix(h.Get("User-Agent"), "pi-go/") {
		t.Errorf("headers = %v", h)
	}
}

func TestGitHubTokenIsExchangedOnce(t *testing.T) {
	srv, got := server(t)
	d := New()
	d.exchange.CopilotTokenURL = srv.URL + "/exchange"
	m := describe("gpt-4.1", "")
	m.BaseURL = srv.URL
	send := func() ai.Message {
		return d.Stream(context.Background(), m, ai.TranscriptContext{Messages: []ai.Message{ai.NewUserTextMessage("x")}}, ai.StreamOptions{APIKey: "ghu_secret"}).Result()
	}
	if res := send(); res.StopReason != ai.StopError || len(*got) != 0 {
		t.Fatalf("token was sent to an untrusted host: %q", res.ErrorMessage)
	}
	d.trusted = func(string) bool { return true }
	send()
	if res := send(); res.TextContent() != "C" {
		t.Fatalf("result = %+v", res)
	}
	var paths []string
	for _, s := range *got {
		paths = append(paths, s.path)
		if s.path == "/chat/completions" && s.header.Get("Authorization") != "Bearer tid=1;exp=2" {
			t.Errorf("authorization = %q", s.header.Get("Authorization"))
		}
	}
	if !slices.Equal(paths, []string{"/exchange", "/chat/completions", "/chat/completions"}) {
		t.Errorf("requests = %v", paths)
	}
}

func TestFetchModels(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.Header.Get("Authorization") != "Bearer tok" {
			t.Errorf("%s with %q", r.Method, r.Header.Get("Authorization"))
		}
		io.WriteString(w, `{"data":[
			{"id":"a-1","name":"A","version":"1","model_picker_enabled":true,"capabilities":{"type":"chat"}},
			{"id":"a-2","name":"A","version":"2","model_picker_enabled":true,"capabilities":{"type":"chat","limits":{"max_prompt_tokens":1000,"max_output_tokens":50},"supports":{"vision":true,"reasoning_effort":["low","high"]}}},
			{"id":"emb","model_picker_enabled":true,"capabilities":{"type":"embeddings"}},
			{"id":"hidden","capabilities":{"type":"chat"}},
			{"id":"gated","model_picker_enabled":true,"policy":{"state":"disabled"},"capabilities":{"type":"chat"}},
			{"id":"cat","model_picker_category":"versatile","capabilities":{"type":"chat"}}]}`)
	}))
	defer srv.Close()
	models, err := FetchModels(context.Background(), nil, srv.URL, "tok")
	if err != nil || len(models) != 2 || models[0].ID != "a-2" || models[1].ID != "cat" {
		t.Fatalf("models = %+v, %v", models, err)
	}
	if m := models[0]; m.ContextWindow != 1000 || m.MaxTokens != 50 || !m.SupportsImages() || !m.Reasoning || m.API != DriverName {
		t.Errorf("model = %+v", m)
	}
}

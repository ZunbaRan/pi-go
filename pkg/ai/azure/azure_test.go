package azure

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"pi-go/pkg/ai"
)

func TestEndpointURL(t *testing.T) {
	for _, n := range []string{"AZURE_RESOURCE_NAME", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_BASE_URL", "AZURE_OPENAI_API_VERSION", "AZURE_API_VERSION"} {
		t.Setenv(n, "")
	}
	res := map[string]string{"AZURE_RESOURCE_NAME": "acme"}
	dated := map[string]string{"AZURE_RESOURCE_NAME": "acme", "AZURE_OPENAI_API_VERSION": "2024-10-21"}
	for _, c := range []struct {
		base, path string
		env        map[string]string
		want       string
	}{
		{"", "/chat/completions", res, "https://acme.openai.azure.com/openai/v1/chat/completions?api-version=v1"},
		{"", "/responses", res, "https://acme.openai.azure.com/openai/v1/responses?api-version=v1"},
		{"", "/chat/completions", dated, "https://acme.openai.azure.com/openai/deployments/my%20gpt/chat/completions?api-version=2024-10-21"},
		{"", "/responses", dated, "https://acme.openai.azure.com/openai/responses?api-version=2024-10-21"},
		{"https://x.openai.azure.com/openai/v1/", "/responses", nil, "https://x.openai.azure.com/openai/v1/responses?api-version=v1"},
		{"https://x.openai.azure.com/openai/deployments/d?api-version=2025-01-01", "/chat/completions", nil, "https://x.openai.azure.com/openai/deployments/d/chat/completions?api-version=2025-01-01"},
		{"https://proxy.example/az", "/chat/completions", nil, "https://proxy.example/az/chat/completions?api-version=v1"},
	} {
		got, err := endpointURL(ai.Model{ID: "my gpt", BaseURL: c.base}, c.env, c.path)
		if err != nil || got != c.want {
			t.Errorf("%q %s = %q, %v\nwant %q", c.base, c.path, got, err, c.want)
		}
	}
	if _, err := endpointURL(ai.Model{ID: "d"}, nil, "/responses"); err == nil {
		t.Error("a missing resource name must be an error")
	}
}

func TestDriversSendAPIKeyHeader(t *testing.T) {
	var path, key, auth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path, key, auth = r.URL.RequestURI(), r.Header.Get("api-key"), r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "text/event-stream")
		if r.URL.Path == "/chat/completions" {
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			return
		}
		io.WriteString(w, "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r\",\"status\":\"completed\"}}\n\n")
	}))
	defer srv.Close()
	r := ai.NewRegistry()
	Register(r)
	for api, want := range map[string]string{ChatDriverName: "/chat/completions?api-version=v1", ResponsesDriverName: "/responses?api-version=v1"} {
		m := ai.Model{ID: "dep", Provider: ProviderID, API: api, BaseURL: srv.URL}
		res := r.Stream(context.Background(), m, ai.TranscriptContext{Messages: []ai.Message{ai.NewUserTextMessage("x")}}, ai.StreamOptions{APIKey: "secret"}).Result()
		if res.StopReason != ai.StopComplete || path != want || key != "secret" || auth != "" {
			t.Errorf("%s: %q path=%q api-key=%q authorization=%q", api, res.ErrorMessage, path, key, auth)
		}
	}
}

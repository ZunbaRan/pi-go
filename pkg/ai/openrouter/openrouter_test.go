package openrouter

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"pi-go/pkg/ai"
)

func TestFetchCatalog(t *testing.T) {
	bodies := map[string]string{
		"/models": `{"data":[
			{"id":"a/one","name":"One","context_length":1000,"architecture":{"input_modalities":["text"]},"pricing":{"prompt":"0.000001","completion":"0.000002"},
			 "supported_parameters":["reasoning"],"top_provider":{"max_completion_tokens":77}},
			{"id":"b/two","name":"Two","context_length":2000},{"id":""}]}`,
		"/images/models": `{"data":[{"id":"c/img","name":"Img"},{"id":"a/one","name":"One v2","context_length":null,"architecture":{"input_modalities":["image"]}}]}`,
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if b := bodies[r.URL.Path]; b != "" {
			io.WriteString(w, b)
		} else {
			w.WriteHeader(500)
		}
	}))
	defer srv.Close()
	models, err := FetchCatalog(context.Background(), nil, srv.URL+"/", "k")
	if err != nil || len(models) != 3 {
		t.Fatalf("models = %+v, %v", models, err)
	}
	one := models[0]
	if one.ID != "a/one" || models[1].ID != "b/two" || models[2].ID != "c/img" {
		t.Errorf("order = %s %s %s", one.ID, models[1].ID, models[2].ID)
	}
	if one.Name != "One v2" || one.ContextWindow != 1000 || one.MaxTokens != 77 || !one.SupportsImages() || !one.Reasoning || one.Cost.Input != 1 || one.Cost.Output != 2 {
		t.Errorf("merged model = %+v", one)
	}
	delete(bodies, "/images/models")
	if models, err := FetchCatalog(context.Background(), nil, srv.URL, ""); err != nil || len(models) != 2 {
		t.Errorf("one catalog is enough: %d, %v", len(models), err)
	}
	delete(bodies, "/models")
	if _, err := FetchCatalog(context.Background(), nil, srv.URL, ""); err == nil {
		t.Error("want an error when both catalogs fail")
	}
}

func TestDriver(t *testing.T) {
	var path string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.Path
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	r := ai.NewRegistry()
	Register(r)
	m, ok := r.ResolveModel(ProviderID, "anthropic/claude-opus-5.6")
	if !ok || m.API != DriverName || m.BaseURL != DefaultBaseURL {
		t.Fatalf("model = %+v", m)
	}
	m.BaseURL = srv.URL
	res := r.Stream(context.Background(), m, ai.TranscriptContext{Messages: []ai.Message{ai.NewUserTextMessage("x")}}, ai.StreamOptions{APIKey: "k"}).Result()
	if res.TextContent() != "hi" || path != "/chat/completions" {
		t.Errorf("path %q, result %+v", path, res)
	}
}

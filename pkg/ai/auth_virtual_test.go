package ai_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pi-go/pkg/ai"
	"pi-go/pkg/tools"
)

func TestAuthStoragePrecedenceAndCommandResolution(t *testing.T) {
	dir := t.TempDir()
	authPath := filepath.Join(dir, "auth.json")
	_ = os.WriteFile(authPath, []byte(`{
  // JSONC comment allowed
  "deepseek": {
    "type": "api_key",
    "key": "!printf 'secret-from-cmd-%s' \"$CUSTOM_SUFFIX\"",
    "env": { "CUSTOM_SUFFIX": "42" }
  }
}`), 0o600)

	store, err := ai.LoadAuthStorage(authPath)
	if err != nil {
		t.Fatalf("LoadAuthStorage failed: %v", err)
	}

	reg := ai.NewRegistry()
	reg.SetAuthStorage(store)
	reg.RegisterProvider(ai.Provider{
		ID:        "deepseek",
		Name:      "DeepSeek",
		API:       "openai-completions",
		EnvKeys:   []string{"DEEPSEEK_TEST_FALLBACK_KEY"},
		StaticKey: "static-fallback",
		Models:    []ai.Model{{ID: "deepseek-chat"}},
	})

	// auth.json overrides ambient env & StaticKey
	got := reg.ResolveAPIKey("deepseek", "", map[string]string{"DEEPSEEK_TEST_FALLBACK_KEY": "env-key"})
	if got != "secret-from-cmd-42" {
		t.Fatalf("got key %q, want %q", got, "secret-from-cmd-42")
	}

	// Explicit --api-key overrides auth.json
	if exp := reg.ResolveAPIKey("deepseek", "explicit-override", nil); exp != "explicit-override" {
		t.Fatalf("got %q, want explicit-override", exp)
	}
}

func TestVirtualModelDynamicRouting(t *testing.T) {
	reg := ai.NewRegistry()
	var routedModelID string

	reg.RegisterAPIDriver(&fakeDriver{onStream: func(m ai.Model, opts ai.StreamOptions) {
		routedModelID = m.ID + ":" + string(opts.Reasoning)
	}})
	reg.RegisterProvider(ai.Provider{
		ID:   "deepseek",
		Name: "DeepSeek",
		API:  "fake-api",
		Models: []ai.Model{
			{ID: "deepseek-fast", API: "fake-api", Provider: "deepseek"},
			{ID: "deepseek-reasoner", API: "fake-api", Provider: "deepseek", Reasoning: true},
		},
	})
	reg.RegisterVirtualModel(ai.VirtualModelDefinition{
		Provider:       "deepseek",
		ID:             "auto-router",
		Name:           "Auto Router",
		ThinkingLevels: []ai.ThinkingLevel{ai.ThinkingOff, ai.ThinkingHigh},
		Route: func(_ context.Context, req ai.ModelRouteRequest) (ai.ModelRoute, error) {
			phys, _ := reg.ResolveModel("deepseek", "deepseek-reasoner")
			return ai.ModelRoute{
				Model:         phys,
				ThinkingLevel: ai.ThinkingHigh,
			}, nil
		},
	})

	vm, ok := reg.ResolveModel("deepseek", "auto-router")
	if !ok || vm.API != ai.VirtualModelAPI {
		t.Fatalf("expected virtual model auto-router, got %+v (ok=%v)", vm, ok)
	}

	s := reg.Stream(context.Background(), vm, ai.TranscriptContext{}, ai.StreamOptions{Reasoning: ai.ThinkingLow})
	res := s.Result()
	if res.StopReason != ai.StopComplete {
		t.Fatalf("virtual stream failed: %+v", res)
	}
	if routedModelID != "deepseek-reasoner:high" {
		t.Fatalf("expected routedModelID='deepseek-reasoner:high', got %q", routedModelID)
	}
}

type fakeDriver struct {
	onStream func(m ai.Model, opts ai.StreamOptions)
}

func (f *fakeDriver) API() string { return "fake-api" }
func (f *fakeDriver) Stream(_ context.Context, model ai.Model, _ ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
	if f.onStream != nil {
		f.onStream(model, opts)
	}
	s := ai.NewEventStream(4)
	msg := ai.Message{
		Role:            ai.RoleAssistant,
		Content:         []ai.ContentBlock{ai.TextBlock("ok")},
		ContentIsBlocks: true,
		Provider:        model.Provider,
		Model:           model.ID,
		StopReason:      ai.StopComplete,
		Timestamp:       ai.NowMillis(),
	}
	s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &msg})
	s.End(&msg)
	return s
}

func TestPureGoOversizedImageResizeAndToolResultNormalization(t *testing.T) {
	// Generate a 3200x2400 PNG (> 2000px limit)
	img := image.NewRGBA(image.Rect(0, 0, 3200, 2400))
	for y := 0; y < 2400; y += 16 {
		for x := 0; x < 3200; x += 16 {
			img.SetRGBA(x, y, color.RGBA{R: uint8(x % 255), G: uint8(y % 255), B: 180, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	origB64 := base64.StdEncoding.EncodeToString(buf.Bytes())

	blocks := []ai.ContentBlock{
		ai.TextBlock("Screenshot captured"),
		ai.ImageBlock(origB64, "image/png"),
	}
	norm := tools.NormalizeToolResultImages(blocks, true, nil)
	if len(norm) != 3 {
		t.Fatalf("expected 3 blocks (text + resized image + dimension hint), got %d", len(norm))
	}
	rawResized, err := base64.StdEncoding.DecodeString(norm[1].Data)
	if err != nil {
		t.Fatal(err)
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(rawResized))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Width != 2000 || cfg.Height != 1500 {
		t.Errorf("expected resized dimensions 2000x1500, got %dx%d", cfg.Width, cfg.Height)
	}
	wantHint := "[Image: original 3200x2400, displayed at 2000x1500. Multiply coordinates by 1.60 to map to original image.]"
	if !strings.Contains(norm[2].Text, wantHint) {
		t.Errorf("got hint %q, want %q", norm[2].Text, wantHint)
	}
}

func TestEventStreamUnboundedProducerNeverDeadlocksResultOnlyCaller(t *testing.T) {
	// Small buffer (4), 2500 pushed delta events, caller only calls Result() without Events()
	s := ai.NewEventStream(4)
	go func() {
		for i := 0; i < 2500; i++ {
			s.Push(ai.AssistantMessageEvent{
				Type:  ai.AssistantEventTextDelta,
				Delta: "chunk",
			})
		}
		final := ai.Message{
			Role:            ai.RoleAssistant,
			Content:         []ai.ContentBlock{ai.TextBlock("long summary done")},
			ContentIsBlocks: true,
			StopReason:      ai.StopComplete,
		}
		s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: ai.StopComplete, Message: &final})
		s.End(&final)
	}()

	res := s.Result()
	if res.TextContent() != "long summary done" {
		t.Fatalf("unexpected Result(): %+v", res)
	}
}

func TestVirtualModelCrossProviderAPIKeyResolution(t *testing.T) {
	reg := ai.NewRegistry()
	var seenKey string
	var seenProv string
	reg.RegisterAPIDriver(&fakeDriver{onStream: func(m ai.Model, opts ai.StreamOptions) {
		seenProv = m.Provider
		seenKey = opts.APIKey
	}})
	reg.RegisterProvider(ai.Provider{
		ID:        "prov-a",
		Name:      "Provider A",
		API:       "fake-api",
		StaticKey: "key-from-prov-a",
		Models:    []ai.Model{{ID: "a-fast", API: "fake-api", Provider: "prov-a"}},
	})
	reg.RegisterProvider(ai.Provider{
		ID:        "prov-b",
		Name:      "Provider B",
		API:       "fake-api",
		StaticKey: "key-from-prov-b",
		Models:    []ai.Model{{ID: "b-flash", API: "fake-api", Provider: "prov-b"}},
	})
	reg.RegisterVirtualModel(ai.VirtualModelDefinition{
		Provider: "prov-a",
		ID:       "cross-router",
		Name:     "Cross Provider Router",
		Route: func(_ context.Context, _ ai.ModelRouteRequest) (ai.ModelRoute, error) {
			phys, _ := reg.ResolveModel("prov-b", "b-flash")
			return ai.ModelRoute{Model: phys, ThinkingLevel: ai.ThinkingOff}, nil
		},
	})

	vm, _ := reg.ResolveModel("prov-a", "cross-router")
	// Even if a caller pre-populated prov-a's ambient key, routing to prov-b must resolve prov-b's key!
	res := reg.Stream(context.Background(), vm, ai.TranscriptContext{}, ai.StreamOptions{
		APIKey: "key-from-prov-a",
	}).Result()
	if res.StopReason != ai.StopComplete {
		t.Fatalf("cross-provider virtual stream failed: %+v", res)
	}
	if seenProv != "prov-b" || seenKey != "key-from-prov-b" {
		t.Fatalf("expected prov-b + key-from-prov-b, got prov=%q key=%q", seenProv, seenKey)
	}
}



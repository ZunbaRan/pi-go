package ai_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pi-go/pkg/ai"
)

func TestModelsJSONClassifierAndImageCatalogIsolationAndOverrides(t *testing.T) {
	ctx := context.Background()

	// Mock server supporting both System One (/v1/classify), OpenAI chat JSON classify (/v1/chat/completions),
	// and OpenRouter images (/v1/images/generations).
	pngBytes := []byte("\x89PNG\r\n\x1a\nfake-png")
	pngB64 := base64.StdEncoding.EncodeToString(pngBytes)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/classify":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"answers": map[string]any{
					"safe":   map[string]any{"value": true, "confidence": 0.98},
					"intent": map[string]any{"value": "code", "probabilities": map[string]float64{"code": 0.9, "chat": 0.1}},
				},
				"usage": map[string]any{"input_tokens": 120, "output_tokens": 15, "total_tokens": 135},
			})
		case "/v1/chat/completions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			if _, hasMod := body["modalities"]; hasMod {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"choices": []map[string]any{
						{
							"message": map[string]any{
								"content": "Rendered diagram",
								"images": []map[string]any{
									{"image_url": map[string]any{"url": "data:image/png;base64," + pngB64}},
								},
							},
						},
					},
					"usage": map[string]any{"prompt_tokens": 80, "completion_tokens": 200, "total_tokens": 280},
				})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{
					{
						"message": map[string]any{
							"content": `{"answers":{"route":{"value":"local","confidence":0.94}}}`,
						},
					},
				},
				"usage": map[string]any{"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
			})
		case "/v1/images/generations":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{
					{"b64_json": pngB64},
				},
				"usage": map[string]any{"input_tokens": 40, "output_tokens": 500, "total_tokens": 540},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	dir := t.TempDir()
	modelsPath := filepath.Join(dir, "models.json")
	cfg := `{
  "providers": {
    "localhub": {
      "baseUrl": "` + srv.URL + `/v1",
      "api": "openai-completions",
      "apiKey": "sk-local-test",
      "classifierModelOverrides": {
        "gemma4": {
          "label": "Gemma 4 Decision Override",
          "cost": {"input": 1.0, "output": 2.0}
        }
      },
      "imageModelOverrides": {
        "flux-2": {
          "label": "Flux 2 Pro Override"
        }
      },
      "models": [
        {
          "id": "gemma4",
          "name": "Gemma 4 Chat"
        },
        {
          "type": "classifier",
          "id": "gemma4",
          "name": "Gemma 4 Decision",
          "api": "typesafe-system-one"
        },
        {
          "type": "classifier",
          "id": "router-mini",
          "name": "Router Mini",
          "api": "openai-completions-classify"
        },
        {
          "type": "image",
          "id": "flux-2",
          "name": "Flux 2",
          "api": "openrouter-images"
        },
        {
          "type": "image",
          "id": "gemini-flash-image",
          "name": "Gemini Flash Image",
          "api": "openrouter-chat-images"
        }
      ]
    }
  }
}`
	if err := os.WriteFile(modelsPath, []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}

	reg := ai.NewRegistry()
	if err := reg.LoadModelsJSON(modelsPath); err != nil {
		t.Fatalf("LoadModelsJSON failed: %v", err)
	}

	// 1. Chat catalog strictly excludes classifier and image models, even with shared ID "gemma4".
	chatModels := reg.AllModels()
	if len(chatModels) != 1 || chatModels[0].ID != "gemma4" || chatModels[0].EffectiveType() != ai.ModelTypeChat {
		t.Fatalf("expected only chat gemma4 in AllModels(), got %+v", chatModels)
	}
	availChat := reg.AvailableModels(nil)
	if len(availChat) != 1 || availChat[0].Name != "Gemma 4 Chat" {
		t.Fatalf("expected only chat gemma4 in AvailableModels(), got %+v", availChat)
	}

	// 2. Classifier catalog resolves shared ID "gemma4" independently and applies classifierModelOverrides.
	clsModel, ok := reg.ResolveModelOfType(ai.ModelTypeClassifier, "localhub", "gemma4")
	if !ok {
		t.Fatal("expected classifier gemma4 to resolve")
	}
	if clsModel.Label != "Gemma 4 Decision Override" || clsModel.API != "typesafe-system-one" {
		t.Fatalf("unexpected classifier gemma4 metadata: %+v", clsModel)
	}

	clsRes, err := reg.Classify(ctx, clsModel, ai.ClassifyRequest{
		State: "func main() { println(1) }",
		Questions: map[string]ai.ClassifierQuestion{
			"safe":   {Type: "bool", Instructions: "Is this snippet safe?"},
			"intent": {Type: "choice", Choices: []string{"code", "chat"}},
		},
	}, ai.StreamOptions{})
	if err != nil {
		t.Fatalf("Classify (system-one) failed: %v", err)
	}
	if clsRes.Answers["safe"].Value != true || clsRes.Answers["intent"].Value != "code" {
		t.Fatalf("unexpected classify answers: %+v", clsRes.Answers)
	}
	if clsRes.Usage.TotalTokens != 135 || clsRes.Usage.Cost.Total <= 0 {
		t.Fatalf("expected token and cost accounting on classify, got %+v", clsRes.Usage)
	}

	// Also verify openai-completions-classify driver.
	routerModel, ok := reg.ResolveModelOfType(ai.ModelTypeClassifier, "localhub", "router-mini")
	if !ok {
		t.Fatal("expected classifier router-mini to resolve")
	}
	routerRes, err := reg.Classify(ctx, routerModel, ai.ClassifyRequest{
		State: "run unit tests locally",
		Questions: map[string]ai.ClassifierQuestion{
			"route": {Type: "choice", Choices: []string{"local", "cloud"}},
		},
	}, ai.StreamOptions{})
	if err != nil {
		t.Fatalf("Classify (openai-completions-classify) failed: %v", err)
	}
	if routerRes.Answers["route"].Value != "local" {
		t.Fatalf("unexpected router answer: %+v", routerRes.Answers)
	}

	// 3. Image catalog resolves and executes both openrouter-images and openrouter-chat-images.
	imgModel, ok := reg.ResolveModelOfType(ai.ModelTypeImage, "localhub", "flux-2")
	if !ok || imgModel.Label != "Flux 2 Pro Override" {
		t.Fatalf("unexpected image model flux-2: ok=%v %+v", ok, imgModel)
	}
	imgRes, err := reg.GenerateImages(ctx, imgModel, ai.ImageRequest{
		Input:       []ai.ContentBlock{ai.TextBlock("Architecture diagram")},
		AspectRatio: "16:9",
	}, ai.StreamOptions{})
	if err != nil {
		t.Fatalf("GenerateImages (openrouter-images) failed: %v", err)
	}
	if len(imgRes.Output) != 1 || imgRes.Output[0].Type != ai.ContentImage || imgRes.Output[0].MimeType != "image/png" {
		t.Fatalf("unexpected image output: %+v", imgRes.Output)
	}

	chatImgModel, ok := reg.ResolveModelOfType(ai.ModelTypeImage, "localhub", "gemini-flash-image")
	if !ok {
		t.Fatal("expected gemini-flash-image to resolve")
	}
	chatImgRes, err := reg.GenerateImages(ctx, chatImgModel, ai.ImageRequest{
		Input: []ai.ContentBlock{ai.TextBlock("Render flowchart")},
	}, ai.StreamOptions{})
	if err != nil {
		t.Fatalf("GenerateImages (openrouter-chat-images) failed: %v", err)
	}
	if len(chatImgRes.Output) != 2 || chatImgRes.Output[0].Type != ai.ContentImage {
		t.Fatalf("unexpected chat-modalities image output: %+v", chatImgRes.Output)
	}
}

func TestModelsJSONRejectsTypeAPIMismatch(t *testing.T) {
	dir := t.TempDir()
	badPath := filepath.Join(dir, "models.json")
	// Classifier entry pointing to a chat API ("openai-completions") must fail validation.
	badCfg := `{
  "providers": {
    "broken": {
      "baseUrl": "http://127.0.0.1:9999/v1",
      "apiKey": "sk-test",
      "models": [
        {
          "type": "classifier",
          "id": "wrong-api",
          "api": "openai-completions"
        }
      ]
    }
  }
}`
	_ = os.WriteFile(badPath, []byte(badCfg), 0o600)
	reg := ai.NewRegistry()
	err := reg.LoadModelsJSON(badPath)
	if err == nil || !strings.Contains(err.Error(), "not a classifier API") {
		t.Fatalf("expected type-vs-API mismatch error, got: %v", err)
	}
}

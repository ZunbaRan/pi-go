package ai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// ClassifierQuestion defines one typed question (bool, choice, or score) for a decision model.
type ClassifierQuestion struct {
	Type         string            `json:"type"`                   // "bool", "choice", or "score"
	Instructions string            `json:"instructions,omitempty"` // What to judge
	Choices      []string          `json:"choices,omitempty"`      // Allowed options when Type == "choice"
	Criteria     map[string]string `json:"criteria,omitempty"`     // Optional rubric per choice / "true" / "false"
}

// ClassifyRequest is the input to a decision ("classifier") model.
type ClassifyRequest struct {
	State     any                           `json:"state,omitempty"`
	Questions map[string]ClassifierQuestion `json:"questions"`
	Images    []ContentBlock                `json:"images,omitempty"`
}

// ClassifierAnswer is one question's typed answer and optional probabilities.
type ClassifierAnswer struct {
	Value         any                `json:"value"`
	Probabilities map[string]float64 `json:"probabilities,omitempty"`
	Confidence    float64            `json:"confidence,omitempty"`
}

// ClassifyResult holds all typed answers and token/cost usage from a decision model call.
type ClassifyResult struct {
	Answers  map[string]ClassifierAnswer `json:"answers"`
	Usage    Usage                       `json:"usage"`
	Model    string                      `json:"model"`
	Provider string                      `json:"provider"`
}

// ClassifierDriver implements a decision-model wire protocol (e.g. "typesafe-system-one",
// "openai-decisions", "openai-completions-classify", "llama-cpp-classify").
type ClassifierDriver interface {
	API() string
	Classify(ctx context.Context, model Model, req ClassifyRequest, opts StreamOptions) (ClassifyResult, error)
}

// ImageRequest is the input to an image generation/editing ("image") model.
type ImageRequest struct {
	Input       []ContentBlock `json:"input"`
	AspectRatio string         `json:"aspectRatio,omitempty"`
	Size        string         `json:"size,omitempty"`
	Count       int            `json:"count,omitempty"`
}

// ImageResult holds generated image blocks and usage from an image model call.
type ImageResult struct {
	Output       []ContentBlock `json:"output"`
	StopReason   StopReason     `json:"stopReason"`
	ErrorMessage string         `json:"errorMessage,omitempty"`
	Usage        Usage          `json:"usage"`
	Model        string         `json:"model"`
	Provider     string         `json:"provider"`
}

// ImageDriver implements an image-model wire protocol (e.g. "openrouter-images",
// "openrouter-chat-images", "openai-images", "pi-image").
type ImageDriver interface {
	API() string
	GenerateImages(ctx context.Context, model Model, req ImageRequest, opts StreamOptions) (ImageResult, error)
}

var (
	builtinChatAPIs = map[string]bool{
		"openai-completions":     true,
		"openai-responses":       true,
		"openai-codex-responses": true,
		"azure-openai-responses": true,
		"anthropic-messages":     true,
		"google-generative-ai":   true,
		"google-vertex":          true,
		"antigravity-acp":        true,
		"deepseek-chat":          true,
	}
	builtinClassifierAPIs = map[string]bool{
		"typesafe-system-one":               true,
		"cloudflare-workers-ai-system-one":  true,
		"openai-decisions":                  true,
		"openai-completions-classify":       true,
		"llama-cpp-classify":                true,
		"pi-decision":                       true,
	}
	builtinImageAPIs = map[string]bool{
		"openrouter-images":      true,
		"openrouter-chat-images": true,
		"openai-images":          true,
		"pi-image":               true,
	}
)

// ValidateModelTypeAPI checks Pi 1.11.0's strict model-type <-> built-in API compatibility rule:
// an entry on a built-in API belonging to a different model type is rejected instead of becoming
// a broken model (and classifier/image entries must specify an API).
func (r *Registry) ValidateModelTypeAPI(kind ModelType, apiName string) error {
	apiName = strings.TrimSpace(apiName)
	switch kind {
	case ModelTypeClassifier:
		if apiName == "" {
			return errors.New("classifier model requires an explicit \"api\" field")
		}
		if builtinChatAPIs[apiName] || builtinImageAPIs[apiName] || r.hasChatDriver(apiName) || r.hasImageDriver(apiName) {
			if !builtinClassifierAPIs[apiName] && !r.hasClassifierDriver(apiName) {
				return fmt.Errorf("API %q is not a classifier API", apiName)
			}
		}
	case ModelTypeImage:
		if apiName == "" {
			return errors.New("image model requires an explicit \"api\" field")
		}
		if builtinChatAPIs[apiName] || builtinClassifierAPIs[apiName] || r.hasChatDriver(apiName) || r.hasClassifierDriver(apiName) {
			if !builtinImageAPIs[apiName] && !r.hasImageDriver(apiName) {
				return fmt.Errorf("API %q is not an image API", apiName)
			}
		}
	default: // chat
		if (builtinClassifierAPIs[apiName] || r.hasClassifierDriver(apiName)) && !builtinChatAPIs[apiName] && !r.hasChatDriver(apiName) {
			return fmt.Errorf("API %q is a classifier API; set \"type\": \"classifier\"", apiName)
		}
		if (builtinImageAPIs[apiName] || r.hasImageDriver(apiName)) && !builtinChatAPIs[apiName] && !r.hasChatDriver(apiName) {
			return fmt.Errorf("API %q is an image API; set \"type\": \"image\"", apiName)
		}
	}
	return nil
}

func (r *Registry) hasChatDriver(api string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	_, ok := r.drivers[api]
	return ok
}

func (r *Registry) hasClassifierDriver(api string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	_, ok := r.classifierDrivers[api]
	return ok
}

func (r *Registry) hasImageDriver(api string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	_, ok := r.imageDrivers[api]
	return ok
}

// RegisterClassifierDriver registers or replaces a decision-model protocol driver.
func (r *Registry) RegisterClassifierDriver(d ClassifierDriver) {
	if r == nil || d == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.classifierDrivers == nil {
		r.classifierDrivers = make(map[string]ClassifierDriver)
	}
	r.classifierDrivers[d.API()] = d
}

// RegisterImageDriver registers or replaces an image-model protocol driver.
func (r *Registry) RegisterImageDriver(d ImageDriver) {
	if r == nil || d == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.imageDrivers == nil {
		r.imageDrivers = make(map[string]ImageDriver)
	}
	r.imageDrivers[d.API()] = d
}

func (r *Registry) modelsOfTypeForProviderLocked(providerID string, kind ModelType) []Model {
	switch kind {
	case ModelTypeClassifier:
		if p, ok := r.providers[providerID]; ok {
			return append([]Model(nil), p.ClassifierModels...)
		}
		return nil
	case ModelTypeImage:
		if p, ok := r.providers[providerID]; ok {
			return append([]Model(nil), p.ImageModels...)
		}
		return nil
	default:
		return r.modelsForProviderLocked(providerID)
	}
}

// ModelsOfType returns all registered models of kind ("chat", "classifier", or "image").
func (r *Registry) ModelsOfType(kind ModelType) []Model {
	if kind == "" {
		kind = ModelTypeChat
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []Model
	for _, id := range r.orderedProviderIDsLocked() {
		out = append(out, r.modelsOfTypeForProviderLocked(id, kind)...)
	}
	return out
}

// AvailableModelsOfType returns models of kind whose provider has configured credentials.
func (r *Registry) AvailableModelsOfType(kind ModelType, env map[string]string) []Model {
	if kind == "" || kind == ModelTypeChat {
		return r.AvailableModels(env)
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []Model
	for _, id := range r.orderedProviderIDsLocked() {
		if !r.providerHasAuthLocked(id, env) {
			continue
		}
		// OpenAI Decisions API requires an API key and rejects ChatGPT OAuth tokens.
		if id == "openai" && kind == ModelTypeClassifier && r.authStorage != nil {
			if cred, has := r.authStorage.Read("openai", env); has && cred.Type == CredentialOAuth {
				continue
			}
		}
		out = append(out, r.modelsOfTypeForProviderLocked(id, kind)...)
	}
	return out
}

// ResolveModelOfType looks up a model of kind by (providerID, modelID).
func (r *Registry) ResolveModelOfType(kind ModelType, providerID, modelID string) (Model, bool) {
	if kind == "" || kind == ModelTypeChat {
		return r.ResolveModel(providerID, modelID)
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	if providerID != "" {
		models := r.modelsOfTypeForProviderLocked(providerID, kind)
		if len(models) == 0 {
			return Model{}, false
		}
		if modelID == "" {
			return models[0], true
		}
		for _, m := range models {
			if m.ID == modelID {
				return m, true
			}
		}
		return Model{}, false
	}
	for _, id := range r.orderedProviderIDsLocked() {
		models := r.modelsOfTypeForProviderLocked(id, kind)
		if modelID == "" && len(models) > 0 {
			return models[0], true
		}
		for _, m := range models {
			if m.ID == modelID {
				return m, true
			}
		}
	}
	return Model{}, false
}

func (r *Registry) prepareModelAuthAndHeaders(ctx context.Context, model *Model, opts *StreamOptions) error {
	r.mu.RLock()
	var provCopy *Provider
	if p := r.providers[model.Provider]; p != nil {
		cp := *p
		provCopy = &cp
	}
	authStore := r.authStorage
	allowedOrigins := r.oauthOrigins
	r.mu.RUnlock()

	if model.BaseURL == "" && provCopy != nil {
		model.BaseURL = provCopy.BaseURL
	}
	if opts.APIKey == "" {
		resolvedKey := ""
		if authStore != nil {
			key, hasStored, refreshErr := authStore.ResolveOrRefreshKey(ctx, model.Provider, opts.Env)
			if refreshErr == nil && hasStored {
				if owner, owned := authStore.ownsOAuthToken(key); owned && !oauthOriginAllowed(owner, model.BaseURL, allowedOrigins[owner]) {
					return oauthOriginError(owner, model.BaseURL)
				}
				resolvedKey = key
			} else if refreshErr != nil && provCopy != nil {
				resolvedKey = provCopy.APIKey("", opts.Env)
				if resolvedKey == "" {
					return fmt.Errorf("OAuth token refresh failed for %s: %w", model.Provider, refreshErr)
				}
			}
		}
		if resolvedKey == "" && provCopy != nil {
			resolvedKey = provCopy.APIKey("", opts.Env)
		}
		opts.APIKey = resolvedKey
	}
	if provCopy != nil && len(provCopy.Headers) > 0 {
		merged := make(map[string]string, len(provCopy.Headers)+len(opts.Headers))
		for k, v := range provCopy.Headers {
			merged[k] = ExpandEnvPlaceholders(v, opts.Env)
		}
		for k, v := range opts.Headers {
			merged[k] = v
		}
		opts.Headers = merged
	}
	return nil
}

// Classify executes a decision ("classifier") model request and computes cost usage.
func (r *Registry) Classify(ctx context.Context, model Model, req ClassifyRequest, opts StreamOptions) (ClassifyResult, error) {
	if len(req.Questions) == 0 {
		return ClassifyResult{}, errors.New("classify: at least one question is required")
	}
	if len(req.Images) > 0 && !model.SupportsImages() {
		return ClassifyResult{}, fmt.Errorf("classifier model %s/%s does not accept image inputs", model.Provider, model.ID)
	}
	r.mu.RLock()
	drv, ok := r.classifierDrivers[model.API]
	r.mu.RUnlock()
	if !ok {
		return ClassifyResult{}, fmt.Errorf("model %s/%s has no classifier implementation for API %q", model.Provider, model.ID, model.API)
	}
	if err := r.prepareModelAuthAndHeaders(ctx, &model, &opts); err != nil {
		return ClassifyResult{}, err
	}
	res, err := drv.Classify(ctx, model, req, opts)
	if err != nil {
		return ClassifyResult{}, err
	}
	if res.Model == "" {
		res.Model = model.ID
	}
	if res.Provider == "" {
		res.Provider = model.Provider
	}
	CalculateCost(model, &res.Usage)
	return res, nil
}

// GenerateImages executes an image generation/editing ("image") model request and computes cost usage.
func (r *Registry) GenerateImages(ctx context.Context, model Model, req ImageRequest, opts StreamOptions) (ImageResult, error) {
	if len(req.Input) == 0 {
		return ImageResult{}, errors.New("generateImages: input is required")
	}
	r.mu.RLock()
	drv, ok := r.imageDrivers[model.API]
	r.mu.RUnlock()
	if !ok {
		return ImageResult{}, fmt.Errorf("model %s/%s has no image implementation for API %q", model.Provider, model.ID, model.API)
	}
	if err := r.prepareModelAuthAndHeaders(ctx, &model, &opts); err != nil {
		return ImageResult{}, err
	}
	res, err := drv.GenerateImages(ctx, model, req, opts)
	if err != nil {
		return ImageResult{}, err
	}
	if res.Model == "" {
		res.Model = model.ID
	}
	if res.Provider == "" {
		res.Provider = model.Provider
	}
	if res.StopReason == "" {
		res.StopReason = StopComplete
	}
	CalculateCost(model, &res.Usage)
	return res, nil
}

// --- Built-in Decision & Image Protocol Drivers ---

func registerBuiltinDecisionAndImageDrivers(r *Registry) {
	for _, api := range []string{"typesafe-system-one", "cloudflare-workers-ai-system-one", "openai-decisions", "pi-decision"} {
		r.classifierDrivers[api] = &systemOneClassifierDriver{apiName: api}
	}
	for _, api := range []string{"openai-completions-classify", "llama-cpp-classify"} {
		r.classifierDrivers[api] = &chatJSONClassifierDriver{apiName: api}
	}
	for _, api := range []string{"openrouter-images", "openai-images", "pi-image"} {
		r.imageDrivers[api] = &restImagesDriver{apiName: api}
	}
	r.imageDrivers["openrouter-chat-images"] = &chatModalitiesImageDriver{apiName: "openrouter-chat-images"}
}

func doJSONPost(ctx context.Context, url string, payload any, opts StreamOptions, authHeader *bool) ([]byte, int, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, 0, err
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = 60 * time.Second
	}
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, 0, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	sendAuth := authHeader == nil || *authHeader
	if sendAuth && strings.TrimSpace(opts.APIKey) != "" {
		httpReq.Header.Set("Authorization", "Bearer "+strings.TrimSpace(opts.APIKey))
	}
	for k, v := range opts.Headers {
		httpReq.Header.Set(k, v)
	}
	client := opts.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 32*1024*1024))
	if err != nil {
		return nil, resp.StatusCode, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return raw, resp.StatusCode, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return raw, resp.StatusCode, nil
}

type systemOneClassifierDriver struct{ apiName string }

func (d *systemOneClassifierDriver) API() string { return d.apiName }

func (d *systemOneClassifierDriver) Classify(ctx context.Context, model Model, req ClassifyRequest, opts StreamOptions) (ClassifyResult, error) {
	base := strings.TrimRight(strings.TrimSpace(model.BaseURL), "/")
	if base == "" {
		return ClassifyResult{}, fmt.Errorf("%s: baseUrl is required for model %s/%s", d.apiName, model.Provider, model.ID)
	}
	endpoint := base + "/classify"
	if d.apiName == "openai-decisions" {
		endpoint = base + "/decisions"
	}
	payload := map[string]any{
		"model":     model.ID,
		"questions": req.Questions,
	}
	if req.State != nil {
		payload["state"] = req.State
	}
	if len(req.Images) > 0 {
		imgs := make([]map[string]any, 0, len(req.Images))
		for _, im := range req.Images {
			if im.Type == ContentImage && im.Data != "" {
				imgs = append(imgs, map[string]any{"type": "image", "data": im.Data, "mimeType": im.MimeType})
			}
		}
		if len(imgs) > 0 {
			payload["images"] = imgs
		}
	}
	var authHdr *bool
	if model.Compat != nil {
		authHdr = model.Compat.AuthHeader
	}
	raw, _, err := doJSONPost(ctx, endpoint, payload, opts, authHdr)
	if err != nil {
		return ClassifyResult{}, err
	}
	var parsed struct {
		Answers map[string]ClassifierAnswer `json:"answers"`
		Usage   struct {
			InputTokens  int `json:"input_tokens"`
			PromptTokens int `json:"prompt_tokens"`
			OutputTokens int `json:"output_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return ClassifyResult{}, fmt.Errorf("decode %s response: %w", d.apiName, err)
	}
	if parsed.Answers == nil {
		parsed.Answers = map[string]ClassifierAnswer{}
	}
	inTok := parsed.Usage.InputTokens
	if inTok == 0 {
		inTok = parsed.Usage.PromptTokens
	}
	return ClassifyResult{
		Answers:  parsed.Answers,
		Usage:    Usage{Input: inTok, Output: parsed.Usage.OutputTokens, TotalTokens: inTok + parsed.Usage.OutputTokens},
		Model:    model.ID,
		Provider: model.Provider,
	}, nil
}

type chatJSONClassifierDriver struct{ apiName string }

func (d *chatJSONClassifierDriver) API() string { return d.apiName }

func (d *chatJSONClassifierDriver) Classify(ctx context.Context, model Model, req ClassifyRequest, opts StreamOptions) (ClassifyResult, error) {
	base := strings.TrimRight(strings.TrimSpace(model.BaseURL), "/")
	if base == "" {
		return ClassifyResult{}, fmt.Errorf("%s: baseUrl is required for model %s/%s", d.apiName, model.Provider, model.ID)
	}
	stateJSON, _ := json.Marshal(req.State)
	qJSON, _ := json.Marshal(req.Questions)
	prompt := fmt.Sprintf("Answer every question in strict JSON of shape {\"answers\": {\"<questionKey>\": {\"value\": <bool|string|number>, \"confidence\": <0..1>}}}.\nQuestions: %s\nState: %s", string(qJSON), string(stateJSON))

	var userContent any = prompt
	if len(req.Images) > 0 {
		parts := []map[string]any{{"type": "text", "text": prompt}}
		for _, im := range req.Images {
			if im.Type == ContentImage && im.Data != "" {
				mime := im.MimeType
				if mime == "" {
					mime = "image/png"
				}
				parts = append(parts, map[string]any{
					"type":      "image_url",
					"image_url": map[string]any{"url": "data:" + mime + ";base64," + im.Data},
				})
			}
		}
		userContent = parts
	}

	payload := map[string]any{
		"model":           model.ID,
		"temperature":     0,
		"response_format": map[string]any{"type": "json_object"},
		"messages": []map[string]any{
			{"role": "system", "content": "You are a calibrated decision classifier. Respond with valid JSON only."},
			{"role": "user", "content": userContent},
		},
	}
	var authHdr *bool
	if model.Compat != nil {
		authHdr = model.Compat.AuthHeader
	}
	raw, _, err := doJSONPost(ctx, base+"/chat/completions", payload, opts, authHdr)
	if err != nil {
		return ClassifyResult{}, err
	}
	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return ClassifyResult{}, err
	}
	if len(resp.Choices) == 0 {
		return ClassifyResult{}, errors.New("classifier returned no choices")
	}
	txt := strings.TrimSpace(resp.Choices[0].Message.Content)
	txt = strings.TrimPrefix(txt, "```json")
	txt = strings.TrimPrefix(txt, "```")
	txt = strings.TrimSuffix(txt, "```")
	var ansWrap struct {
		Answers map[string]ClassifierAnswer `json:"answers"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(txt)), &ansWrap); err != nil {
		return ClassifyResult{}, fmt.Errorf("invalid classifier JSON output: %w", err)
	}
	if ansWrap.Answers == nil {
		ansWrap.Answers = map[string]ClassifierAnswer{}
	}
	return ClassifyResult{
		Answers:  ansWrap.Answers,
		Usage:    Usage{Input: resp.Usage.PromptTokens, Output: resp.Usage.CompletionTokens, TotalTokens: resp.Usage.PromptTokens + resp.Usage.CompletionTokens},
		Model:    model.ID,
		Provider: model.Provider,
	}, nil
}

type restImagesDriver struct{ apiName string }

func (d *restImagesDriver) API() string { return d.apiName }

func (d *restImagesDriver) GenerateImages(ctx context.Context, model Model, req ImageRequest, opts StreamOptions) (ImageResult, error) {
	base := strings.TrimRight(strings.TrimSpace(model.BaseURL), "/")
	if base == "" {
		return ImageResult{}, fmt.Errorf("%s: baseUrl is required for model %s/%s", d.apiName, model.Provider, model.ID)
	}
	endpoint := base + "/images/generations"
	if strings.HasSuffix(base, "/images/generations") || strings.HasSuffix(base, "/images") {
		endpoint = base
	}
	var prompts []string
	var refs []map[string]any
	for _, b := range req.Input {
		switch b.Type {
		case ContentText:
			if strings.TrimSpace(b.Text) != "" {
				prompts = append(prompts, b.Text)
			}
		case ContentImage:
			if b.Data != "" {
				refs = append(refs, map[string]any{"type": "image", "data": b.Data, "mimeType": b.MimeType})
			}
		}
	}
	payload := map[string]any{
		"model":           model.ID,
		"prompt":          strings.Join(prompts, "\n"),
		"response_format": "b64_json",
	}
	if len(refs) > 0 {
		payload["images"] = refs
	}
	if req.Size != "" {
		payload["size"] = req.Size
	}
	if req.AspectRatio != "" {
		payload["aspect_ratio"] = req.AspectRatio
	}
	if req.Count > 0 {
		payload["n"] = req.Count
	}
	var authHdr *bool
	if model.Compat != nil {
		authHdr = model.Compat.AuthHeader
	}
	raw, _, err := doJSONPost(ctx, endpoint, payload, opts, authHdr)
	if err != nil {
		return ImageResult{Output: []ContentBlock{}, StopReason: StopError, ErrorMessage: err.Error(), Model: model.ID, Provider: model.Provider}, nil
	}
	var parsed struct {
		Data []struct {
			B64JSON  string `json:"b64_json"`
			Data     string `json:"data"`
			MimeType string `json:"mime_type"`
			URL      string `json:"url"`
		} `json:"data"`
		Usage struct {
			InputTokens  int `json:"input_tokens"`
			OutputTokens int `json:"output_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return ImageResult{}, fmt.Errorf("decode %s response: %w", d.apiName, err)
	}
	blocks := make([]ContentBlock, 0, len(parsed.Data))
	for _, item := range parsed.Data {
		b64 := item.B64JSON
		if b64 == "" {
			b64 = item.Data
		}
		if strings.HasPrefix(b64, "data:") {
			if comma := strings.IndexByte(b64, ','); comma > 0 {
				hdr := b64[5:comma]
				b64 = b64[comma+1:]
				if semi := strings.IndexByte(hdr, ';'); semi > 0 && item.MimeType == "" {
					item.MimeType = hdr[:semi]
				}
			}
		}
		if b64 == "" {
			continue
		}
		mime := item.MimeType
		if mime == "" {
			mime = sniffBase64ImageMime(b64)
		}
		blocks = append(blocks, ImageBlock(b64, mime))
	}
	tot := parsed.Usage.TotalTokens
	if tot == 0 {
		tot = parsed.Usage.InputTokens + parsed.Usage.OutputTokens
	}
	return ImageResult{
		Output:     blocks,
		StopReason: StopComplete,
		Usage:      Usage{Input: parsed.Usage.InputTokens, Output: parsed.Usage.OutputTokens, TotalTokens: tot},
		Model:      model.ID,
		Provider:   model.Provider,
	}, nil
}

type chatModalitiesImageDriver struct{ apiName string }

func (d *chatModalitiesImageDriver) API() string { return d.apiName }

func (d *chatModalitiesImageDriver) GenerateImages(ctx context.Context, model Model, req ImageRequest, opts StreamOptions) (ImageResult, error) {
	base := strings.TrimRight(strings.TrimSpace(model.BaseURL), "/")
	if base == "" {
		return ImageResult{}, fmt.Errorf("%s: baseUrl is required for model %s/%s", d.apiName, model.Provider, model.ID)
	}
	var parts []map[string]any
	for _, b := range req.Input {
		switch b.Type {
		case ContentText:
			parts = append(parts, map[string]any{"type": "text", "text": b.Text})
		case ContentImage:
			mime := b.MimeType
			if mime == "" {
				mime = "image/png"
			}
			parts = append(parts, map[string]any{
				"type":      "image_url",
				"image_url": map[string]any{"url": "data:" + mime + ";base64," + b.Data},
			})
		}
	}
	payload := map[string]any{
		"model":      model.ID,
		"modalities": []string{"image", "text"},
		"messages":   []map[string]any{{"role": "user", "content": parts}},
	}
	if req.AspectRatio != "" || req.Size != "" {
		imgCfg := map[string]any{}
		if req.AspectRatio != "" {
			imgCfg["aspect_ratio"] = req.AspectRatio
		}
		if req.Size != "" {
			imgCfg["image_size"] = req.Size
		}
		payload["image_config"] = imgCfg
	}
	var authHdr *bool
	if model.Compat != nil {
		authHdr = model.Compat.AuthHeader
	}
	raw, _, err := doJSONPost(ctx, base+"/chat/completions", payload, opts, authHdr)
	if err != nil {
		return ImageResult{Output: []ContentBlock{}, StopReason: StopError, ErrorMessage: err.Error(), Model: model.ID, Provider: model.Provider}, nil
	}
	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
				Images  []struct {
					ImageURL struct {
						URL string `json:"url"`
					} `json:"image_url"`
				} `json:"images"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return ImageResult{}, err
	}
	out := make([]ContentBlock, 0)
	for _, ch := range resp.Choices {
		for _, im := range ch.Message.Images {
			u := im.ImageURL.URL
			if strings.HasPrefix(u, "data:") {
				if comma := strings.IndexByte(u, ','); comma > 0 {
					hdr := u[5:comma]
					b64 := u[comma+1:]
					mime := "image/png"
					if semi := strings.IndexByte(hdr, ';'); semi > 0 {
						mime = hdr[:semi]
					}
					out = append(out, ImageBlock(b64, mime))
				}
			}
		}
		if strings.TrimSpace(ch.Message.Content) != "" {
			out = append(out, TextBlock(ch.Message.Content))
		}
	}
	return ImageResult{
		Output:     out,
		StopReason: StopComplete,
		Usage:      Usage{Input: resp.Usage.PromptTokens, Output: resp.Usage.CompletionTokens, TotalTokens: resp.Usage.TotalTokens},
		Model:      model.ID,
		Provider:   model.Provider,
	}, nil
}

func sniffBase64ImageMime(b64 string) string {
	sample := b64
	if len(sample) > 64 {
		sample = sample[:64]
	}
	raw, err := base64.StdEncoding.DecodeString(sample)
	if err == nil && len(raw) >= 4 {
		switch {
		case bytes.HasPrefix(raw, []byte{0x89, 'P', 'N', 'G'}):
			return "image/png"
		case bytes.HasPrefix(raw, []byte{0xFF, 0xD8, 0xFF}):
			return "image/jpeg"
		case bytes.HasPrefix(raw, []byte("GIF8")):
			return "image/gif"
		case len(raw) >= 12 && bytes.HasPrefix(raw, []byte("RIFF")) && bytes.Equal(raw[8:12], []byte("WEBP")):
			return "image/webp"
		}
	}
	return "image/png"
}

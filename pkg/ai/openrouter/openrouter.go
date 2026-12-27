// Package openrouter provides the OpenRouter provider, its "openrouter" APIDriver and its model
// catalog.
//
// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.
package openrouter

import (
	"context"
	"errors"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/openai"
)

const (
	ProviderID = ai.ProviderOpenRouter
	// DriverName is Chat Completions as OpenRouter serves it.
	DriverName = "openrouter"
	// DefaultBaseURL is the OpenRouter API.
	DefaultBaseURL = "https://openrouter.ai/api/v1"
)

// New creates the "openrouter" driver.
func New() *openai.Driver {
	d := openai.New()
	d.Endpoint.API = DriverName
	return d
}

type wireModel struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	ContextLength *int   `json:"context_length"`
	Architecture  struct {
		Input  []string `json:"input_modalities"`
		Output []string `json:"output_modalities"`
	} `json:"architecture"`
	TopProvider struct {
		MaxOutput int `json:"max_completion_tokens"`
	} `json:"top_provider"`
	Pricing    map[string]any `json:"pricing"`
	Parameters []string       `json:"supported_parameters"`
}

// merge adds a second catalog's entry for the same model.
func (m *wireModel) merge(o wireModel) {
	if o.Name != "" {
		m.Name = o.Name
	}
	if o.ContextLength != nil {
		m.ContextLength = o.ContextLength
	}
	m.Architecture.Input = append(m.Architecture.Input, o.Architecture.Input...)
	m.Architecture.Output = append(m.Architecture.Output, o.Architecture.Output...)
	m.Parameters = append(m.Parameters, o.Parameters...)
	if m.TopProvider.MaxOutput == 0 {
		m.TopProvider = o.TopProvider
	}
	if m.Pricing == nil {
		m.Pricing = o.Pricing
	}
}

// price reads a per-token price, given as a decimal string, in USD per million tokens.
func (m *wireModel) price(kind string) float64 {
	s, _ := m.Pricing[kind].(string)
	f, err := strconv.ParseFloat(s, 64)
	if err != nil || f < 0 { // -1 marks a price that varies
		return 0
	}
	return f * 1e6
}

func (m *wireModel) model(baseURL string) ai.Model {
	out := ai.Model{ID: m.ID, Name: m.Name, Provider: ProviderID, API: DriverName, BaseURL: baseURL}
	// What OpenRouter states comes first; the rest is filled in from the model's ID.
	if len(m.Architecture.Input) > 0 {
		out.Input = []string{"text"}
		if slices.Contains(m.Architecture.Input, "image") {
			out.Input = append(out.Input, "image")
		}
	}
	if m.ContextLength != nil {
		out.ContextWindow = *m.ContextLength
	}
	out.MaxTokens = m.TopProvider.MaxOutput
	known := ai.DescribeModel(m.ID, m.Name)
	if len(out.Input) == 0 {
		out.Input = known.Input
	}
	if out.ContextWindow <= 0 {
		out.ContextWindow = known.ContextWindow
	}
	if out.MaxTokens <= 0 {
		out.MaxTokens = min(known.MaxTokens, out.ContextWindow)
	}
	if out.Name == "" {
		out.Name = m.ID
	}
	out.Reasoning = known.Reasoning
	if len(m.Parameters) > 0 {
		out.Reasoning = slices.Contains(m.Parameters, "reasoning")
	}
	if out.Reasoning {
		out.ThinkingLevelMap = known.ThinkingLevelMap
	}
	if len(m.Pricing) > 0 {
		out.Cost = ai.ModelCost{
			Input:      m.price("prompt"),
			Output:     m.price("completion"),
			CacheRead:  m.price("input_cache_read"),
			CacheWrite: m.price("input_cache_write"),
		}
	} else {
		out.Cost = known.Cost
	}
	return out
}

// FetchCatalog lists OpenRouter's models, combining the general and the image catalog. One of
// the two answering is enough. An empty baseURL uses DefaultBaseURL, and the key is optional.
func FetchCatalog(ctx context.Context, client *http.Client, baseURL, apiKey string) ([]ai.Model, error) {
	baseURL = strings.TrimRight(baseURL, "/")
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	header := http.Header{}
	if apiKey != "" {
		header.Set("Authorization", "Bearer "+apiKey)
	}
	paths := []string{"/models", "/images/models"}
	lists := make([][]wireModel, len(paths))
	errs := make([]error, len(paths))
	var wg sync.WaitGroup
	for i, path := range paths {
		wg.Go(func() {
			var body struct {
				Data []wireModel `json:"data"`
			}
			errs[i] = ai.GetJSON(ctx, client, ProviderID, baseURL+path, header, &body)
			lists[i] = body.Data
		})
	}
	wg.Wait()
	if errs[0] != nil && errs[1] != nil {
		return nil, errors.Join(errs...)
	}

	var order []*wireModel
	byID := map[string]*wireModel{}
	for i, list := range lists {
		if errs[i] != nil {
			continue
		}
		for _, m := range list {
			if m.ID == "" {
				continue
			}
			if seen := byID[m.ID]; seen != nil {
				seen.merge(m)
				continue
			}
			byID[m.ID] = &m
			order = append(order, &m)
		}
	}
	models := make([]ai.Model, len(order))
	for i, m := range order {
		models[i] = m.model(baseURL)
	}
	return models, nil
}

// Provider returns the OpenRouter provider with a short default list; RefreshModels loads the
// full catalog.
func Provider() ai.Provider {
	p := ai.Provider{
		ID:      ProviderID,
		Name:    "OpenRouter",
		BaseURL: DefaultBaseURL,
		API:     DriverName,
		EnvKeys: []string{"OPENROUTER_API_KEY"},
	}
	for _, m := range [][2]string{
		{"anthropic/claude-opus-5.6", "Claude Opus 5.6"},
		{"anthropic/claude-sonnet-5.6", "Claude Sonnet 5.6"},
		{"openai/gpt-6.3-astra", "GPT-6.3 Astra"},
		{"google/gemini-4-neon", "Gemini 4 Neon"},
		{"moonshotai/kimi-k3.1-pro", "Kimi K3.1 Pro"},
		{"z-ai/glm-5.4", "GLM-5.4"},
	} {
		p.Models = append(p.Models, ai.DescribeModel(m[0], m[1]))
	}
	return p
}

// RefreshModels replaces the registry's OpenRouter models with the live catalog.
func RefreshModels(ctx context.Context, r *ai.Registry, env map[string]string) error {
	p, ok := r.Provider(ProviderID)
	if !ok {
		def := Provider()
		p = &def
	}
	models, err := FetchCatalog(ctx, nil, p.BaseURL, r.ResolveAPIKey(ProviderID, "", env))
	if err != nil {
		return err
	}
	if len(models) == 0 {
		return errors.New("OpenRouter returned an empty catalog")
	}
	p.Models = models
	r.RegisterProvider(*p)
	return nil
}

// Register installs the OpenRouter driver and provider.
func Register(r *ai.Registry) {
	r.RegisterAPIDriver(New())
	r.RegisterProvider(Provider())
}

package openai

import (
	_ "embed"
	"encoding/json"
	"sort"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/modelcaps"
)

const (
	OpenAIProviderID          = "openai"
	OpenAIDefaultBaseURL      = "https://api.openai.com/v1"
	OpenAICodexProviderID     = "openai-codex"
	OpenAICodexDefaultBaseURL = "https://chatgpt.com/backend-api"
)

//go:embed data/openai.json
var rawOpenAICatalog []byte

//go:embed data/openai-codex.json
var rawOpenAICodexCatalog []byte

type catalogModelEntry struct {
	Type             string            `json:"type"`
	ID               string            `json:"id"`
	Name             string            `json:"name"`
	Label            string            `json:"label"`
	Rank             int               `json:"rank"`
	API              string            `json:"api"`
	Provider         string            `json:"provider"`
	BaseURL          string            `json:"baseUrl"`
	Reasoning        bool              `json:"reasoning"`
	ThinkingLevelMap map[string]any    `json:"thinkingLevelMap"`
	Input            []string          `json:"input"`
	Cost             ai.ModelCost      `json:"cost"`
	ContextWindow    int               `json:"contextWindow"`
	MaxTokens        int               `json:"maxTokens"`
	Headers          map[string]string `json:"headers"`
	Compat           *ai.Compat        `json:"compat"`
}

func flattenEmbeddedChatCatalog(raw []byte, apiBucket, providerID, defaultBaseURL string) []ai.Model {
	var top map[string]map[string]catalogModelEntry
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil
	}
	bucket := top[apiBucket]
	if len(bucket) == 0 {
		return nil
	}
	keys := make([]string, 0, len(bucket))
	for k := range bucket {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	out := make([]ai.Model, 0, len(keys))
	for _, k := range keys {
		entry := bucket[k]
		if entry.Type != "" && entry.Type != "chat" {
			continue
		}
		api := entry.API
		if api == "" {
			api = apiBucket
		}
		base := entry.BaseURL
		if base == "" {
			base = defaultBaseURL
		}
		prov := entry.Provider
		if prov == "" {
			prov = providerID
		}
		out = append(out, ai.Model{
			ID:               entry.ID,
			Name:             entry.Name,
			Label:            entry.Label,
			Rank:             entry.Rank,
			API:              api,
			Provider:         prov,
			BaseURL:          base,
			Reasoning:        entry.Reasoning,
			ThinkingLevelMap: entry.ThinkingLevelMap,
			Input:            entry.Input,
			Cost:             entry.Cost,
			ContextWindow:    entry.ContextWindow,
			MaxTokens:        entry.MaxTokens,
			Headers:          entry.Headers,
			Compat:           entry.Compat,
		})
	}
	return out
}

// OpenAIBuiltinModels returns the built-in OpenAI Responses chat model catalog (aligned 1:1 with @earendil-works/pi-ai v1.9.0).
func OpenAIBuiltinModels() []ai.Model {
	return flattenEmbeddedChatCatalog(rawOpenAICatalog, ResponsesDriverName, OpenAIProviderID, OpenAIDefaultBaseURL)
}

// OpenAICodexBuiltinModels returns the built-in OpenAI Codex chat model catalog (aligned with @earendil-works/pi-ai v1.9.0 + standard Codex CLI models).
func OpenAICodexBuiltinModels() []ai.Model {
	models := flattenEmbeddedChatCatalog(rawOpenAICodexCatalog, CodexResponsesDriverName, OpenAICodexProviderID, OpenAICodexDefaultBaseURL)
	seen := make(map[string]bool, len(models))
	for _, m := range models {
		seen[m.ID] = true
	}
	// Ensure widely-used Codex CLI model IDs (gpt-5.4, gpt-5.3-codex, gpt-5.2-codex) are available under openai-codex as well.
	extras := []ai.Model{
		{
			ID:               "gpt-5.4",
			Name:             "GPT-5.4",
			API:              CodexResponsesDriverName,
			Provider:         OpenAICodexProviderID,
			BaseURL:          OpenAICodexDefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: map[string]any{"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh"},
			Input:            []string{"text", "image"},
			Cost:             ai.ModelCost{Input: 2.5, Output: 15, CacheRead: 0.25},
			ContextWindow:    272_000,
			MaxTokens:        128_000,
		},
		{
			ID:               "gpt-5.3-codex",
			Name:             "GPT-5.3 Codex",
			API:              CodexResponsesDriverName,
			Provider:         OpenAICodexProviderID,
			BaseURL:          OpenAICodexDefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: map[string]any{"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh"},
			Input:            []string{"text", "image"},
			Cost:             ai.ModelCost{Input: 1.75, Output: 14, CacheRead: 0.175},
			ContextWindow:    400_000,
			MaxTokens:        128_000,
		},
		{
			ID:               "gpt-5.2-codex",
			Name:             "GPT-5.2 Codex",
			API:              CodexResponsesDriverName,
			Provider:         OpenAICodexProviderID,
			BaseURL:          OpenAICodexDefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: map[string]any{"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh"},
			Input:            []string{"text", "image"},
			Cost:             ai.ModelCost{Input: 1.75, Output: 14, CacheRead: 0.175},
			ContextWindow:    400_000,
			MaxTokens:        128_000,
		},
	}
	for _, ex := range extras {
		if !seen[ex.ID] {
			models = append(models, ex)
		}
	}
	return models
}

// OpenAIProvider returns the built-in "openai" Provider (supports OPENAI_API_KEY and official "Sign in with ChatGPT" OAuth).
func OpenAIProvider() ai.Provider {
	return ai.Provider{
		ID:      OpenAIProviderID,
		Name:    "OpenAI",
		BaseURL: OpenAIDefaultBaseURL,
		API:     ResponsesDriverName,
		EnvKeys: []string{"OPENAI_API_KEY"},
		Models:  OpenAIBuiltinModels(),
	}
}

// OpenAICodexProvider returns the built-in "openai-codex" Provider (supports official OpenAI Codex Browser PKCE & Device-Code OAuth).
func OpenAICodexProvider() ai.Provider {
	return ai.Provider{
		ID:      OpenAICodexProviderID,
		Name:    "OpenAI Codex",
		BaseURL: OpenAICodexDefaultBaseURL,
		API:     CodexResponsesDriverName,
		Models:  OpenAICodexModels(),
	}
}

// OpenAICodexModels returns the built-in Codex models, updated from the catalog the Codex CLI
// keeps on this machine when there is one.
func OpenAICodexModels() []ai.Model {
	live, err := modelcaps.LoadCodexCatalog()
	if err != nil {
		return OpenAICodexBuiltinModels()
	}
	return mergeCodexCatalog(OpenAICodexBuiltinModels(), live)
}

func mergeCodexCatalog(models []ai.Model, live []modelcaps.CodexModel) []ai.Model {
	index := make(map[string]int, len(models))
	for i, m := range models {
		index[m.ID] = i
	}
	for _, lm := range live {
		i, known := index[lm.Slug]
		if !known {
			if lm.Hidden {
				continue
			}
			m := ai.Model{
				ID:       lm.Slug,
				API:      CodexResponsesDriverName,
				Provider: OpenAICodexProviderID,
				BaseURL:  OpenAICodexDefaultBaseURL,
			}
			ai.FillModelDefaults(&m)
			m.Reasoning = true
			if len(m.Input) == 0 {
				m.Input = []string{"text", "image"}
			}
			i = len(models)
			index[lm.Slug] = i
			models = append(models, m)
		}
		m := &models[i]
		if m.Name == "" {
			m.Name = firstNonEmpty(lm.Name, lm.Slug)
		}
		if lm.ContextWindow > 0 {
			m.ContextWindow = lm.ContextWindow
		} else if m.ContextWindow <= 0 {
			m.ContextWindow = 272_000
		}
		if m.MaxTokens <= 0 {
			m.MaxTokens = 128_000
		}
		if lm.Vision != nil {
			m.Input = []string{"text"}
			if *lm.Vision {
				m.Input = append(m.Input, "image")
			}
		}
		if levels := ai.ThinkingLevelMapFromEfforts(lm.ReasoningLevels); levels != nil {
			m.Reasoning, m.ThinkingLevelMap = true, levels
		}
	}
	return models
}

// RegisterAll registers the "openai-completions", "openai-responses", and "openai-codex-responses"
// API drivers plus the built-in "openai" and "openai-codex" providers into r.
func RegisterAll(r *ai.Registry) {
	r.RegisterAPIDriver(New())
	r.RegisterAPIDriver(NewResponses())
	r.RegisterAPIDriver(NewCodexResponses())
	r.RegisterProvider(OpenAIProvider())
	r.RegisterProvider(OpenAICodexProvider())
}

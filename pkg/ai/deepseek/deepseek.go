// Package deepseek registers the first-party DeepSeek provider plugin on top of
// the OpenAI-compatible Chat Completions driver (matching Pi 1.7.0 + Agent Lite).
package deepseek

import (
	"pi-go/pkg/ai"
	"pi-go/pkg/ai/openai"
)

const (
	ProviderID     = "deepseek"
	DefaultBaseURL = "https://api.deepseek.com"
	DefaultModelID = "deepseek-flash"
)

func deepseekCompat(midConvoSys bool) *ai.Compat {
	c := &ai.Compat{
		SupportsStore:                               ai.BoolPtr(false),
		SupportsDeveloperRole:                       ai.BoolPtr(false),
		MaxTokensField:                              "max_tokens",
		RequiresReasoningContentOnAssistantMessages: ai.BoolPtr(true),
		ThinkingFormat:                              "deepseek",
		SupportsStrictMode:                          ai.BoolPtr(true),
	}
	if midConvoSys {
		c.SupportsMidConvoSystemMessages = ai.BoolPtr(true)
	}
	return c
}

// BuiltinModels returns DeepSeek's built-in model catalog, covering both upstream
// Pi 1.7.0 IDs (deepseek-flash, deepseek-v4-pro), Agent Lite's alias (deepseek-v4-flash),
// and standard DeepSeek API IDs (deepseek-chat, deepseek-reasoner).
func BuiltinModels() []ai.Model {
	flashThinkingMap := map[string]any{
		"minimal": nil,
		"low":     "low",
		"medium":  nil,
		"high":    "high",
		"max":     "max",
	}
	proThinkingMap := map[string]any{
		"minimal": nil,
		"low":     nil,
		"medium":  nil,
		"high":    "high",
		"max":     "max",
	}

	return []ai.Model{
		{
			ID:               "deepseek-flash",
			Name:             "DeepSeek V4.1 Flash",
			API:              openai.DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: flashThinkingMap,
			Input:            []string{"text", "image"},
			Cost:             ai.ModelCost{Input: 0.3, Output: 1.2, CacheRead: 0.006, CacheWrite: 0},
			ContextWindow:    1_000_000,
			MaxTokens:        384_000,
			Compat:           deepseekCompat(false),
		},
		{
			ID:               "deepseek-v4-flash",
			Name:             "DeepSeek V4 Flash",
			API:              openai.DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: flashThinkingMap,
			Input:            []string{"text", "image"},
			Cost:             ai.ModelCost{Input: 0.3, Output: 1.2, CacheRead: 0.006, CacheWrite: 0},
			ContextWindow:    1_000_000,
			MaxTokens:        384_000,
			Compat:           deepseekCompat(false),
		},
		{
			ID:               "deepseek-v4-pro",
			Name:             "DeepSeek V4 Pro",
			API:              openai.DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: proThinkingMap,
			Input:            []string{"text"},
			Cost:             ai.ModelCost{Input: 1.32, Output: 3.96, CacheRead: 0.044, CacheWrite: 0},
			ContextWindow:    1_000_000,
			MaxTokens:        384_000,
			Compat:           deepseekCompat(true),
		},
		{
			ID:            "deepseek-chat",
			Name:          "DeepSeek Chat",
			API:           openai.DriverName,
			Provider:      ProviderID,
			BaseURL:       DefaultBaseURL,
			Reasoning:     true,
			Input:         []string{"text"},
			Cost:          ai.ModelCost{Input: 0.27, Output: 1.10, CacheRead: 0.07, CacheWrite: 0},
			ContextWindow: 128_000,
			MaxTokens:     64_000,
			Compat:        deepseekCompat(false),
		},
		{
			ID:            "deepseek-reasoner",
			Name:          "DeepSeek Reasoner",
			API:           openai.DriverName,
			Provider:      ProviderID,
			BaseURL:       DefaultBaseURL,
			Reasoning:     true,
			Input:         []string{"text"},
			Cost:          ai.ModelCost{Input: 0.55, Output: 2.19, CacheRead: 0.14, CacheWrite: 0},
			ContextWindow: 128_000,
			MaxTokens:     64_000,
			Compat:        deepseekCompat(false),
		},
	}
}

// Provider returns the DeepSeek ai.Provider plugin definition.
func Provider() ai.Provider {
	return ai.Provider{
		ID:      ProviderID,
		Name:    "DeepSeek",
		BaseURL: DefaultBaseURL,
		API:     openai.DriverName,
		EnvKeys: []string{"DEEPSEEK_API_KEY"},
		Models:  BuiltinModels(),
	}
}

// Register installs the OpenAI-compatible SSE driver and the DeepSeek provider into r.
func Register(r *ai.Registry) {
	r.RegisterAPIDriver(openai.New())
	r.RegisterProvider(Provider())
}

// NewDefaultRegistry returns a fresh Registry preloaded with openai-completions + deepseek.
func NewDefaultRegistry() *ai.Registry {
	r := ai.NewRegistry()
	Register(r)
	return r
}

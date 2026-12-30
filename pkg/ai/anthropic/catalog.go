package anthropic

import (
	"pi-go/pkg/ai"
)

const (
	// KimiCodingProviderID is the Kimi Coding Plan, which speaks the Messages API.
	KimiCodingProviderID = "kimi-coding"
	// KimiCodingBaseURL is the Kimi Coding Plan endpoint.
	KimiCodingBaseURL = "https://api.kimi.com/coding/v1"
)

// Provider returns the Claude API provider. It uses API keys only.
func Provider() ai.Provider {
	p := ai.Provider{
		ID:      ai.ProviderAnthropic,
		Name:    "Anthropic",
		BaseURL: DefaultBaseURL,
		API:     DriverName,
		EnvKeys: []string{"ANTHROPIC_API_KEY"},
	}
	for _, m := range [][2]string{
		{"claude-opus-5-6", "Claude Opus 5.6"},
		{"claude-sonnet-5-6", "Claude Sonnet 5.6"},
		{"claude-haiku-5-5", "Claude Haiku 5.5"},
		{"claude-fable-5-2", "Claude Fable 5.2"},
		{"claude-opus-5-5", "Claude Opus 5.5"},
		{"claude-sonnet-5-5", "Claude Sonnet 5.5"},
		{"claude-opus-4-8", "Claude Opus 4.8"},
		{"claude-sonnet-4-6", "Claude Sonnet 4.6"},
		{"claude-haiku-4-5", "Claude Haiku 4.5"},
	} {
		model := ai.DescribeModel(m[0], m[1])
		if rulesFor(m[0]).off == offNever {
			if model.ThinkingLevelMap == nil {
				model.ThinkingLevelMap = map[string]any{}
			}
			model.ThinkingLevelMap["off"] = nil // these models always think
		}
		p.Models = append(p.Models, model)
	}
	return p
}

// KimiCodingProvider returns the Kimi Coding Plan provider.
func KimiCodingProvider() ai.Provider {
	return ai.Provider{
		ID:      KimiCodingProviderID,
		Name:    "Kimi Coding Plan",
		BaseURL: KimiCodingBaseURL,
		API:     DriverName,
		EnvKeys: []string{"KIMI_API_KEY", "KIMI_CODING_API_KEY"},
		Models: []ai.Model{{
			// A stable alias that Kimi points at its current coding model.
			ID: "kimi-for-coding", Name: "Kimi for Coding",
			Reasoning: true, Input: []string{"text", "image"},
			ContextWindow: 262_144, MaxTokens: 32_768,
		}},
	}
}

// ClaudeSubscriptionProvider returns the Claude Pro/Max OAuth subscription provider.
func ClaudeSubscriptionProvider() ai.Provider {
	base := Provider()
	p := ai.Provider{
		ID:      ai.ProviderClaudeSubscription,
		Name:    "Claude Subscription",
		BaseURL: DefaultBaseURL,
		API:     DriverName,
		Models:  make([]ai.Model, len(base.Models)),
	}
	for i, m := range base.Models {
		m.Provider = ai.ProviderClaudeSubscription
		p.Models[i] = m
	}
	return p
}

// Register installs the Messages API driver with the Anthropic, Claude Subscription, and Kimi Coding Plan providers.
func Register(r *ai.Registry) {
	r.RegisterAPIDriver(New())
	r.RegisterProvider(Provider())
	r.RegisterProvider(ClaudeSubscriptionProvider())
	r.RegisterProvider(KimiCodingProvider())
}

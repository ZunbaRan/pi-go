package ai

import (
	"slices"

	"pi-go/pkg/ai/modelcaps"
)

const (
	defaultContextWindow = 128_000
	defaultMaxTokens     = 16_384
)

// FillModelDefaults fills m's unset capabilities from what is known about its ID, leaving
// anything already set alone. A false Reasoning counts as unset. It reports whether the ID was
// recognized.
func FillModelDefaults(m *Model) bool {
	caps, ok := modelcaps.Lookup(m.ID)
	if !ok {
		return false
	}
	if len(m.Input) == 0 {
		m.Input = []string{"text"}
		if caps.Vision {
			m.Input = append(m.Input, "image")
		}
	}
	if m.ContextWindow <= 0 {
		m.ContextWindow = caps.ContextWindow
	}
	if m.MaxTokens <= 0 {
		m.MaxTokens = caps.MaxTokens
	}
	if !m.Reasoning && caps.Reasoning {
		m.Reasoning = true
		if len(m.ThinkingLevelMap) == 0 {
			m.ThinkingLevelMap = ThinkingLevelMapFromEfforts(caps.Efforts)
		}
	}
	if caps.HasCost && m.Cost.Input == 0 && m.Cost.Output == 0 && m.Cost.CacheRead == 0 && m.Cost.CacheWrite == 0 && len(m.Cost.Tiers) == 0 {
		m.Cost = ModelCost{
			Input: caps.Cost.Input, Output: caps.Cost.Output,
			CacheRead: caps.Cost.CacheRead, CacheWrite: caps.Cost.CacheWrite,
		}
		for _, t := range caps.Tiers {
			m.Cost.Tiers = append(m.Cost.Tiers, ModelCostTier{
				InputTokensAbove: t.InputTokensAbove,
				Input:            t.Input, Output: t.Output,
				CacheRead: t.CacheRead, CacheWrite: t.CacheWrite,
			})
		}
	}
	return true
}

// DescribeModel returns a model with everything known about its ID filled in and conservative
// limits for what is not.
func DescribeModel(id, name string) Model {
	m := Model{ID: id, Name: name}
	FillModelDefaults(&m)
	if m.Name == "" {
		m.Name = id
	}
	if len(m.Input) == 0 {
		m.Input = []string{"text"}
	}
	if m.ContextWindow <= 0 {
		m.ContextWindow = defaultContextWindow
	}
	if m.MaxTokens <= 0 {
		m.MaxTokens = min(defaultMaxTokens, m.ContextWindow)
	}
	return m
}

// ThinkingLevelMapFromEfforts maps pi's thinking levels to the effort values a model accepts,
// marking the levels it lacks as unsupported. It returns nil when efforts is empty.
func ThinkingLevelMapFromEfforts(efforts []string) map[string]any {
	if len(efforts) == 0 {
		return nil
	}
	out := make(map[string]any, len(AllThinkingLevels))
	for _, level := range AllThinkingLevels {
		name := string(level)
		switch {
		case level == ThinkingOff:
			if slices.Contains(efforts, "none") {
				out[name] = "none"
			}
		case slices.Contains(efforts, name):
			out[name] = name
		case level == ThinkingMinimal && slices.Contains(efforts, "low"):
			out[name] = "low"
		default:
			out[name] = nil
		}
	}
	return out
}

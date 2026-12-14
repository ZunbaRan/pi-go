package acp

import (
	"regexp"
	"strings"

	"pi-go/pkg/ai"
)

const (
	// ProviderID is the canonical built-in provider ID for official Antigravity ACP.
	ProviderID = "antigravity"
	// DriverName is the canonical API driver ID for stdio Agent Client Protocol v1.
	DriverName = "antigravity-acp"
	// DefaultBaseURL marks the local subprocess ACP transport.
	DefaultBaseURL = "acp://agy"
)

// ACPConfigOption represents a `configOptions` entry returned by `session/new` or `session/set_config_option`.
type ACPConfigOption struct {
	ID           string `json:"id"`
	Name         string `json:"name"`
	Category     string `json:"category"`
	Type         string `json:"type"`
	CurrentValue string `json:"currentValue"`
	Options      []struct {
		Value       string `json:"value"`
		Name        string `json:"name"`
		Description string `json:"description"`
	} `json:"options"`
}

// SessionNewReply represents the JSON-RPC result of `session/new` or `session/load`.
type SessionNewReply struct {
	SessionID string `json:"sessionId"`
	Models    *struct {
		CurrentModelID  string `json:"currentModelId"`
		AvailableModels []struct {
			ModelID string `json:"modelId"`
			Name    string `json:"name"`
		} `json:"availableModels"`
	} `json:"models,omitempty"`
	Modes *struct {
		CurrentModeID  string `json:"currentModeId"`
		AvailableModes []struct {
			ID          string `json:"id"`
			Name        string `json:"name"`
			Description string `json:"description"`
		} `json:"availableModes"`
	} `json:"modes,omitempty"`
	ConfigOptions []ACPConfigOption `json:"configOptions,omitempty"`
}

// ACPUsageWire matches the `usage` object returned by `session/prompt` in `agy acp`.
type ACPUsageWire struct {
	InputTokens       int `json:"inputTokens"`
	OutputTokens      int `json:"outputTokens"`
	CachedReadTokens  int `json:"cachedReadTokens"`
	CachedWriteTokens int `json:"cachedWriteTokens"`
	ThoughtTokens     int `json:"thoughtTokens"`
	TotalTokens       int `json:"totalTokens"`
}

// ParseACPUsage converts an ACP promptResult usage payload into ai.Usage, handling both
// Antigravity's separate `cachedReadTokens` accounting (`totalTokens == input + cachedRead + output`)
// and folded-cache ACP implementations (matching DS-Bot acp.js `usageOf`).
func ParseACPUsage(raw *ACPUsageWire, model ai.Model) ai.Usage {
	if raw == nil {
		return ai.Usage{}
	}
	read := raw.CachedReadTokens
	write := raw.CachedWriteTokens
	in := raw.InputTokens
	out := raw.OutputTokens

	separate := raw.TotalTokens > 0 && (read+write) > 0 && raw.TotalTokens >= (in+read+write+out)
	netInput := in
	if !separate && (read+write) <= in {
		netInput = in - read - write
	}
	if netInput < 0 {
		netInput = 0
	}
	total := raw.TotalTokens
	if total <= 0 {
		total = netInput + read + write + out + raw.ThoughtTokens
	}
	u := ai.Usage{
		Input:       netInput,
		Output:      out,
		CacheRead:   read,
		CacheWrite:  write,
		Reasoning:   raw.ThoughtTokens,
		TotalTokens: total,
	}
	ai.CalculateCost(model, &u)
	return u
}

var knownTierSuffixes = []string{"low", "medium", "high", "xhigh", "max", "minimal"}

var parenTierSuffixRe = regexp.MustCompile(`\s*\((?:Low|Medium|High|XHigh|Extra|Max|Minimal)\)\s*$`)

func splitModelTierSuffix(modelID string) (base, tier string, ok bool) {
	idx := strings.LastIndexByte(modelID, '-')
	if idx <= 0 || idx >= len(modelID)-1 {
		return "", "", false
	}
	candTier := strings.ToLower(modelID[idx+1:])
	for _, kt := range knownTierSuffixes {
		if candTier == kt {
			return modelID[:idx], candTier, true
		}
	}
	return "", "", false
}

func configOptionByCategory(opts []ACPConfigOption, category string) *ACPConfigOption {
	for i := range opts {
		key := opts[i].Category
		if key == "" {
			key = opts[i].ID
		}
		if key == category {
			return &opts[i]
		}
	}
	return nil
}

// CollapseSessionModels extracts canonical ai.Model entries from a `session/new` reply,
// collapsing tiered variant IDs (`gemini-4-carbon-low/medium/high`) onto their base `configOptions`
// model ID (`gemini-4-carbon`) with an accurate `ThinkingLevelMap` while preserving standalone
// single-tier models like `gpt-oss-120b-medium` (matching DS-Bot's Antigravity catalog collapse).
func CollapseSessionModels(reply SessionNewReply) []ai.Model {
	baseOrder := make([]string, 0)
	baseNames := make(map[string]string)
	isConfigBase := make(map[string]bool)

	if modelOpt := configOptionByCategory(reply.ConfigOptions, "model"); modelOpt != nil {
		for _, opt := range modelOpt.Options {
			id := strings.TrimSpace(opt.Value)
			if id == "" {
				continue
			}
			if !isConfigBase[id] {
				isConfigBase[id] = true
				baseOrder = append(baseOrder, id)
			}
			if opt.Name != "" {
				baseNames[id] = opt.Name
			}
		}
	}

	tiersByBase := make(map[string][]string)
	variantCount := make(map[string]int)
	var rawAvail []struct {
		id   string
		name string
	}
	if reply.Models != nil {
		for _, am := range reply.Models.AvailableModels {
			id := strings.TrimSpace(am.ModelID)
			if id == "" {
				continue
			}
			rawAvail = append(rawAvail, struct {
				id   string
				name string
			}{id: id, name: am.Name})
			if base, tier, ok := splitModelTierSuffix(id); ok {
				variantCount[base]++
				tiersByBase[base] = appendUniqueStr(tiersByBase[base], tier)
			}
		}
	}

	// Any base family with >= 2 tiered variants (when configOptions was absent) is also a base model.
	if len(baseOrder) == 0 {
		for _, av := range rawAvail {
			if base, _, ok := splitModelTierSuffix(av.id); ok && variantCount[base] >= 2 {
				if !isConfigBase[base] {
					isConfigBase[base] = true
					baseOrder = append(baseOrder, base)
					baseNames[base] = strings.TrimSpace(parenTierSuffixRe.ReplaceAllString(av.name, ""))
				}
			} else if !isConfigBase[av.id] {
				isConfigBase[av.id] = true
				baseOrder = append(baseOrder, av.id)
				baseNames[av.id] = av.name
			}
		}
	} else {
		// Append any standalone models from availableModels that weren't consumed by a config base.
		for _, av := range rawAvail {
			if isConfigBase[av.id] {
				continue
			}
			if base, _, ok := splitModelTierSuffix(av.id); ok && isConfigBase[base] {
				continue
			}
			isConfigBase[av.id] = true
			baseOrder = append(baseOrder, av.id)
			baseNames[av.id] = av.name
		}
	}

	// Active model's thought_level config option provides authoritative tiers for currentValue too.
	activeModel := ""
	if mOpt := configOptionByCategory(reply.ConfigOptions, "model"); mOpt != nil {
		activeModel = strings.TrimSpace(mOpt.CurrentValue)
	}
	if tOpt := configOptionByCategory(reply.ConfigOptions, "thought_level"); tOpt != nil && activeModel != "" {
		for _, o := range tOpt.Options {
			if v := strings.ToLower(strings.TrimSpace(o.Value)); v != "" {
				tiersByBase[activeModel] = appendUniqueStr(tiersByBase[activeModel], v)
			}
		}
	}

	out := make([]ai.Model, 0, len(baseOrder))
	for _, id := range baseOrder {
		name := strings.TrimSpace(baseNames[id])
		if name == "" {
			name = id
		}
		tiers := tiersByBase[id]
		// If the model ID itself is in configOptions (e.g. gpt-oss-120b-medium), ignore self-split unless >=2 variants exist.
		if _, _, hasSuffix := splitModelTierSuffix(id); hasSuffix && len(tiers) == 0 {
			tiers = nil
		}
		var tMap map[string]any
		reasoning := len(tiers) > 0
		if reasoning {
			tMap = buildACPThinkingMap(tiers)
		}
		ctxWin := 1_048_576
		maxTok := 65_536
		if strings.HasPrefix(id, "claude-") {
			ctxWin = 200_000
			maxTok = 64_000
		} else if strings.HasPrefix(id, "gpt-oss-") {
			ctxWin = 128_000
			maxTok = 32_768
		}
		inputs := []string{"text", "image"}
		if strings.HasPrefix(id, "gpt-oss-") {
			inputs = []string{"text"}
		}
		out = append(out, ai.Model{
			ID:               id,
			Name:             name,
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        reasoning,
			ThinkingLevelMap: tMap,
			Input:            inputs,
			ContextWindow:    ctxWin,
			MaxTokens:        maxTok,
		})
	}
	return out
}

func buildACPThinkingMap(tiers []string) map[string]any {
	allowed := make(map[string]bool, len(tiers))
	for _, t := range tiers {
		allowed[strings.ToLower(t)] = true
	}
	m := map[string]any{
		"off": nil,
	}
	for _, lvl := range []string{"minimal", "low", "medium", "high", "xhigh", "max"} {
		if allowed[lvl] {
			m[lvl] = lvl
		} else if lvl == "minimal" && allowed["low"] {
			m[lvl] = "low"
		} else {
			m[lvl] = nil
		}
	}
	return m
}

func appendUniqueStr(slice []string, val string) []string {
	for _, existing := range slice {
		if existing == val {
			return slice
		}
	}
	return append(slice, val)
}

// BuiltinModels returns the default Antigravity ACP model catalog available prior to live probing
// (matching Antigravity ACP 1.5.9–1.5.17 base models).
func BuiltinModels() []ai.Model {
	stdTiers := buildACPThinkingMap([]string{"low", "medium", "high"})
	xhighTiers := buildACPThinkingMap([]string{"low", "medium", "high", "xhigh"})

	return []ai.Model{
		{
			ID:               "gemini-4-carbon",
			Name:             "Gemini 4 Carbon",
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: stdTiers,
			Input:            []string{"text", "image"},
			ContextWindow:    1_048_576,
			MaxTokens:        65_536,
		},
		{
			ID:               "gemini-4-neon",
			Name:             "Gemini 4 Neon",
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: xhighTiers,
			Input:            []string{"text", "image"},
			ContextWindow:    1_048_576,
			MaxTokens:        65_536,
		},
		{
			ID:               "gemini-4-argon",
			Name:             "Gemini 4 Argon",
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: stdTiers,
			Input:            []string{"text", "image"},
			ContextWindow:    1_048_576,
			MaxTokens:        65_536,
		},
		{
			ID:               "gemini-4-hydrogen",
			Name:             "Gemini 4 Hydrogen",
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: xhighTiers,
			Input:            []string{"text", "image"},
			ContextWindow:    1_048_576,
			MaxTokens:        65_536,
		},
		{
			ID:               "gemini-3.8-flash",
			Name:             "Gemini 3.8 Flash",
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: stdTiers,
			Input:            []string{"text", "image"},
			ContextWindow:    1_048_576,
			MaxTokens:        65_536,
		},
		{
			ID:            "gemini-pro-orchestrator",
			Name:          "Orchestrator (Carbon)",
			API:           DriverName,
			Provider:      ProviderID,
			BaseURL:       DefaultBaseURL,
			Reasoning:     false,
			Input:         []string{"text", "image"},
			ContextWindow: 1_048_576,
			MaxTokens:     65_536,
		},
		{
			ID:               "claude-opus-5-5",
			Name:             "Claude Opus 5.5",
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: stdTiers,
			Input:            []string{"text", "image"},
			ContextWindow:    200_000,
			MaxTokens:        64_000,
		},
		{
			ID:               "claude-sonnet-5-5",
			Name:             "Claude Sonnet 5.5",
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: stdTiers,
			Input:            []string{"text", "image"},
			ContextWindow:    200_000,
			MaxTokens:        64_000,
		},
		{
			ID:            "gpt-oss-120b-medium",
			Name:          "GPT-OSS 120B (Medium)",
			API:           DriverName,
			Provider:      ProviderID,
			BaseURL:       DefaultBaseURL,
			Reasoning:     false,
			Input:         []string{"text"},
			ContextWindow: 128_000,
			MaxTokens:     32_768,
		},
		{
			ID:               "default",
			Name:             "Antigravity Default",
			API:              DriverName,
			Provider:         ProviderID,
			BaseURL:          DefaultBaseURL,
			Reasoning:        true,
			ThinkingLevelMap: stdTiers,
			Input:            []string{"text", "image"},
			ContextWindow:    1_048_576,
			MaxTokens:        65_536,
		},
	}
}

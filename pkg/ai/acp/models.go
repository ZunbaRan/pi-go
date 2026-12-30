package acp

import (
	"encoding/json"
	"math"
	"regexp"
	"strconv"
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

// ACPConfigChoice is one selectable value of a config option.
type ACPConfigChoice struct {
	Value       string `json:"value"`
	Name        string `json:"name"`
	Description string `json:"description"`
}

// ACPConfigOption represents a `configOptions` entry returned by `session/new` or `session/set_config_option`.
//
// CurrentValue is decoded as whatever JSON the agent sent: a select option
// carries a string, a boolean option true/false, and an agent is free to send
// a number or a structured value. Use CurrentString for the text form.
type ACPConfigOption struct {
	ID           string            `json:"id"`
	Name         string            `json:"name"`
	Category     string            `json:"category"`
	Type         string            `json:"type"`
	CurrentValue any               `json:"currentValue"`
	Options      []ACPConfigChoice `json:"options"`
}

// configValueString renders a config value as text: a string as is, a
// boolean or number in its JSON form, anything else as compact JSON.
func configValueString(v any) string {
	switch tv := v.(type) {
	case nil:
		return ""
	case string:
		return tv
	case bool:
		if tv {
			return "true"
		}
		return "false"
	case float64:
		return strconv.FormatFloat(tv, 'f', -1, 64)
	case json.Number:
		return tv.String()
	}
	b, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return string(b)
}

// CurrentString returns CurrentValue as text ("" when unset).
func (o ACPConfigOption) CurrentString() string {
	return strings.TrimSpace(configValueString(o.CurrentValue))
}

// UnmarshalJSON decodes a config option leniently: a non-string
// currentValue or option value, and grouped options
// (`{"group": ..., "options": [...]}`), never fail the whole reply.
func (o *ACPConfigOption) UnmarshalJSON(data []byte) error {
	var w struct {
		ID           any               `json:"id"`
		Name         any               `json:"name"`
		Category     any               `json:"category"`
		Type         any               `json:"type"`
		CurrentValue any               `json:"currentValue"`
		Options      []json.RawMessage `json:"options"`
	}
	if err := json.Unmarshal(data, &w); err != nil {
		return err
	}
	*o = ACPConfigOption{
		ID:           configValueString(w.ID),
		Name:         configValueString(w.Name),
		Category:     configValueString(w.Category),
		Type:         configValueString(w.Type),
		CurrentValue: w.CurrentValue,
	}
	var add func(raw json.RawMessage, depth int)
	add = func(raw json.RawMessage, depth int) {
		var c struct {
			Value       any               `json:"value"`
			Name        any               `json:"name"`
			Description any               `json:"description"`
			Options     []json.RawMessage `json:"options"`
		}
		if json.Unmarshal(raw, &c) != nil {
			// A bare value ("high") is a choice of its own.
			var bare any
			if json.Unmarshal(raw, &bare) == nil && bare != nil {
				o.Options = append(o.Options, ACPConfigChoice{Value: configValueString(bare)})
			}
			return
		}
		if len(c.Options) > 0 && depth < 4 {
			for _, sub := range c.Options {
				add(sub, depth+1)
			}
			return
		}
		if c.Value == nil {
			return
		}
		o.Options = append(o.Options, ACPConfigChoice{
			Value:       configValueString(c.Value),
			Name:        configValueString(c.Name),
			Description: configValueString(c.Description),
		})
	}
	for _, raw := range w.Options {
		add(raw, 0)
	}
	return nil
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

// implausibleContextWindow bounds a context window an agent reports.
const implausibleContextWindow = 16_000_000

// ContextUsage is an ACP `usage_update`: the tokens in the agent's context
// right now (Used) and the size of the model's context window (Size). Either
// is 0 when the agent did not report it.
type ContextUsage struct {
	Used int
	Size int
}

func jsonCount(v any) (int, bool) {
	switch tv := v.(type) {
	case float64:
		if math.IsNaN(tv) || math.IsInf(tv, 0) || tv < 0 || tv > 1e15 {
			return 0, false
		}
		return int(math.Floor(tv)), true
	case string:
		f, err := strconv.ParseFloat(strings.ReplaceAll(strings.TrimSpace(tv), "_", ""), 64)
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f < 0 || f > 1e15 {
			return 0, false
		}
		return int(math.Floor(f)), true
	}
	return 0, false
}

// ParseUsageUpdate reads the `update` object of a `session/update`
// notification whose sessionUpdate is "usage_update". ok is false for any
// other update. A window outside [1000, 16M] is ignored as implausible.
func ParseUsageUpdate(update map[string]any) (ContextUsage, bool) {
	if update == nil {
		return ContextUsage{}, false
	}
	if kind, _ := update["sessionUpdate"].(string); kind != "usage_update" {
		return ContextUsage{}, false
	}
	var cu ContextUsage
	if used, ok := jsonCount(update["used"]); ok {
		cu.Used = used
	}
	if size, ok := jsonCount(update["size"]); ok && size >= 1000 && size <= implausibleContextWindow {
		cu.Size = size
	}
	return cu, true
}

// ApplyContextUsed measures a turn's usage against the context the agent
// says it holds. A PromptResponse's usage covers the whole turn: agy adds up
// the input of every request, so a turn of a dozen tool calls can report more
// input tokens than the window is wide. The agent's latest `used` is what the
// context really holds; a larger sum is scaled down to it, keeping the cache
// split. A turn that reported no input at all takes `used` as its input.
// (Adapted from Alma's withContextUsed, MIT, Copyright (c) 2025-2026 yetone.)
func ApplyContextUsed(u ai.Usage, used int, model ai.Model) ai.Usage {
	if used <= 0 {
		return u
	}
	totalIn := u.Input + u.CacheRead + u.CacheWrite
	switch {
	case totalIn == 0:
		u.Input = used
	case totalIn <= used:
		return u
	default:
		f := float64(used) / float64(totalIn)
		read := int(math.Round(float64(u.CacheRead) * f))
		write := int(math.Round(float64(u.CacheWrite) * f))
		noCache := used - read - write
		if noCache < 0 {
			noCache = 0
		}
		u.Input, u.CacheRead, u.CacheWrite = noCache, read, write
	}
	u.TotalTokens = u.Input + u.CacheRead + u.CacheWrite + u.Output
	ai.CalculateCost(model, &u)
	return u
}

// MapStopReason maps an ACP PromptResponse stopReason onto ai.StopReason.
// errMessage is non-empty when the turn must be reported as a failure.
//
//   - end_turn                 -> stop
//   - max_tokens / length      -> length
//   - max_turn_requests        -> length (the agent hit its per-turn request cap)
//   - refusal                  -> error (the agent declined; it also drops the turn from its context)
//   - cancelled                -> aborted
//
// The raw reason is always kept on the message (RawStopReason), so a turn
// that ended on a limit or a refusal says so.
func MapStopReason(raw string) (reason ai.StopReason, errMessage string) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "end_turn", "stop":
		return ai.StopComplete, ""
	case "max_tokens", "length":
		return ai.StopLength, ""
	case "max_turn_requests":
		return ai.StopLength, ""
	case "refusal":
		return ai.StopError, "Antigravity declined to continue this turn (stop reason: refusal)"
	case "cancelled", "canceled":
		return ai.StopAborted, ""
	default:
		return ai.StopComplete, ""
	}
}

// MergeDiscoveredModels folds a live model catalog into an existing one.
// For a model both lists have, the existing entry keeps what a host may have
// set (name, label, rank, cost, headers, compat) and takes what only the
// agent knows: whether the model reasons, its thinking tiers, its inputs and
// its context window. Discovered models that are new are appended.
func MergeDiscoveredModels(existing, discovered []ai.Model) []ai.Model {
	out := make([]ai.Model, 0, len(existing)+len(discovered))
	found := make(map[string]ai.Model, len(discovered))
	for _, m := range discovered {
		found[m.ID] = m
	}
	seen := make(map[string]bool, len(existing)+len(discovered))
	for _, m := range existing {
		seen[m.ID] = true
		if d, ok := found[m.ID]; ok {
			m.Reasoning = d.Reasoning
			m.ThinkingLevelMap = d.ThinkingLevelMap
			if len(d.Input) > 0 {
				m.Input = append([]string(nil), d.Input...)
			}
			if d.ContextWindow > 0 {
				m.ContextWindow = d.ContextWindow
			}
			if d.MaxTokens > 0 {
				m.MaxTokens = d.MaxTokens
			}
			if m.Name == "" {
				m.Name = d.Name
			}
		}
		out = append(out, m)
	}
	for _, m := range discovered {
		if !seen[m.ID] {
			seen[m.ID] = true
			out = append(out, m)
		}
	}
	return out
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
	return CollapseSessionModelsWithTiers(reply, nil)
}

// CollapseSessionModelsWithTiers is CollapseSessionModels enriched with per-model
// `thought_level` tiers probed via `session/set_config_option` on a throwaway
// discovery session (Alma G442 probeDiscoveredModelCaps parity).
func CollapseSessionModelsWithTiers(reply SessionNewReply, probedTiers map[string][]string) []ai.Model {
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
		activeModel = mOpt.CurrentString()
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
		if probed, wasProbed := probedTiers[id]; wasProbed {
			tiers = probed
		} else if _, _, hasSuffix := splitModelTierSuffix(id); hasSuffix && len(tiers) == 0 {
			// If the model ID itself is in configOptions (e.g. gpt-oss-120b-medium), ignore self-split unless >=2 variants exist.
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
			ID:               "gemini-helium",
			Name:             "Gemini Helium",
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
			ID:            "gemini-pro-orchestrator-neon",
			Name:          "Orchestrator (Neon)",
			API:           DriverName,
			Provider:      ProviderID,
			BaseURL:       DefaultBaseURL,
			Reasoning:     false,
			Input:         []string{"text", "image"},
			ContextWindow: 1_048_576,
			MaxTokens:     65_536,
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

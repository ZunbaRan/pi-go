package subagent

import (
	"pi-go/pkg/ai"
	"pi-go/pkg/session"
)

// NoiseFloorTokens matches Pi 1.9.0 core/cache-stats.ts NOISE_FLOOR_TOKENS (1024),
// ignoring minor provider block-alignment remainders (e.g. DeepSeek 64-token / Anthropic breakpoint granularity).
const NoiseFloorTokens = 1024

// CacheMetrics captures the four standard KV-Cache evaluation metrics used across Pi 1.9.0 and modern agent harnesses.
type CacheMetrics struct {
	Requests              int     `json:"requests"`
	InputTokens           int     `json:"inputTokens"`
	OutputTokens          int     `json:"outputTokens"`
	CacheReadTokens       int     `json:"cacheReadTokens"`
	CacheWriteTokens      int     `json:"cacheWriteTokens"`
	PromptTokens          int     `json:"promptTokens"`
	TotalTokens           int     `json:"totalTokens"`
	Cost                  float64 `json:"cost"`
	LatestHitRate         float64 `json:"latestHitRate"`         // Pi TUI footer `CH`: latest request cacheRead / latestPromptTokens (%)
	CumulativeHitRate     float64 `json:"cumulativeHitRate"`     // Pi `/session`: sum(cacheRead) / sum(promptTokens) (%)
	WarmCumulativeHitRate float64 `json:"warmCumulativeHitRate"` // Post-Turn-1 hit rate excluding cold prefill (%)
	PrefixRetentionRate   float64 `json:"prefixRetentionRate"`   // 1 - avoidableMissedTokens / eligibleInheritedTokens (%)
	AvoidableMissedTokens int     `json:"avoidableMissedTokens"` // Pi 1.9.0 computeCacheWaste missedTokens (>1024 floor)
	AvoidableMissCount    int     `json:"avoidableMissCount"`
}

// ComputeCacheMetrics evaluates KV-Cache performance across a slice of session entries,
// implementing Pi 1.9.0's footer `latestCacheHitRate`, `/session` cumulative hit rate,
// warm-turn hit rate, and `core/cache-stats.ts` avoidable miss detection.
func ComputeCacheMetrics(entries []session.Entry) CacheMetrics {
	var m CacheMetrics
	type prevReq struct {
		promptTokens  int
		modelKey      string
		reportedCache bool
	}
	var prev *prevReq
	warmPromptTokens := 0
	warmCacheRead := 0
	eligibleInherited := 0

	recordAssistant := func(provider, model string, u *ai.Usage) {
		if u == nil {
			return
		}
		promptTok := u.Input + u.CacheRead + u.CacheWrite
		m.Requests++
		m.InputTokens += u.Input
		m.OutputTokens += u.Output
		m.CacheReadTokens += u.CacheRead
		m.CacheWriteTokens += u.CacheWrite
		m.PromptTokens += promptTok
		tot := u.TotalTokens
		if tot <= 0 {
			tot = promptTok + u.Output
		}
		m.TotalTokens += tot
		m.Cost += u.Cost.Total

		if promptTok > 0 {
			m.LatestHitRate = float64(u.CacheRead) * 100.0 / float64(promptTok)
		}

		if prev != nil && promptTok > 0 {
			warmPromptTokens += promptTok
			warmCacheRead += u.CacheRead
			inherited := min(prev.promptTokens, promptTok)
			eligibleInherited += inherited
			if u.CacheRead+u.CacheWrite > 0 || prev.reportedCache {
				missed := inherited - u.CacheRead
				if missed > NoiseFloorTokens {
					m.AvoidableMissedTokens += missed
					m.AvoidableMissCount++
				}
			}
		}

		if promptTok > 0 {
			rep := u.CacheRead+u.CacheWrite > 0
			if prev != nil && prev.reportedCache {
				rep = true
			}
			prev = &prevReq{
				promptTokens:  promptTok,
				modelKey:      provider + "/" + model,
				reportedCache: rep,
			}
		}
	}

	for _, e := range entries {
		switch e.Type {
		case session.EntryTypeCompaction, session.EntryTypeBranchSummary:
			if e.Usage != nil {
				p := e.Usage.Input + e.Usage.CacheRead + e.Usage.CacheWrite
				m.InputTokens += e.Usage.Input
				m.OutputTokens += e.Usage.Output
				m.CacheReadTokens += e.Usage.CacheRead
				m.CacheWriteTokens += e.Usage.CacheWrite
				m.PromptTokens += p
				m.TotalTokens += p + e.Usage.Output
				m.Cost += e.Usage.Cost.Total
			}
			// Legitimate context rewrite resets miss baseline (matching Pi 1.9.0 cache-stats.ts)
			prev = nil

		case session.EntryTypeUsage:
			if e.Usage == nil {
				continue
			}
			p := e.Usage.Input + e.Usage.CacheRead + e.Usage.CacheWrite
			m.InputTokens += e.Usage.Input
			m.OutputTokens += e.Usage.Output
			m.CacheReadTokens += e.Usage.CacheRead
			m.CacheWriteTokens += e.Usage.CacheWrite
			m.PromptTokens += p
			m.TotalTokens += p + e.Usage.Output
			m.Cost += e.Usage.Cost.Total
			if e.Kind == "cache_warm" && p > 0 {
				prev = &prevReq{
					promptTokens:  p,
					modelKey:      e.Provider + "/" + e.Model,
					reportedCache: true,
				}
			}

		case session.EntryTypeMessage:
			if e.Message == nil {
				continue
			}
			if e.Message.Role == ai.RoleAssistant {
				recordAssistant(e.Message.Provider, e.Message.Model, e.Message.Usage)
			} else if e.Message.Role == ai.RoleToolResult && e.Message.Usage != nil {
				u := e.Message.Usage
				p := u.Input + u.CacheRead + u.CacheWrite
				m.InputTokens += u.Input
				m.OutputTokens += u.Output
				m.CacheReadTokens += u.CacheRead
				m.CacheWriteTokens += u.CacheWrite
				m.PromptTokens += p
				m.TotalTokens += p + u.Output
				m.Cost += u.Cost.Total
			}
		}
	}

	if m.PromptTokens > 0 {
		m.CumulativeHitRate = float64(m.CacheReadTokens) * 100.0 / float64(m.PromptTokens)
	}
	if warmPromptTokens > 0 {
		m.WarmCumulativeHitRate = float64(warmCacheRead) * 100.0 / float64(warmPromptTokens)
	} else {
		m.WarmCumulativeHitRate = m.CumulativeHitRate
	}
	if eligibleInherited > 0 {
		retained := max(0, eligibleInherited-m.AvoidableMissedTokens)
		m.PrefixRetentionRate = float64(retained) * 100.0 / float64(eligibleInherited)
	} else {
		m.PrefixRetentionRate = 100.0
	}
	return m
}

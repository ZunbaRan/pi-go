package runtime

import (
	"encoding/json"
	"os"
	"path/filepath"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/compaction"
)

// UserSettings mirrors Pi's <agentDir>/settings.json and <cwd>/.pi/settings.json fields.
type UserSettings struct {
	DefaultProvider      string
	DefaultModel         string
	DefaultThinkingLevel ai.ThinkingLevel
	SteeringMode         agent.QueueMode
	FollowUpMode         agent.QueueMode
	SessionDir           string
	Compaction           compaction.Settings
	Retry                RetrySettings
}

type rawSettingsJSON struct {
	DefaultProvider      string `json:"defaultProvider"`
	DefaultModel         string `json:"defaultModel"`
	DefaultThinkingLevel string `json:"defaultThinkingLevel"`
	SteeringMode         string `json:"steeringMode"`
	FollowUpMode         string `json:"followUpMode"`
	SessionDir           string `json:"sessionDir"`
	Compaction           *struct {
		Enabled          *bool `json:"enabled"`
		ReserveTokens    *int  `json:"reserveTokens"`
		KeepRecentTokens *int  `json:"keepRecentTokens"`
	} `json:"compaction"`
	Retry *struct {
		Enabled    *bool  `json:"enabled"`
		MaxRetries *int   `json:"maxRetries"`
		BaseDelay  *int64 `json:"baseDelayMs"`
		MaxDelay   *int64 `json:"maxDelayMs"`
	} `json:"retry"`
}

// LoadUserSettings merges <agentDir>/settings.json and <cwd>/.pi/settings.json over Pi defaults.
func LoadUserSettings(agentDir, cwd string) UserSettings {
	out := UserSettings{
		SteeringMode: agent.QueueOneAtATime,
		FollowUpMode: agent.QueueOneAtATime,
		Compaction:   compaction.DefaultSettings,
		Retry:        DefaultRetrySettings,
	}

	var paths []string
	if agentDir != "" {
		paths = append(paths, filepath.Join(agentDir, "settings.json"))
	}
	if cwd != "" {
		paths = append(paths, filepath.Join(cwd, ".pi", "settings.json"))
	}

	for _, p := range paths {
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		var raw rawSettingsJSON
		if json.Unmarshal(ai.StripJSONComments(data), &raw) != nil {
			continue
		}
		if raw.DefaultProvider != "" {
			out.DefaultProvider = raw.DefaultProvider
		}
		if raw.DefaultModel != "" {
			out.DefaultModel = raw.DefaultModel
		}
		if raw.DefaultThinkingLevel != "" && ai.IsValidThinkingLevel(raw.DefaultThinkingLevel) {
			out.DefaultThinkingLevel = ai.ThinkingLevel(raw.DefaultThinkingLevel)
		}
		if raw.SteeringMode == string(agent.QueueAll) || raw.SteeringMode == string(agent.QueueOneAtATime) {
			out.SteeringMode = agent.QueueMode(raw.SteeringMode)
		}
		if raw.FollowUpMode == string(agent.QueueAll) || raw.FollowUpMode == string(agent.QueueOneAtATime) {
			out.FollowUpMode = agent.QueueMode(raw.FollowUpMode)
		}
		if raw.SessionDir != "" {
			out.SessionDir = raw.SessionDir
		}
		if c := raw.Compaction; c != nil {
			if c.Enabled != nil {
				out.Compaction.Enabled = *c.Enabled
			}
			if c.ReserveTokens != nil && *c.ReserveTokens > 0 {
				out.Compaction.ReserveTokens = *c.ReserveTokens
			}
			if c.KeepRecentTokens != nil && *c.KeepRecentTokens > 0 {
				out.Compaction.KeepRecentTokens = *c.KeepRecentTokens
			}
		}
		if r := raw.Retry; r != nil {
			if r.Enabled != nil {
				out.Retry.Enabled = *r.Enabled
			}
			if r.MaxRetries != nil && *r.MaxRetries >= 0 {
				out.Retry.MaxRetries = *r.MaxRetries
			}
			if r.BaseDelay != nil && *r.BaseDelay > 0 {
				out.Retry.BaseDelay = *r.BaseDelay
			}
			if r.MaxDelay != nil && *r.MaxDelay > 0 {
				out.Retry.MaxDelay = *r.MaxDelay
			}
		}
	}
	return out
}

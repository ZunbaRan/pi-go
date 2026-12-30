package runtime

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/codemode"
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
	AutoResizeImages     bool
	Skills               []string
	Prompts              []string
	Compaction           compaction.Settings
	Retry                RetrySettings
	CodemodeMode         string
	CodemodeInlineBudget int
}

type rawSettingsJSON struct {
	DefaultProvider      string   `json:"defaultProvider"`
	DefaultModel         string   `json:"defaultModel"`
	DefaultThinkingLevel string   `json:"defaultThinkingLevel"`
	SteeringMode         string   `json:"steeringMode"`
	FollowUpMode         string   `json:"followUpMode"`
	SessionDir           string   `json:"sessionDir"`
	Skills               []string `json:"skills"`
	Prompts              []string `json:"prompts"`
	Images               *struct {
		AutoResize *bool `json:"autoResize"`
	} `json:"images"`
	Compaction *struct {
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
	Codemode *struct {
		Mode         string `json:"mode"`
		InlineBudget *int   `json:"inlineBudget"`
	} `json:"codemode"`
}

// LoadUserSettings merges <agentDir>/settings.json and <cwd>/.pi/settings.json over Pi defaults.
func LoadUserSettings(agentDir, cwd string) UserSettings {
	out := UserSettings{
		SteeringMode:         agent.QueueOneAtATime,
		FollowUpMode:         agent.QueueOneAtATime,
		AutoResizeImages:     true,
		Compaction:           compaction.DefaultSettings,
		Retry:                DefaultRetrySettings,
		CodemodeMode:         "on",
		CodemodeInlineBudget: codemode.DefaultInlineBudget,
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
		if len(raw.Skills) > 0 {
			out.Skills = append(out.Skills, raw.Skills...)
		}
		if len(raw.Prompts) > 0 {
			out.Prompts = append(out.Prompts, raw.Prompts...)
		}
		if raw.Images != nil && raw.Images.AutoResize != nil {
			out.AutoResizeImages = *raw.Images.AutoResize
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
		if cm := raw.Codemode; cm != nil {
			if cm.Mode == "only" || cm.Mode == "on" {
				out.CodemodeMode = cm.Mode
			}
			if cm.InlineBudget != nil && *cm.InlineBudget >= 0 {
				out.CodemodeInlineBudget = *cm.InlineBudget
			}
		}
	}
	return out
}

// EnsureDefaultProvider saves defaultProvider to <agentDir>/settings.json when no defaultProvider
// is already configured there, preserving any existing settings fields.
// It returns updated=true if settings.json was written, along with the active defaultProvider value.
func EnsureDefaultProvider(agentDir, providerID string) (updated bool, activeProvider string, err error) {
	providerID = strings.TrimSpace(providerID)
	if agentDir == "" || providerID == "" {
		return false, providerID, nil
	}
	settingsPath := filepath.Join(agentDir, "settings.json")
	doc := make(map[string]any)
	data, readErr := os.ReadFile(settingsPath)
	if readErr == nil {
		cleaned := bytes.TrimSpace(ai.StripJSONComments(data))
		if len(cleaned) > 0 {
			if err := json.Unmarshal(cleaned, &doc); err != nil {
				return false, "", fmt.Errorf("parsing %s: %w", settingsPath, err)
			}
		}
	} else if !os.IsNotExist(readErr) {
		return false, "", readErr
	}

	if existing, ok := doc["defaultProvider"].(string); ok && strings.TrimSpace(existing) != "" {
		return false, strings.TrimSpace(existing), nil
	}

	doc["defaultProvider"] = providerID
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		return false, "", err
	}
	encoded, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return false, "", err
	}
	if err := os.WriteFile(settingsPath, append(encoded, '\n'), 0o600); err != nil {
		return false, "", err
	}
	return true, providerID, nil
}

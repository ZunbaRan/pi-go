package runtime

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/codemode"
	"pi-go/pkg/compaction"
	"pi-go/pkg/skills"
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

// LoadUserSettings merges <agentDir>/settings.json and <cwd>/.pi/settings.json over Pi defaults,
// returning any non-fatal read or parse warnings as diagnostics.
func LoadUserSettings(agentDir, cwd string) (UserSettings, []skills.Diagnostic) {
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

	var diags []skills.Diagnostic
	for _, p := range paths {
		data, err := os.ReadFile(p)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				diags = append(diags, skills.Diagnostic{
					Type:    "warning",
					Message: fmt.Sprintf("failed to read settings.json: %v", err),
					Path:    p,
				})
			}
			continue
		}
		var raw rawSettingsJSON
		if err := json.Unmarshal(ai.StripJSONComments(data), &raw); err != nil {
			diags = append(diags, skills.Diagnostic{
				Type:    "warning",
				Message: fmt.Sprintf("failed to parse settings.json: %v", err),
				Path:    p,
			})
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
	return out, diags
}

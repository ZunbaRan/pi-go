package modelcaps

// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// CodexModel is one model in the catalog the Codex CLI keeps on disk.
type CodexModel struct {
	Slug             string
	Name             string
	Description      string
	Fast             bool     // offers the priority ("fast") service tier
	ReasoningLevels  []string // in catalog order; nil when the catalog does not say
	DefaultReasoning string
	ContextWindow    int
	Vision           *bool // nil when the catalog does not say
	Hidden           bool  // not meant for a model picker
}

// ErrNoCodexCatalog reports that Codex has not written a usable catalog on this machine.
var ErrNoCodexCatalog = errors.New("no usable Codex model catalog")

// CodexCatalogPath returns the catalog file Codex uses: model_catalog_json from
// $CODEX_HOME/config.toml, honouring the active profile, else $CODEX_HOME/models_cache.json.
// An empty codexHome means home/.codex.
func CodexCatalogPath(codexHome, home string) string {
	codexHome = strings.TrimSpace(codexHome)
	if codexHome == "" {
		codexHome = filepath.Join(home, ".codex")
	} else {
		codexHome = expandTilde(codexHome, home)
	}
	fallback := filepath.Join(codexHome, "models_cache.json")
	custom := configuredCatalog(filepath.Join(codexHome, "config.toml"), home)
	if custom != "" {
		if _, err := os.Stat(custom); err == nil {
			return custom
		}
	}
	return fallback
}

// LoadCodexCatalog reads the current user's Codex catalog. The error wraps ErrNoCodexCatalog
// when there is none to use, in which case callers keep their built-in list.
func LoadCodexCatalog() ([]CodexModel, error) {
	home, err := os.UserHomeDir()
	codexHome := os.Getenv("CODEX_HOME")
	if err != nil && strings.TrimSpace(codexHome) == "" {
		return nil, fmt.Errorf("%w: %v", ErrNoCodexCatalog, err)
	}
	return ReadCodexCatalog(CodexCatalogPath(codexHome, home))
}

// ReadCodexCatalog reads a Codex catalog file, skipping entries it does not understand.
func ReadCodexCatalog(file string) ([]CodexModel, error) {
	raw, err := os.ReadFile(file)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrNoCodexCatalog, err)
	}
	var data struct {
		Models []json.RawMessage `json:"models"`
	}
	if err := json.Unmarshal(raw, &data); err != nil {
		return nil, fmt.Errorf("%w: %s: %v", ErrNoCodexCatalog, file, err)
	}
	var out []CodexModel
	seen := make(map[string]bool)
	for _, item := range data.Models {
		var o map[string]any
		if json.Unmarshal(item, &o) != nil {
			continue
		}
		m := CodexModel{Slug: str(o["slug"])}
		if m.Slug == "" || seen[m.Slug] {
			continue
		}
		seen[m.Slug] = true
		m.Name = str(o["display_name"])
		m.Description = str(o["description"])
		m.DefaultReasoning = str(o["default_reasoning_level"])
		if n, ok := o["context_window"].(float64); ok && n > 0 {
			m.ContextWindow = int(n)
		}
		if v := str(o["visibility"]); v != "" && v != "list" {
			m.Hidden = true
		}
		for _, t := range list(o["additional_speed_tiers"]) {
			m.Fast = m.Fast || t == "fast"
		}
		for _, t := range list(o["service_tiers"]) {
			if tier, ok := t.(map[string]any); ok && tier["id"] == "priority" {
				m.Fast = true
			}
		}
		for _, l := range list(o["supported_reasoning_levels"]) {
			if obj, ok := l.(map[string]any); ok {
				l = obj["effort"]
			}
			if s := str(l); s != "" {
				m.ReasoningLevels = append(m.ReasoningLevels, s)
			}
		}
		if mods, ok := o["input_modalities"].([]any); ok {
			vision := false
			for _, x := range mods {
				vision = vision || x == "image"
			}
			m.Vision = &vision
		}
		out = append(out, m)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%w: %s lists no models", ErrNoCodexCatalog, file)
	}
	return out, nil
}

func str(v any) string {
	s, _ := v.(string)
	return strings.TrimSpace(s)
}

func list(v any) []any {
	l, _ := v.([]any)
	return l
}

func expandTilde(p, home string) string {
	if p == "~" {
		return home
	}
	if strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		return filepath.Join(home, p[2:])
	}
	return p
}

var (
	tomlTable  = regexp.MustCompile(`^\[\s*([^\[\]]+?)\s*\]\s*(?:#.*)?$`)
	tomlString = regexp.MustCompile(`^([A-Za-z0-9_-]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|'([^']*)')\s*(?:#.*)?$`)
	tomlEscape = regexp.MustCompile(`\\(.)`)
)

// configuredCatalog returns model_catalog_json from a Codex config.toml. It reads just enough
// TOML for that: tables and single-line string values.
func configuredCatalog(configFile, home string) string {
	raw, err := os.ReadFile(configFile)
	if err != nil {
		return ""
	}
	tables := map[string]map[string]string{"": {}}
	current := tables[""]
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if m := tomlTable.FindStringSubmatch(line); m != nil {
			parts := strings.Split(m[1], ".")
			for i := range parts {
				parts[i] = strings.Trim(strings.TrimSpace(parts[i]), `"'`)
			}
			name := strings.Join(parts, ".")
			if tables[name] == nil {
				tables[name] = map[string]string{}
			}
			current = tables[name]
			continue
		}
		if strings.HasPrefix(line, "[") {
			current = map[string]string{} // array of tables, or not understood
			continue
		}
		if m := tomlString.FindStringSubmatch(line); m != nil {
			value := m[3]
			if value == "" {
				value = tomlEscape.ReplaceAllString(m[2], "$1")
			}
			current[m[1]] = value
		}
	}
	value := ""
	if profile := strings.TrimSpace(tables[""]["profile"]); profile != "" {
		value = strings.TrimSpace(tables["profiles."+profile]["model_catalog_json"])
	}
	if value == "" {
		value = strings.TrimSpace(tables[""]["model_catalog_json"])
	}
	if value == "" {
		return ""
	}
	value = expandTilde(value, home)
	if !filepath.IsAbs(value) {
		value = filepath.Join(filepath.Dir(configFile), value)
	}
	return value
}

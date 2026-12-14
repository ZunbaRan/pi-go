package oauth

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"pi-go/pkg/ai"
)

var uuidPattern = regexp.MustCompile(`^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$`)

// IsValidUUID reports whether s matches canonical 8-4-4-4-12 hex UUID syntax.
func IsValidUUID(s string) bool {
	return uuidPattern.MatchString(strings.TrimSpace(s))
}

// NewUUIDv4 generates a random RFC 4122 version-4 UUID.
func NewUUIDv4() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%s-%s-%s-%s-%s",
		hex.EncodeToString(b[0:4]),
		hex.EncodeToString(b[4:6]),
		hex.EncodeToString(b[6:8]),
		hex.EncodeToString(b[8:10]),
		hex.EncodeToString(b[10:16]),
	), nil
}

// AgentHostURI formats an installation UUID into OpenAI's required ext_agent_host_id URN.
func AgentHostURI(deviceID string) (string, error) {
	trimmed := strings.TrimSpace(deviceID)
	if !IsValidUUID(trimmed) {
		return "", fmt.Errorf("Sign in with ChatGPT requires a valid installation UUID (got %q)", deviceID)
	}
	return "urn:uuid:" + strings.ToLower(trimmed), nil
}

// EnsureDeviceID loads or persists a stable installation UUID in <agentDir>/settings.json
// (matching upstream pi-coding-agent's SettingsManager.getDeviceId()).
// When agentDir is empty, returns a fresh ephemeral UUIDv4.
func EnsureDeviceID(agentDir string) (string, error) {
	if strings.TrimSpace(agentDir) == "" {
		return NewUUIDv4()
	}
	settingsPath := filepath.Join(agentDir, "settings.json")
	settings := make(map[string]any)
	if raw, err := os.ReadFile(settingsPath); err == nil {
		cleaned := ai.StripJSONComments(raw)
		if len(strings.TrimSpace(string(cleaned))) > 0 {
			_ = json.Unmarshal(cleaned, &settings)
		}
	}
	if existing, ok := settings["deviceId"].(string); ok && IsValidUUID(existing) {
		return strings.ToLower(strings.TrimSpace(existing)), nil
	}
	id, err := NewUUIDv4()
	if err != nil {
		return "", err
	}
	settings["deviceId"] = id
	if mkErr := os.MkdirAll(agentDir, 0o700); mkErr == nil {
		if encoded, mErr := json.MarshalIndent(settings, "", "  "); mErr == nil {
			_ = os.WriteFile(settingsPath, append(encoded, '\n'), 0o600)
		}
	}
	return id, nil
}

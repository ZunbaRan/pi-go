// Package claudesub implements Claude Pro/Max subscription OAuth request cloaking,
// billing-header xxHash64 CCH signing, and quota/profile helpers.
//
// Adapted from Alma (https://github.com/yetone/alma, server-go/internal/claudesub).
// MIT License — Copyright (c) 2025-2026 yetone.
package claudesub

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/big"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf16"
)

const (
	ProviderID    = "claude-subscription"
	ClientID      = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
	AuthorizeURL  = "https://claude.ai/oauth/authorize"
	RedirectURI   = "https://console.anthropic.com/oauth/code/callback"
	TokenURL      = "https://platform.claude.com/v1/oauth/token"
	ProfileURL    = "https://api.anthropic.com/api/oauth/profile"
	UsageURL      = "https://api.anthropic.com/api/oauth/usage"
	Scopes        = "org:create_api_key user:profile user:inference"
	DeviceIDFile  = ".claude_subscription_device_id"
	VersionFloor  = "2.1.280"
	cliEntrypoint = "cli"

	stainlessPackageVersion = "0.112.1"
	stainlessRuntimeVersion = "v22.13.0"
	fingerprintSalt         = "59cf53e54c78"
	cchSeed          uint64 = 0x6e52736ac806831e
	sessionTTLMin           = 30 * time.Minute
	sessionTTLMax           = 300 * time.Minute
	claudeCodePrefix        = "You are Claude Code, Anthropic's official CLI for Claude."
)

var (
	semverRE         = regexp.MustCompile(`(\d+)\.(\d+)\.(\d+)`)
	cchPlaceholderRE = regexp.MustCompile(`(x-anthropic-billing-header:[^"]*?\bcch=)00000(;)`)
	deviceIDRE       = regexp.MustCompile(`^[a-f0-9]{64}$`)
)

// QuotaWindow holds utilization percentage (0..100) and reset timestamp for a quota bucket.
type QuotaWindow struct {
	Utilization int    `json:"utilization"`
	ResetsAt    string `json:"resetsAt,omitempty"`
}

// QuotaSnapshot summarizes Claude Pro/Max 5-hour and 7-day subscription usage.
type QuotaSnapshot struct {
	FiveHour         *QuotaWindow `json:"fiveHour,omitempty"`
	SevenDay         *QuotaWindow `json:"sevenDay,omitempty"`
	SevenDayOpus     *QuotaWindow `json:"sevenDayOpus,omitempty"`
	SevenDaySonnet   *QuotaWindow `json:"sevenDaySonnet,omitempty"`
	SubscriptionType string       `json:"subscriptionType,omitempty"`
}

// ProfileInfo summarizes non-secret account profile display metadata.
type ProfileInfo struct {
	Email       string `json:"email,omitempty"`
	Name        string `json:"name,omitempty"`
	AccountUUID string `json:"accountUuid,omitempty"`
}

type cloakSession struct {
	id       string
	lastUsed time.Time
	ttl      time.Duration
}

// CloakState caches local CLI version probes, persistent install device_id, and session IDs.
type CloakState struct {
	verMu    sync.Mutex
	version  string
	probedAt time.Time
	probing  bool

	mu       sync.Mutex
	deviceID map[string]string // dir -> 64-hex device ID
	sessions map[string]*cloakSession
}

// DefaultCloak is the process-wide CloakState singleton.
var DefaultCloak = &CloakState{
	deviceID: make(map[string]string),
	sessions: make(map[string]*cloakSession),
}

func compareSemver(a, b string) int {
	pa, pb := strings.Split(a, "."), strings.Split(b, ".")
	for i := 0; i < 3; i++ {
		x, y := 0, 0
		if i < len(pa) {
			x, _ = strconv.Atoi(pa[i])
		}
		if i < len(pb) {
			y, _ = strconv.Atoi(pb[i])
		}
		if x != y {
			return x - y
		}
	}
	return 0
}

// FindClaudeBinary locates an installed `claude` CLI binary if present.
func FindClaudeBinary() string {
	home, _ := os.UserHomeDir()
	candidates := []string{
		filepath.Join(home, ".local", "bin", "claude"),
		"/usr/local/bin/claude",
		"/opt/homebrew/bin/claude",
	}
	for _, c := range candidates {
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			return c
		}
	}
	name := "claude"
	if runtime.GOOS == "windows" {
		name = "claude.exe"
	}
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	return ""
}

// ClaimedVersion returns the locally installed Claude CLI version (if >= VersionFloor) or VersionFloor.
func (cs *CloakState) ClaimedVersion() string {
	cs.verMu.Lock()
	fresh := !cs.probedAt.IsZero() && time.Since(cs.probedAt) < 10*time.Minute
	v := cs.version
	probing := cs.probing
	if !fresh && !probing {
		cs.probing = true
		go cs.runVersionProbe()
	}
	cs.verMu.Unlock()
	if v == "" {
		return VersionFloor
	}
	return v
}

func (cs *CloakState) runVersionProbe() {
	next := ""
	if bin := FindClaudeBinary(); bin != "" {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		out, err := exec.CommandContext(ctx, bin, "--version").Output()
		cancel()
		if err == nil {
			if installed := semverRE.FindString(string(out)); installed != "" {
				next = VersionFloor
				if compareSemver(installed, VersionFloor) > 0 {
					next = installed
				}
			}
		}
	}
	cs.verMu.Lock()
	if next != "" {
		cs.version = next
	}
	cs.probedAt = time.Now()
	cs.probing = false
	cs.verMu.Unlock()
}

// UserAgent returns the expected Claude CLI User-Agent string.
func (cs *CloakState) UserAgent() string {
	return "claude-cli/" + cs.ClaimedVersion() + " (external, cli)"
}

// DeviceID returns a persistent 64-hex install identifier stored at 0600 in dataDir.
func (cs *CloakState) DeviceID(dataDir string) string {
	dir := strings.TrimSpace(dataDir)
	if dir == "" {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, ".pi", "agent")
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if id := cs.deviceID[dir]; id != "" {
		return id
	}
	p := filepath.Join(dir, DeviceIDFile)
	if b, err := os.ReadFile(p); err == nil {
		if id := strings.TrimSpace(string(b)); deviceIDRE.MatchString(id) {
			cs.deviceID[dir] = id
			return id
		}
	}
	raw := make([]byte, 32)
	_, _ = rand.Read(raw)
	id := hex.EncodeToString(raw)
	if os.MkdirAll(dir, 0o700) == nil {
		_ = os.WriteFile(p, []byte(id), 0o600)
	}
	cs.deviceID[dir] = id
	return id
}

func randomUUID() string {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	h := hex.EncodeToString(b)
	return h[:8] + "-" + h[8:12] + "-" + h[12:16] + "-" + h[16:20] + "-" + h[20:]
}

// SessionID returns a sticky UUID for sessionKey within a 30–300m TTL window.
func (cs *CloakState) SessionID(sessionKey string) string {
	if sessionKey == "" {
		sessionKey = "default"
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	now := time.Now()
	if e, ok := cs.sessions[sessionKey]; ok && now.Sub(e.lastUsed) < e.ttl {
		e.lastUsed = now
		return e.id
	}
	for k, e := range cs.sessions {
		if now.Sub(e.lastUsed) >= e.ttl {
			delete(cs.sessions, k)
		}
	}
	span := int64(sessionTTLMax - sessionTTLMin)
	r, _ := rand.Int(rand.Reader, big.NewInt(span))
	ttl := sessionTTLMin
	if r != nil {
		ttl += time.Duration(r.Int64())
	}
	e := &cloakSession{id: randomUUID(), lastUsed: now, ttl: ttl}
	cs.sessions[sessionKey] = e
	return e.id
}

// ---- XXH64 & CCH Billing Header Signature ----

const (
	xxhP1 uint64 = 11400714785074694791
	xxhP2 uint64 = 14029467366897019727
	xxhP3 uint64 = 1609587929392839161
	xxhP4 uint64 = 9650029242287828579
	xxhP5 uint64 = 2870177450012600261
)

func xxhRotl(x uint64, r uint) uint64 { return (x << r) | (x >> (64 - r)) }
func xxhRound(acc, in uint64) uint64 {
	acc += in * xxhP2
	return xxhRotl(acc, 31) * xxhP1
}
func xxhMerge(acc, v uint64) uint64 {
	acc ^= xxhRound(0, v)
	return acc*xxhP1 + xxhP4
}
func le64(b []byte) uint64 {
	var v uint64
	for k := 7; k >= 0; k-- {
		v = (v << 8) | uint64(b[k])
	}
	return v
}
func le32(b []byte) uint64 {
	return uint64(b[0]) | (uint64(b[1]) << 8) | (uint64(b[2]) << 16) | (uint64(b[3]) << 24)
}

func xxHash64(buf []byte, seed uint64) uint64 {
	n := len(buf)
	i := 0
	var h uint64
	if n >= 32 {
		v1, v2, v3, v4 := seed+xxhP1+xxhP2, seed+xxhP2, seed, seed-xxhP1
		for ; i <= n-32; i += 32 {
			v1 = xxhRound(v1, le64(buf[i:]))
			v2 = xxhRound(v2, le64(buf[i+8:]))
			v3 = xxhRound(v3, le64(buf[i+16:]))
			v4 = xxhRound(v4, le64(buf[i+24:]))
		}
		h = xxhRotl(v1, 1) + xxhRotl(v2, 7) + xxhRotl(v3, 12) + xxhRotl(v4, 18)
		h = xxhMerge(h, v1)
		h = xxhMerge(h, v2)
		h = xxhMerge(h, v3)
		h = xxhMerge(h, v4)
	} else {
		h = seed + xxhP5
	}
	h += uint64(n)
	for ; i+8 <= n; i += 8 {
		h ^= xxhRound(0, le64(buf[i:]))
		h = xxhRotl(h, 27)*xxhP1 + xxhP4
	}
	if i+4 <= n {
		h ^= le32(buf[i:]) * xxhP1
		h = xxhRotl(h, 23)*xxhP2 + xxhP3
		i += 4
	}
	for ; i < n; i++ {
		h ^= uint64(buf[i]) * xxhP5
		h = xxhRotl(h, 11) * xxhP1
	}
	h ^= h >> 33
	h *= xxhP2
	h ^= h >> 29
	h *= xxhP3
	h ^= h >> 32
	return h
}

// SignCCH signs the cch=00000 placeholder in the final JSON request bytes.
func SignCCH(body []byte) []byte {
	loc := cchPlaceholderRE.FindSubmatchIndex(body)
	if loc == nil {
		return body
	}
	cch := fmt.Sprintf("%05x", xxHash64(body, cchSeed)&0xfffff)
	out := make([]byte, 0, len(body))
	out = append(out, body[:loc[3]]...)
	out = append(out, cch...)
	return append(out, body[loc[4]:]...)
}

func jsCharAt(s string, i int) string {
	u := utf16.Encode([]rune(s))
	if i >= len(u) {
		return "0"
	}
	return string(rune(u[i]))
}

func computeFingerprint(text, version string) string {
	in := fingerprintSalt + jsCharAt(text, 4) + jsCharAt(text, 7) + jsCharAt(text, 20) + version
	h := sha256.Sum256([]byte(in))
	return hex.EncodeToString(h[:])[:3]
}

// BetaHeader builds the model-appropriate anthropic-beta header for subscription requests.
func BetaHeader(model string) string {
	if strings.Contains(strings.ToLower(model), "haiku") {
		return "oauth-2025-04-20,interleaved-thinking-2025-05-14,redact-thinking-2026-02-12,context-management-2025-06-27,prompt-caching-scope-2026-01-05,claude-code-20250219"
	}
	return "claude-code-20250219,oauth-2025-04-20,interleaved-thinking-2025-05-14,redact-thinking-2026-02-12,context-management-2025-06-27,prompt-caching-scope-2026-01-05,advanced-tool-use-2025-11-20,effort-2025-11-24"
}

func stainlessArch() string {
	switch runtime.GOARCH {
	case "arm64":
		return "arm64"
	case "amd64":
		return "x64"
	default:
		return "x86"
	}
}

func stainlessOS() string {
	switch runtime.GOOS {
	case "darwin":
		return "MacOS"
	case "windows":
		return "Windows"
	case "freebsd":
		return "FreeBSD"
	default:
		return "Linux"
	}
}

func extractFirstUserText(messages []any) string {
	for _, m := range messages {
		obj, _ := m.(map[string]any)
		if obj == nil || obj["role"] != "user" {
			continue
		}
		switch c := obj["content"].(type) {
		case string:
			return c
		case []any:
			for _, part := range c {
				po, _ := part.(map[string]any)
				if po != nil && po["type"] == "text" {
					if s, ok := po["text"].(string); ok {
						return s
					}
				}
			}
		}
		return ""
	}
	return ""
}

// CloakRequest wraps an Anthropic /v1/messages JSON payload and returns the signed bytes and headers.
func (cs *CloakState) CloakRequest(rawBody []byte, modelID, sessionKey, accountUUID, dataDir string, streaming bool) ([]byte, map[string]string, error) {
	var payload map[string]any
	if err := json.Unmarshal(rawBody, &payload); err != nil {
		return nil, nil, err
	}
	version := cs.ClaimedVersion()
	deviceID := cs.DeviceID(dataDir)
	sessionID := cs.SessionID(sessionKey)

	var remaining []any
	switch sys := payload["system"].(type) {
	case []any:
		remaining = append(remaining, sys...)
	case string:
		if sys != "" {
			remaining = []any{map[string]any{"type": "text", "text": sys}}
		}
	}

	var msgs []any
	if arr, ok := payload["messages"].([]any); ok {
		msgs = arr
	}
	fp := computeFingerprint(extractFirstUserText(msgs), version)
	billing := map[string]any{
		"type": "text",
		"text": "x-anthropic-billing-header: cc_version=" + version + "." + fp + "; cc_entrypoint=" + cliEntrypoint + "; cch=00000;",
	}
	prefix := map[string]any{
		"type":          "text",
		"text":          claudeCodePrefix,
		"cache_control": map[string]any{"type": "ephemeral"},
	}

	filtered := make([]any, 0, len(remaining)+2)
	filtered = append(filtered, billing, prefix)
	for _, item := range remaining {
		if m, ok := item.(map[string]any); ok {
			if txt, _ := m["text"].(string); strings.Contains(txt, "x-anthropic-billing-header") || strings.Contains(txt, "You are Claude Code") {
				continue
			}
		}
		filtered = append(filtered, item)
	}
	payload["system"] = filtered

	meta, _ := payload["metadata"].(map[string]any)
	if meta == nil {
		meta = make(map[string]any)
	}
	uidBytes, _ := json.Marshal(map[string]string{
		"device_id":    deviceID,
		"account_uuid": accountUUID,
		"session_id":   sessionID,
	})
	meta["user_id"] = string(uidBytes)
	payload["metadata"] = meta

	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		return nil, nil, err
	}
	encoded := bytes.TrimRight(buf.Bytes(), "\n")
	signed := SignCCH(encoded)

	accept := "application/json"
	if streaming {
		accept = "text/event-stream"
	}
	headers := map[string]string{
		"User-Agent":                                "claude-cli/" + version + " (external, cli)",
		"X-Claude-Code-Session-Id":                  sessionID,
		"Anthropic-Beta":                            BetaHeader(modelID),
		"Anthropic-Dangerous-Direct-Browser-Access": "true",
		"Anthropic-Version":                         "2023-06-01",
		"X-App":                                     "cli",
		"X-Client-Request-Id":                       randomUUID(),
		"Accept":                                    accept,
		"X-Stainless-Lang":                          "js",
		"X-Stainless-Package-Version":               stainlessPackageVersion,
		"X-Stainless-Runtime":                       "node",
		"X-Stainless-Runtime-Version":               stainlessRuntimeVersion,
		"X-Stainless-Arch":                          stainlessArch(),
		"X-Stainless-Os":                            stainlessOS(),
		"X-Stainless-Timeout":                       "600",
		"X-Stainless-Retry-Count":                   "0",
	}
	return signed, headers, nil
}

// ---- PKCE OAuth Flow (Hardened: Separate Random State + Non-Destructive 429 Refresh) ----

func generateRandomBase64URL(numBytes int) (string, error) {
	b := make([]byte, numBytes)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(b), nil
}

// BuildAuthorizeURL constructs the Claude Pro/Max PKCE OAuth URL using a random state
// distinct from the PKCE verifier (preventing verifier leakage in browser history).
func BuildAuthorizeURL(authorizeEndpoint, clientID, redirectURI, scopes string) (authURL, verifier, state string, err error) {
	if authorizeEndpoint == "" {
		authorizeEndpoint = AuthorizeURL
	}
	if clientID == "" {
		clientID = ClientID
	}
	if redirectURI == "" {
		redirectURI = RedirectURI
	}
	if scopes == "" {
		scopes = Scopes
	}
	verifier, err = generateRandomBase64URL(32)
	if err != nil {
		return "", "", "", err
	}
	state, err = generateRandomBase64URL(24)
	if err != nil {
		return "", "", "", err
	}
	sum := sha256.Sum256([]byte(verifier))
	challenge := base64.RawURLEncoding.EncodeToString(sum[:])

	u, err := url.Parse(authorizeEndpoint)
	if err != nil {
		return "", "", "", err
	}
	q := u.Query()
	q.Set("code", "true")
	q.Set("client_id", clientID)
	q.Set("response_type", "code")
	q.Set("redirect_uri", redirectURI)
	q.Set("scope", scopes)
	q.Set("code_challenge", challenge)
	q.Set("code_challenge_method", "S256")
	q.Set("state", state)
	u.RawQuery = q.Encode()
	return u.String(), verifier, state, nil
}

// ParseManualCode extracts (code, state) from Anthropic's "code#state" copy box or a pasted redirect URL,
// verifying state against expectedState when expectedState is non-empty.
func ParseManualCode(rawInput, expectedState string) (code, state string, err error) {
	s := strings.TrimSpace(rawInput)
	if s == "" {
		return "", "", errors.New("authorization code is empty")
	}
	if strings.HasPrefix(s, "http://") || strings.HasPrefix(s, "https://") {
		u, parseErr := url.Parse(s)
		if parseErr != nil {
			return "", "", fmt.Errorf("invalid callback URL: %w", parseErr)
		}
		q := u.Query()
		state = strings.TrimSpace(q.Get("state"))
		if expectedState != "" && state != expectedState {
			return "", "", errors.New("OAuth state mismatch in callback URL")
		}
		if errCode := strings.TrimSpace(q.Get("error")); errCode != "" {
			return "", "", fmt.Errorf("OAuth error: %s", errCode)
		}
		code = strings.TrimSpace(q.Get("code"))
		if code == "" && u.Fragment != "" {
			code = strings.TrimSpace(u.Fragment)
		}
	} else if idx := strings.IndexByte(s, '#'); idx >= 0 {
		code = strings.TrimSpace(s[:idx])
		state = strings.TrimSpace(s[idx+1:])
		if expectedState != "" && state != "" && state != expectedState {
			return "", "", errors.New("OAuth state mismatch in pasted code#state")
		}
	} else {
		code = s
		state = expectedState
	}
	if code == "" {
		return "", "", errors.New("failed to parse authorization code")
	}
	if state == "" {
		state = expectedState
	}
	return code, state, nil
}

// TokenResponse represents the token exchange or refresh payload from platform.claude.com.
type TokenResponse struct {
	AccessToken  string `json:"access_token"`
	RefreshToken string `json:"refresh_token"`
	ExpiresIn    int64  `json:"expires_in"`
	TokenType    string `json:"token_type"`
	Scope        string `json:"scope"`
	Account      struct {
		UUID         string `json:"uuid"`
		Email        string `json:"email"`
		EmailAddress string `json:"email_address"`
		DisplayName  string `json:"display_name"`
	} `json:"account"`
}

// PermanentAuthError marks definitive token revocation (400 invalid_grant / 401),
// as opposed to transient 429 / 5xx errors which must NEVER log the user out.
type PermanentAuthError struct {
	Status int
	Detail string
}

func (e *PermanentAuthError) Error() string {
	return fmt.Sprintf("claude subscription auth rejected (HTTP %d): %s", e.Status, e.Detail)
}

// ExchangeCode exchanges (code, state, verifier) at TokenURL.
func ExchangeCode(ctx context.Context, client *http.Client, tokenEndpoint, clientID, redirectURI, code, state, verifier string) (*TokenResponse, error) {
	if client == nil {
		client = &http.Client{Timeout: 20 * time.Second}
	}
	if tokenEndpoint == "" {
		tokenEndpoint = TokenURL
	}
	if clientID == "" {
		clientID = ClientID
	}
	if redirectURI == "" {
		redirectURI = RedirectURI
	}
	bodyBytes, err := json.Marshal(map[string]string{
		"code":          code,
		"state":         state,
		"grant_type":    "authorization_code",
		"client_id":     clientID,
		"redirect_uri":  redirectURI,
		"code_verifier": verifier,
	})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, tokenEndpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", DefaultCloak.UserAgent())

	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("claude token exchange HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	var out TokenResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	if strings.TrimSpace(out.AccessToken) == "" {
		return nil, errors.New("claude token exchange returned empty access_token")
	}
	return &out, nil
}

// RefreshToken exchanges a refresh_token for fresh tokens without destroying credentials on 429/5xx.
func RefreshToken(ctx context.Context, client *http.Client, tokenEndpoint, clientID, refreshToken string) (*TokenResponse, error) {
	if client == nil {
		client = &http.Client{Timeout: 20 * time.Second}
	}
	if tokenEndpoint == "" {
		tokenEndpoint = TokenURL
	}
	if clientID == "" {
		clientID = ClientID
	}
	bodyBytes, err := json.Marshal(map[string]string{
		"grant_type":    "refresh_token",
		"refresh_token": refreshToken,
		"client_id":     clientID,
	})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, tokenEndpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", DefaultCloak.UserAgent())

	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if resp.StatusCode == http.StatusUnauthorized || (resp.StatusCode == http.StatusBadRequest && strings.Contains(string(raw), "invalid_grant")) {
		return nil, &PermanentAuthError{Status: resp.StatusCode, Detail: strings.TrimSpace(string(raw))}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("claude token refresh transient HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	var out TokenResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	if strings.TrimSpace(out.AccessToken) == "" {
		return nil, errors.New("claude token refresh returned empty access_token")
	}
	return &out, nil
}

// FetchProfile queries https://api.anthropic.com/api/oauth/profile for non-secret display metadata.
func FetchProfile(ctx context.Context, client *http.Client, profileEndpoint, accessToken string) (*ProfileInfo, error) {
	if client == nil {
		client = &http.Client{Timeout: 15 * time.Second}
	}
	if profileEndpoint == "" {
		profileEndpoint = ProfileURL
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, profileEndpoint, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(accessToken))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("anthropic-beta", "oauth-2025-04-20")
	req.Header.Set("User-Agent", DefaultCloak.UserAgent())

	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("claude profile HTTP %d", resp.StatusCode)
	}
	var parsed struct {
		Account struct {
			UUID         string `json:"uuid"`
			Email        string `json:"email"`
			EmailAddress string `json:"email_address"`
			DisplayName  string `json:"display_name"`
		} `json:"account"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, err
	}
	email := strings.TrimSpace(parsed.Account.Email)
	if email == "" {
		email = strings.TrimSpace(parsed.Account.EmailAddress)
	}
	return &ProfileInfo{
		Email:       email,
		Name:        strings.TrimSpace(parsed.Account.DisplayName),
		AccountUUID: strings.TrimSpace(parsed.Account.UUID),
	}, nil
}

// FetchQuota queries https://api.anthropic.com/api/oauth/usage for 5-hour and 7-day usage percentages.
func FetchQuota(ctx context.Context, client *http.Client, usageEndpoint, accessToken string) (*QuotaSnapshot, error) {
	if client == nil {
		client = &http.Client{Timeout: 15 * time.Second}
	}
	if usageEndpoint == "" {
		usageEndpoint = UsageURL
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, usageEndpoint, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(accessToken))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("anthropic-beta", "oauth-2025-04-20")
	req.Header.Set("User-Agent", DefaultCloak.UserAgent())

	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("claude usage HTTP %d", resp.StatusCode)
	}
	var parsed map[string]any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, err
	}
	readWin := func(key string) *QuotaWindow {
		m, _ := parsed[key].(map[string]any)
		if m == nil {
			return nil
		}
		var util float64
		if v, ok := m["utilization"].(float64); ok {
			util = v
		}
		resets, _ := m["resets_at"].(string)
		return &QuotaWindow{
			Utilization: int(math.Round(util)),
			ResetsAt:    resets,
		}
	}
	return &QuotaSnapshot{
		FiveHour:       readWin("five_hour"),
		SevenDay:       readWin("seven_day"),
		SevenDayOpus:   readWin("seven_day_opus"),
		SevenDaySonnet: readWin("seven_day_sonnet"),
	}, nil
}

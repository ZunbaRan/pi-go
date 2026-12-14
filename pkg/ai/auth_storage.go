package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
)

// CredentialType identifies stored credential kinds in <agentDir>/auth.json.
type CredentialType string

const (
	CredentialAPIKey CredentialType = "api_key"
	CredentialOAuth  CredentialType = "oauth"
)

// Credential represents a single provider entry in auth.json.
type Credential struct {
	Type      CredentialType    `json:"type"`
	Key       string            `json:"key,omitempty"`
	Env       map[string]string `json:"env,omitempty"`
	Access    string            `json:"access,omitempty"`
	Refresh   string            `json:"refresh,omitempty"`
	Expires   int64             `json:"expires,omitempty"`
	ClientID  string            `json:"clientId,omitempty"`
	AccountID string            `json:"accountId,omitempty"`
	Scopes    []string          `json:"scopes,omitempty"`
}

// CredentialInfo summarizes a stored credential without exposing secret values.
type CredentialInfo struct {
	ProviderID string         `json:"providerId"`
	Type       CredentialType `json:"type"`
	Expires    int64          `json:"expires,omitempty"`
	Expired    bool           `json:"expired,omitempty"`
	ClientID   string         `json:"clientId,omitempty"`
	AccountID  string         `json:"accountId,omitempty"`
}

// OAuthRefresher refreshes an expired OAuth credential and returns the updated credential.
type OAuthRefresher func(ctx context.Context, cred Credential) (Credential, error)

var (
	globalRefreshersMu sync.RWMutex
	globalRefreshers   = make(map[string]OAuthRefresher)
)

// RegisterOAuthRefresher registers a global OAuth token refresher for providerID.
func RegisterOAuthRefresher(providerID string, fn OAuthRefresher) {
	globalRefreshersMu.Lock()
	defer globalRefreshersMu.Unlock()
	if fn == nil {
		delete(globalRefreshers, providerID)
		return
	}
	globalRefreshers[providerID] = fn
}

func lookupGlobalRefresher(providerID string) OAuthRefresher {
	globalRefreshersMu.RLock()
	defer globalRefreshersMu.RUnlock()
	return globalRefreshers[providerID]
}

// AuthStorage manages provider credentials backed by <agentDir>/auth.json or memory
// (matching @earendil-works/pi-coding-agent/core/auth-storage).
type AuthStorage struct {
	mu         sync.RWMutex
	refreshMu  sync.Mutex
	authPath   string
	inMemory   bool
	data       map[string]Credential
	refreshers map[string]OAuthRefresher
}

// LoadAuthStorage loads credentials from authPath (treating a missing file as empty).
func LoadAuthStorage(authPath string) (*AuthStorage, error) {
	s := &AuthStorage{
		authPath: authPath,
		data:     make(map[string]Credential),
	}
	if err := s.Reload(); err != nil {
		return nil, err
	}
	return s, nil
}

// NewInMemoryAuthStorage creates an in-memory AuthStorage seeded with initial.
func NewInMemoryAuthStorage(initial map[string]Credential) *AuthStorage {
	cp := make(map[string]Credential, len(initial))
	for k, v := range initial {
		cp[k] = cloneCredential(v)
	}
	return &AuthStorage{
		inMemory: true,
		data:     cp,
	}
}

func cloneCredential(c Credential) Credential {
	if c.Env != nil {
		envCp := make(map[string]string, len(c.Env))
		for k, v := range c.Env {
			envCp[k] = v
		}
		c.Env = envCp
	}
	if c.Scopes != nil {
		c.Scopes = slices.Clone(c.Scopes)
	}
	return c
}

// Clone returns an independent snapshot of s.
func (s *AuthStorage) Clone() *AuthStorage {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	cp := make(map[string]Credential, len(s.data))
	for k, v := range s.data {
		cp[k] = cloneCredential(v)
	}
	var refCp map[string]OAuthRefresher
	if len(s.refreshers) > 0 {
		refCp = make(map[string]OAuthRefresher, len(s.refreshers))
		for k, v := range s.refreshers {
			refCp[k] = v
		}
	}
	return &AuthStorage{
		authPath:   s.authPath,
		inMemory:   s.inMemory,
		data:       cp,
		refreshers: refCp,
	}
}

// SetRefresher overrides the OAuthRefresher for providerID on this AuthStorage instance.
func (s *AuthStorage) SetRefresher(providerID string, fn OAuthRefresher) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refreshers == nil {
		s.refreshers = make(map[string]OAuthRefresher)
	}
	if fn == nil {
		delete(s.refreshers, providerID)
		return
	}
	s.refreshers[providerID] = fn
}

func (s *AuthStorage) refresherFor(providerID string) OAuthRefresher {
	if s != nil {
		s.mu.RLock()
		fn := s.refreshers[providerID]
		s.mu.RUnlock()
		if fn != nil {
			return fn
		}
	}
	return lookupGlobalRefresher(providerID)
}

// Reload re-reads auth.json from disk when backed by a file.
func (s *AuthStorage) Reload() error {
	if s == nil || s.inMemory || s.authPath == "" {
		return nil
	}
	raw, err := os.ReadFile(s.authPath)
	if err != nil {
		if os.IsNotExist(err) {
			s.mu.Lock()
			s.data = make(map[string]Credential)
			s.mu.Unlock()
			return nil
		}
		return fmt.Errorf("failed to read auth.json: %w", err)
	}

	raw = bytes.TrimPrefix(raw, []byte("\xef\xbb\xbf"))
	cleaned := StripJSONComments(raw)
	if len(bytes.TrimSpace(cleaned)) == 0 {
		s.mu.Lock()
		s.data = make(map[string]Credential)
		s.mu.Unlock()
		return nil
	}

	var parsed map[string]Credential
	if err := json.Unmarshal(cleaned, &parsed); err != nil {
		return fmt.Errorf("failed to parse auth.json: %w", err)
	}
	for provID, cred := range parsed {
		switch cred.Type {
		case CredentialAPIKey:
		case CredentialOAuth:
			if cred.Access == "" {
				return fmt.Errorf("invalid auth.json oauth credential for provider %q", provID)
			}
		default:
			return fmt.Errorf("invalid auth.json credential type %q for provider %q", cred.Type, provID)
		}
	}

	s.mu.Lock()
	s.data = parsed
	s.mu.Unlock()
	return nil
}

// Read returns the stored credential for providerID (resolving non-command api_key values).
func (s *AuthStorage) Read(providerID string, extraEnv map[string]string) (Credential, bool) {
	if s == nil {
		return Credential{}, false
	}
	s.mu.RLock()
	cred, ok := s.data[providerID]
	s.mu.RUnlock()
	if !ok {
		return Credential{}, false
	}
	cp := cloneCredential(cred)
	if cp.Type == CredentialAPIKey && cp.Key != "" && !strings.HasPrefix(cp.Key, "!") {
		merged := mergeEnvMaps(cp.Env, extraEnv)
		cp.Key = ResolveConfigValue(cp.Key, merged)
	}
	return cp, true
}

// ResolveKey resolves a usable bearer/API key from auth.json for providerID, if stored.
func (s *AuthStorage) ResolveKey(providerID string, extraEnv map[string]string) (string, bool) {
	if s == nil {
		return "", false
	}
	s.mu.RLock()
	cred, ok := s.data[providerID]
	s.mu.RUnlock()
	if !ok {
		return "", false
	}
	switch cred.Type {
	case CredentialAPIKey:
		merged := mergeEnvMaps(cred.Env, extraEnv)
		if cred.Key != "" {
			return ResolveConfigValue(cred.Key, merged), true
		}
		return "", true
	case CredentialOAuth:
		if cred.Expires > 0 && NowMillis() >= cred.Expires {
			return "", true
		}
		return cred.Access, true
	default:
		return "", false
	}
}

// HasUsableCredential reports whether auth.json holds a valid API key, non-expired OAuth
// access token, or refreshable OAuth token (with a registered OAuthRefresher) for providerID.
func (s *AuthStorage) HasUsableCredential(providerID string, extraEnv map[string]string) bool {
	if s == nil {
		return false
	}
	s.mu.RLock()
	cred, ok := s.data[providerID]
	s.mu.RUnlock()
	if !ok {
		return false
	}
	switch cred.Type {
	case CredentialAPIKey:
		k, _ := s.ResolveKey(providerID, extraEnv)
		return k != ""
	case CredentialOAuth:
		if cred.Expires <= 0 || NowMillis() < cred.Expires {
			return cred.Access != ""
		}
		return strings.TrimSpace(cred.Refresh) != "" && s.refresherFor(providerID) != nil
	default:
		return false
	}
}

// ResolveOrRefreshKey resolves a usable bearer/API key from auth.json for providerID,
// transparently refreshing expired OAuth credentials via the registered OAuthRefresher
// and persisting the updated credential back to auth.json (mode 0600).
func (s *AuthStorage) ResolveOrRefreshKey(ctx context.Context, providerID string, extraEnv map[string]string) (string, bool, error) {
	if s == nil {
		return "", false, nil
	}
	s.mu.RLock()
	cred, ok := s.data[providerID]
	s.mu.RUnlock()
	if !ok {
		return "", false, nil
	}
	switch cred.Type {
	case CredentialAPIKey:
		merged := mergeEnvMaps(cred.Env, extraEnv)
		if cred.Key != "" {
			return ResolveConfigValue(cred.Key, merged), true, nil
		}
		return "", true, nil
	case CredentialOAuth:
		if cred.Expires <= 0 || NowMillis() < cred.Expires {
			return cred.Access, true, nil
		}
		s.refreshMu.Lock()
		defer s.refreshMu.Unlock()

		// Re-check in case a concurrent goroutine or sibling process already refreshed auth.json.
		_ = s.Reload()
		s.mu.RLock()
		cred, ok = s.data[providerID]
		s.mu.RUnlock()
		if !ok || cred.Type != CredentialOAuth {
			return "", false, nil
		}
		if cred.Expires <= 0 || NowMillis() < cred.Expires {
			return cred.Access, true, nil
		}
		if strings.TrimSpace(cred.Refresh) == "" {
			return "", true, fmt.Errorf("stored OAuth token for %q has expired and has no refresh token; please sign in again", providerID)
		}
		refresher := s.refresherFor(providerID)
		if refresher == nil {
			return "", true, fmt.Errorf("stored OAuth token for %q has expired and no OAuth refresher is registered", providerID)
		}
		refreshed, err := refresher(ctx, cloneCredential(cred))
		if err != nil {
			return "", true, err
		}
		if refreshed.Type == "" {
			refreshed.Type = CredentialOAuth
		}
		if err := s.Set(providerID, refreshed); err != nil {
			return "", true, fmt.Errorf("persisting refreshed OAuth token for %q: %w", providerID, err)
		}
		return refreshed.Access, true, nil
	default:
		return "", false, nil
	}
}

// List returns metadata about all stored provider credentials in deterministic order.
func (s *AuthStorage) List() []CredentialInfo {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	now := NowMillis()
	out := make([]CredentialInfo, 0, len(s.data))
	for id, c := range s.data {
		info := CredentialInfo{
			ProviderID: id,
			Type:       c.Type,
			Expires:    c.Expires,
			Expired:    c.Type == CredentialOAuth && c.Expires > 0 && now >= c.Expires,
			ClientID:   c.ClientID,
			AccountID:  c.AccountID,
		}
		out = append(out, info)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ProviderID < out[j].ProviderID })
	return out
}

// Set stores or updates a provider credential and persists it to auth.json (mode 0600) if file-backed.
func (s *AuthStorage) Set(providerID string, cred Credential) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.data == nil {
		s.data = make(map[string]Credential)
	}
	s.data[providerID] = cloneCredential(cred)
	return s.persistLocked()
}

// Delete removes a provider credential and persists auth.json if file-backed.
func (s *AuthStorage) Delete(providerID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.data, providerID)
	return s.persistLocked()
}

func (s *AuthStorage) persistLocked() error {
	if s.inMemory || s.authPath == "" {
		return nil
	}
	dir := filepath.Dir(s.authPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(s.data, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(s.authPath, append(b, '\n'), 0o600)
}

func mergeEnvMaps(base, overlay map[string]string) map[string]string {
	if len(base) == 0 && len(overlay) == 0 {
		return nil
	}
	out := make(map[string]string, len(base)+len(overlay))
	for k, v := range base {
		out[k] = v
	}
	for k, v := range overlay {
		out[k] = v
	}
	return out
}

package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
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
	HasAPIKey  bool           `json:"hasApiKey,omitempty"` // an API key is stored (active or not)
	HasOAuth   bool           `json:"hasOAuth,omitempty"`  // an OAuth sign-in is stored (active or not)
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

// ErrCredentialRemoved reports that a credential was signed out while its token was being refreshed.
var ErrCredentialRemoved = errors.New("credential was removed while its token was being refreshed; please sign in again")

// authEntry is everything stored for one provider: the active credential plus, optionally,
// an inactive credential of the other type. On disk the active credential keeps the original
// flat auth.json shape and the inactive one is nested under "secondary", so readers that
// predate dual slots still see exactly the active credential.
type authEntry struct {
	active    Credential
	secondary *Credential
}

type authEntryJSON struct {
	Credential
	Secondary *Credential `json:"secondary,omitempty"`
}

func (e authEntry) clone() authEntry {
	out := authEntry{active: cloneCredential(e.active)}
	if e.secondary != nil {
		c := cloneCredential(*e.secondary)
		out.secondary = &c
	}
	return out
}

func (e authEntry) marshal() (json.RawMessage, error) {
	return json.Marshal(authEntryJSON{Credential: e.active, Secondary: e.secondary})
}

// slot returns the stored credential of type t, active or not.
func (e authEntry) slot(t CredentialType) (Credential, bool) {
	if e.active.Type == t {
		return e.active, true
	}
	if e.secondary != nil && e.secondary.Type == t {
		return *e.secondary, true
	}
	return Credential{}, false
}

// with stores cred as the active credential, keeping a credential of the other type as secondary.
func (e authEntry) with(cred Credential) authEntry {
	out := authEntry{active: cred}
	for _, t := range []CredentialType{CredentialAPIKey, CredentialOAuth} {
		if t == cred.Type {
			continue
		}
		if other, ok := e.slot(t); ok {
			out.secondary = &other
		}
	}
	return out
}

// replaceSlot updates the credential of cred.Type in place without changing which one is active.
func (e authEntry) replaceSlot(cred Credential) authEntry {
	if e.secondary != nil && e.secondary.Type == cred.Type {
		e.secondary = &cred
		return e
	}
	e.active = cred
	return e
}

// without drops the credential of type t, promoting the other one; ok is false when nothing is left.
func (e authEntry) without(t CredentialType) (authEntry, bool) {
	if e.active.Type != t {
		if e.secondary != nil && e.secondary.Type == t {
			e.secondary = nil
		}
		return e, true
	}
	if e.secondary == nil {
		return authEntry{}, false
	}
	return authEntry{active: *e.secondary}, true
}

func validateCredential(c Credential) error {
	switch c.Type {
	case CredentialAPIKey:
		return nil
	case CredentialOAuth:
		if c.Access == "" {
			return errors.New("oauth credential has no access token")
		}
		return nil
	default:
		return fmt.Errorf("unknown credential type %q", c.Type)
	}
}

// parseAuthEntry decodes one auth.json value. Besides the typed form it accepts the bare
// string and untyped {"key"|"apiKey": "..."} shapes found in older files.
func parseAuthEntry(raw json.RawMessage) (authEntry, error) {
	var literal string
	if json.Unmarshal(raw, &literal) == nil {
		if literal == "" {
			return authEntry{}, errors.New("empty API key")
		}
		return authEntry{active: Credential{Type: CredentialAPIKey, Key: literal}}, nil
	}
	var parsed struct {
		Credential
		APIKey    string          `json:"apiKey"`
		Secondary json.RawMessage `json:"secondary"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return authEntry{}, errors.New("not a valid credential object")
	}
	cred := parsed.Credential
	if cred.Type == "" {
		if cred.Key == "" {
			cred.Key = parsed.APIKey
		}
		if cred.Key != "" && cred.Access == "" {
			cred.Type = CredentialAPIKey
		}
	}
	if err := validateCredential(cred); err != nil {
		return authEntry{}, err
	}
	entry := authEntry{active: cred}
	if len(parsed.Secondary) > 0 {
		var sec Credential
		if json.Unmarshal(parsed.Secondary, &sec) == nil && validateCredential(sec) == nil && sec.Type != cred.Type {
			entry.secondary = &sec
		}
	}
	return entry, nil
}

// authCoordinator serializes work on one auth.json across every AuthStorage in the process.
type authCoordinator struct {
	writeMu   sync.Mutex     // held for each reload-modify-write
	refreshMu sync.Mutex     // guards refresh
	refresh   map[string]*sync.Mutex
	inflight  sync.WaitGroup // tracks in-flight OAuth refreshes & disk writes for clean exit Flush
}

func (c *authCoordinator) refreshLock(providerID string) *sync.Mutex {
	c.refreshMu.Lock()
	defer c.refreshMu.Unlock()
	if c.refresh == nil {
		c.refresh = make(map[string]*sync.Mutex)
	}
	mu := c.refresh[providerID]
	if mu == nil {
		mu = &sync.Mutex{}
		c.refresh[providerID] = mu
	}
	return mu
}

var (
	authCoordinatorsMu sync.Mutex
	authCoordinators   = make(map[string]*authCoordinator)
)

// normalizeAuthPath maps every spelling of a path (relative, symlinked) to one key.
func normalizeAuthPath(path string) string {
	abs, err := filepath.Abs(path)
	if err != nil {
		abs = filepath.Clean(path)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return resolved
	}
	// The file may not exist yet: resolve its directory instead.
	if dir, err := filepath.EvalSymlinks(filepath.Dir(abs)); err == nil {
		return filepath.Join(dir, filepath.Base(abs))
	}
	return abs
}

func coordinatorFor(path string) *authCoordinator {
	key := normalizeAuthPath(path)
	authCoordinatorsMu.Lock()
	defer authCoordinatorsMu.Unlock()
	c := authCoordinators[key]
	if c == nil {
		c = &authCoordinator{}
		authCoordinators[key] = c
	}
	return c
}

type fileStamp struct {
	exists bool
	mod    time.Time
	size   int64
}

func stampOf(path string) fileStamp {
	fi, err := os.Stat(path)
	if err != nil {
		return fileStamp{}
	}
	return fileStamp{exists: true, mod: fi.ModTime(), size: fi.Size()}
}

// AuthStorage manages provider credentials backed by <agentDir>/auth.json or memory
// (matching @earendil-works/pi-coding-agent/core/auth-storage).
//
// Writes re-read auth.json and change only the affected provider's entry, under a lock shared
// by every AuthStorage for that path in this process and an advisory auth.json.lock across
// processes, then replace the file atomically.
type AuthStorage struct {
	mu          sync.RWMutex
	coord       *authCoordinator
	authPath    string
	inMemory    bool
	data        map[string]authEntry
	quarantined map[string]string // provider ID -> why its entry was ignored
	stamp       fileStamp
	refreshers  map[string]OAuthRefresher
}

// LoadAuthStorage loads credentials from authPath (treating a missing file as empty).
func LoadAuthStorage(authPath string) (*AuthStorage, error) {
	s := &AuthStorage{
		authPath: authPath,
		coord:    coordinatorFor(authPath),
		data:     make(map[string]authEntry),
	}
	if err := s.Reload(); err != nil {
		return nil, err
	}
	return s, nil
}

// NewInMemoryAuthStorage creates an in-memory AuthStorage seeded with initial.
func NewInMemoryAuthStorage(initial map[string]Credential) *AuthStorage {
	cp := make(map[string]authEntry, len(initial))
	for k, v := range initial {
		cp[k] = authEntry{active: cloneCredential(v)}
	}
	return &AuthStorage{
		inMemory: true,
		coord:    &authCoordinator{},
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

// Clone returns a snapshot of s. Clones of a file-backed store keep coordinating their
// refreshes and writes with s.
func (s *AuthStorage) Clone() *AuthStorage {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	cp := &AuthStorage{
		authPath: s.authPath,
		coord:    s.coord,
		inMemory: s.inMemory,
		data:     make(map[string]authEntry, len(s.data)),
		stamp:    s.stamp,
	}
	for k, v := range s.data {
		cp.data[k] = v.clone()
	}
	if len(s.quarantined) > 0 {
		cp.quarantined = make(map[string]string, len(s.quarantined))
		for k, v := range s.quarantined {
			cp.quarantined[k] = v
		}
	}
	if len(s.refreshers) > 0 {
		cp.refreshers = make(map[string]OAuthRefresher, len(s.refreshers))
		for k, v := range s.refreshers {
			cp.refreshers[k] = v
		}
	}
	return cp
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

func (s *AuthStorage) fileBacked() bool { return !s.inMemory && s.authPath != "" }

// readAuthFile returns the raw entries of auth.json; a missing or blank file is empty.
func readAuthFile(path string) (map[string]json.RawMessage, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return map[string]json.RawMessage{}, nil
		}
		return nil, fmt.Errorf("failed to read auth.json: %w", err)
	}
	cleaned := StripJSONComments(bytes.TrimPrefix(raw, []byte("\xef\xbb\xbf")))
	if len(bytes.TrimSpace(cleaned)) == 0 {
		return map[string]json.RawMessage{}, nil
	}
	var entries map[string]json.RawMessage
	if err := json.Unmarshal(cleaned, &entries); err != nil {
		return nil, fmt.Errorf("failed to parse auth.json: %w", err)
	}
	if entries == nil {
		entries = map[string]json.RawMessage{}
	}
	return entries, nil
}

// adopt replaces the in-memory view with raw. Entries that do not parse are quarantined:
// they are ignored here and left untouched on disk.
func (s *AuthStorage) adopt(raw map[string]json.RawMessage, stamp fileStamp) {
	data := make(map[string]authEntry, len(raw))
	bad := make(map[string]string)
	for id, msg := range raw {
		entry, err := parseAuthEntry(msg)
		if err != nil {
			bad[id] = err.Error()
			continue
		}
		data[id] = entry
	}
	s.mu.Lock()
	s.data = data
	s.quarantined = bad
	s.stamp = stamp
	s.mu.Unlock()
}

// Reload re-reads auth.json from disk when backed by a file.
func (s *AuthStorage) Reload() error {
	if s == nil || !s.fileBacked() {
		return nil
	}
	stamp := stampOf(s.authPath)
	raw, err := readAuthFile(s.authPath)
	if err != nil {
		return err
	}
	s.adopt(raw, stamp)
	return nil
}

// reloadIfChanged picks up sign-ins and sign-outs made by other instances or processes.
func (s *AuthStorage) reloadIfChanged() {
	if !s.fileBacked() {
		return
	}
	s.mu.RLock()
	known := s.stamp
	s.mu.RUnlock()
	if stampOf(s.authPath) != known {
		_ = s.Reload()
	}
}

// Quarantined returns the provider IDs whose auth.json entries were ignored as malformed,
// with the reason. Reasons never contain credential values.
func (s *AuthStorage) Quarantined() map[string]string {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make(map[string]string, len(s.quarantined))
	for k, v := range s.quarantined {
		out[k] = v
	}
	return out
}

func (s *AuthStorage) entry(providerID string) (authEntry, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	e, ok := s.data[providerID]
	return e.clone(), ok
}

func resolveCredentialKey(cred Credential, extraEnv map[string]string) string {
	if cred.Key == "" {
		return ""
	}
	return ResolveConfigValue(cred.Key, mergeEnvMaps(cred.Env, extraEnv))
}

// Read returns the active credential for providerID (resolving non-command api_key values).
func (s *AuthStorage) Read(providerID string, extraEnv map[string]string) (Credential, bool) {
	if s == nil {
		return Credential{}, false
	}
	e, ok := s.entry(providerID)
	if !ok {
		return Credential{}, false
	}
	cred := e.active
	if cred.Type == CredentialAPIKey && !strings.HasPrefix(cred.Key, "!") {
		cred.Key = resolveCredentialKey(cred, extraEnv)
	}
	return cred, true
}

// ReadType returns the stored credential of type t for providerID, unresolved, whether or
// not it is the active one.
func (s *AuthStorage) ReadType(providerID string, t CredentialType) (Credential, bool) {
	if s == nil {
		return Credential{}, false
	}
	e, ok := s.entry(providerID)
	if !ok {
		return Credential{}, false
	}
	return e.slot(t)
}

// ResolveKey resolves a usable bearer/API key from auth.json for providerID, if stored.
func (s *AuthStorage) ResolveKey(providerID string, extraEnv map[string]string) (string, bool) {
	if s == nil {
		return "", false
	}
	e, ok := s.entry(providerID)
	if !ok {
		return "", false
	}
	switch e.active.Type {
	case CredentialAPIKey:
		return resolveCredentialKey(e.active, extraEnv), true
	case CredentialOAuth:
		if oauthExpired(e.active) {
			return "", true
		}
		return e.active.Access, true
	default:
		return "", false
	}
}

func oauthExpired(c Credential) bool { return c.Expires > 0 && NowMillis() >= c.Expires }

// HasUsableCredential reports whether auth.json holds a valid API key, non-expired OAuth
// access token, or refreshable OAuth token (with a registered OAuthRefresher) for providerID.
func (s *AuthStorage) HasUsableCredential(providerID string, extraEnv map[string]string) bool {
	if s == nil {
		return false
	}
	e, ok := s.entry(providerID)
	if !ok {
		return false
	}
	switch e.active.Type {
	case CredentialAPIKey:
		return resolveCredentialKey(e.active, extraEnv) != ""
	case CredentialOAuth:
		if !oauthExpired(e.active) {
			return e.active.Access != ""
		}
		return strings.TrimSpace(e.active.Refresh) != "" && s.refresherFor(providerID) != nil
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
	s.reloadIfChanged()
	e, ok := s.entry(providerID)
	if !ok {
		return "", false, nil
	}
	switch e.active.Type {
	case CredentialAPIKey:
		return resolveCredentialKey(e.active, extraEnv), true, nil
	case CredentialOAuth:
		if !oauthExpired(e.active) {
			return e.active.Access, true, nil
		}
		return s.refreshOAuth(ctx, providerID, "")
	default:
		return "", false, nil
	}
}

// ForceRefreshKey refreshes the active OAuth credential for providerID even though it has not
// expired, for use after the server rejects it. It reports false when providerID has no active
// OAuth credential. Concurrent callers share one refresh.
func (s *AuthStorage) ForceRefreshKey(ctx context.Context, providerID string, _ map[string]string) (string, bool, error) {
	if s == nil {
		return "", false, nil
	}
	e, ok := s.entry(providerID)
	if !ok || e.active.Type != CredentialOAuth {
		return "", false, nil
	}
	return s.refreshOAuth(ctx, providerID, e.active.Access)
}

// refreshRejected is ForceRefreshKey for a caller that knows which token was rejected.
func (s *AuthStorage) refreshRejected(ctx context.Context, providerID, rejected string) (string, bool, error) {
	s.reloadIfChanged()
	if e, ok := s.entry(providerID); ok && e.active.Type == CredentialOAuth && e.active.Access != rejected && !oauthExpired(e.active) {
		return e.active.Access, true, nil // already refreshed by someone else
	}
	return s.ForceRefreshKey(ctx, providerID, nil)
}

// refreshOAuth refreshes providerID's OAuth token. rejected is an access token known to be
// unusable despite its expiry; if the stored token is already a different, unexpired one,
// that one is returned without another refresh.
func (s *AuthStorage) refreshOAuth(ctx context.Context, providerID, rejected string) (string, bool, error) {
	if s.coord != nil {
		s.coord.inflight.Add(1)
		defer s.coord.inflight.Done()
	}
	lock := s.coord.refreshLock(providerID)
	lock.Lock()
	defer lock.Unlock()
	if s.fileBacked() {
		// Best effort: refresh tokens may be single-use, so keep sibling processes from
		// spending the same one. Without the lock we still refresh.
		if unlock, err := lockAuthFile(ctx, s.authPath+".refresh.lock"); err == nil {
			defer unlock()
		}
	}
	if err := ctx.Err(); err != nil {
		return "", true, err
	}

	// A concurrent goroutine or sibling process may already have refreshed or signed out.
	_ = s.Reload()
	e, ok := s.entry(providerID)
	if !ok || e.active.Type != CredentialOAuth {
		return "", false, nil
	}
	cred := e.active
	if !oauthExpired(cred) && cred.Access != rejected {
		return cred.Access, true, nil
	}
	state := "has expired"
	if !oauthExpired(cred) {
		state = "was rejected"
	}
	if strings.TrimSpace(cred.Refresh) == "" {
		return "", true, fmt.Errorf("stored OAuth token for %q %s and has no refresh token; please sign in again", providerID, state)
	}
	refresher := s.refresherFor(providerID)
	if refresher == nil {
		return "", true, fmt.Errorf("stored OAuth token for %q %s and no OAuth refresher is registered", providerID, state)
	}
	// Once a refresh starts, detach from short-lived request cancellation so a
	// rotated single-use refresh token is never discarded before persisting to auth.json.
	refreshCtx, cancelRefresh := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer cancelRefresh()
	refreshed, err := refresher(refreshCtx, cloneCredential(cred))
	if err != nil {
		return "", true, err
	}
	refreshed.Type = CredentialOAuth
	if refreshed.Access == "" {
		return "", true, fmt.Errorf("refreshing OAuth token for %q returned no access token", providerID)
	}

	// Store the result only if the credential we refreshed is still the stored one, so a
	// sign-out or new sign-in during the request wins.
	current := ""
	err = s.update(providerID, func(cur authEntry, exists bool) (authEntry, bool, error) {
		stored, has := cur.slot(CredentialOAuth)
		if !exists || !has {
			return authEntry{}, false, ErrCredentialRemoved
		}
		if stored.Refresh != cred.Refresh || stored.Access != cred.Access {
			current = stored.Access
			return cur, true, nil
		}
		current = refreshed.Access
		return cur.replaceSlot(cloneCredential(refreshed)), true, nil
	})
	if errors.Is(err, ErrCredentialRemoved) {
		return "", true, err
	}
	if err != nil {
		return "", true, fmt.Errorf("persisting refreshed OAuth token for %q: %w", providerID, err)
	}
	return current, true, nil
}

// ownsOAuthToken returns the provider whose stored OAuth access token is token, if any.
func (s *AuthStorage) ownsOAuthToken(token string) (string, bool) {
	if s == nil || token == "" {
		return "", false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	for id, e := range s.data {
		if c, ok := e.slot(CredentialOAuth); ok && c.Access == token {
			return id, true
		}
	}
	return "", false
}

// List returns metadata about all stored provider credentials in deterministic order.
func (s *AuthStorage) List() []CredentialInfo {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]CredentialInfo, 0, len(s.data))
	for id, e := range s.data {
		c := e.active
		_, hasKey := e.slot(CredentialAPIKey)
		_, hasOAuth := e.slot(CredentialOAuth)
		out = append(out, CredentialInfo{
			ProviderID: id,
			Type:       c.Type,
			Expires:    c.Expires,
			Expired:    c.Type == CredentialOAuth && oauthExpired(c),
			ClientID:   c.ClientID,
			AccountID:  c.AccountID,
			HasAPIKey:  hasKey,
			HasOAuth:   hasOAuth,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ProviderID < out[j].ProviderID })
	return out
}

// Set stores cred as providerID's active credential and persists it to auth.json (mode 0600)
// if file-backed. A stored credential of the other type is kept but becomes inactive.
func (s *AuthStorage) Set(providerID string, cred Credential) error {
	cred = cloneCredential(cred)
	if cred.Type == "" {
		if cred.Access != "" {
			cred.Type = CredentialOAuth
		} else {
			cred.Type = CredentialAPIKey
		}
	}
	if err := validateCredential(cred); err != nil {
		return fmt.Errorf("storing credential for %q: %w", providerID, err)
	}
	return s.update(providerID, func(cur authEntry, _ bool) (authEntry, bool, error) {
		return cur.with(cred), true, nil
	})
}

// RemoveOAuth signs providerID out of OAuth, keeping (and activating) any stored API key.
func (s *AuthStorage) RemoveOAuth(providerID string) error {
	return s.removeSlot(providerID, CredentialOAuth)
}

// Flush waits for any in-flight OAuth token refreshes and auth.json writes on
// this credential store's coordinator to finish, or until ctx expires.
func (s *AuthStorage) Flush(ctx context.Context) error {
	if s == nil || s.coord == nil {
		return nil
	}
	done := make(chan struct{})
	go func() {
		s.coord.inflight.Wait()
		s.coord.writeMu.Lock()
		s.coord.writeMu.Unlock()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// RemoveAPIKey removes providerID's API key, keeping (and activating) any OAuth sign-in.
func (s *AuthStorage) RemoveAPIKey(providerID string) error {
	return s.removeSlot(providerID, CredentialAPIKey)
}

func (s *AuthStorage) removeSlot(providerID string, t CredentialType) error {
	return s.update(providerID, func(cur authEntry, exists bool) (authEntry, bool, error) {
		if !exists {
			return cur, false, nil
		}
		next, keep := cur.without(t)
		return next, keep, nil
	})
}

// Delete removes every credential stored for providerID and persists auth.json if file-backed.
func (s *AuthStorage) Delete(providerID string) error {
	return s.update(providerID, func(authEntry, bool) (authEntry, bool, error) {
		return authEntry{}, false, nil
	})
}

// update applies fn to providerID's current entry. fn returns the new entry and whether to
// keep it; an error leaves everything unchanged. For file-backed stores the current entry
// comes from disk and all other entries are written back byte for byte.
func (s *AuthStorage) update(providerID string, fn func(cur authEntry, exists bool) (authEntry, bool, error)) error {
	s.coord.writeMu.Lock()
	defer s.coord.writeMu.Unlock()

	if !s.fileBacked() {
		s.mu.Lock()
		defer s.mu.Unlock()
		cur, exists := s.data[providerID]
		next, keep, err := fn(cur, exists)
		if err != nil {
			return err
		}
		if keep {
			if s.data == nil {
				s.data = make(map[string]authEntry)
			}
			s.data[providerID] = next
		} else {
			delete(s.data, providerID)
		}
		return nil
	}

	if err := os.MkdirAll(filepath.Dir(s.authPath), 0o700); err != nil {
		return err
	}
	lockCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	unlock, err := lockAuthFile(lockCtx, s.authPath+".lock")
	if err != nil {
		return fmt.Errorf("locking auth.json: %w", err)
	}
	defer unlock()

	raw, err := readAuthFile(s.authPath)
	if err != nil {
		// Never overwrite a file we could not understand.
		return err
	}
	var cur authEntry
	exists := false
	if msg, ok := raw[providerID]; ok {
		if parsed, perr := parseAuthEntry(msg); perr == nil {
			cur, exists = parsed, true
		}
	}
	next, keep, err := fn(cur, exists)
	if err != nil {
		if errors.Is(err, ErrCredentialRemoved) {
			s.adopt(raw, stampOf(s.authPath))
		}
		return err
	}
	if keep {
		msg, merr := next.marshal()
		if merr != nil {
			return merr
		}
		raw[providerID] = msg
	} else {
		delete(raw, providerID)
	}
	// Keep the in-memory result even if the write fails: a rotated refresh token exists
	// nowhere else.
	werr := writeAuthFile(s.authPath, raw)
	s.adopt(raw, stampOf(s.authPath))
	return werr
}

// writeAuthFile replaces path atomically with mode 0600.
func writeAuthFile(path string, entries map[string]json.RawMessage) error {
	b, err := json.MarshalIndent(entries, "", "  ")
	if err != nil {
		return err
	}
	// Write through a symlinked auth.json instead of replacing the link.
	target := normalizeAuthPath(path)
	tmp, err := os.CreateTemp(filepath.Dir(target), ".auth-*.tmp") // created 0600
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name()) // no-op after a successful rename
	_, err = tmp.Write(append(b, '\n'))
	if err == nil {
		err = tmp.Chmod(0o600)
	}
	if err == nil {
		err = tmp.Sync()
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp.Name(), target)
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

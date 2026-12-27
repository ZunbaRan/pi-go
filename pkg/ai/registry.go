package ai

import (
	"cmp"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
)

// APIDriver implements a wire protocol (e.g. "openai-completions", "openai-responses",
// "openai-codex-responses", "antigravity-acp", etc.).
type APIDriver interface {
	API() string
	Stream(ctx context.Context, model Model, transcript TranscriptContext, opts StreamOptions) *EventStream
}

// SessionCloser is optionally implemented by stateful APIDrivers (such as ACP subprocess drivers)
// to release per-session resources when a SessionRuntime closes.
type SessionCloser interface {
	CloseSession(sessionID string)
}

// Provider defines a pluggable model provider (e.g. "deepseek", "openai", "antigravity", or custom entries from models.json).
type Provider struct {
	ID         string
	Name       string
	BaseURL    string
	API        string
	EnvKeys    []string          // Environment variable names checked in order (e.g. ["DEEPSEEK_API_KEY"])
	StaticKey  string            // Optional literal/resolved key from models.json
	AuthHeader *bool             // When false, omits Authorization: Bearer and treats auth as configured
	Headers    map[string]string // Optional provider-level headers
	// SessionHeader optionally names a header that carries the session ID, for providers that
	// route by conversation. A random ID is sent when the caller has none.
	SessionHeader string
	Models        []Model
	ResolveKey    func(env map[string]string) string
	HasAuth       func(env map[string]string) bool // Optional non-key auth probe (e.g. official agy acp CLI sign-in)
}

// APIKey resolves the API key for this provider from opts, env map, or os.Getenv.
func (p *Provider) APIKey(explicit string, env map[string]string) string {
	if explicit != "" {
		return explicit
	}
	if p.ResolveKey != nil {
		if k := p.ResolveKey(env); k != "" {
			return k
		}
	}
	for _, name := range p.EnvKeys {
		if v := lookupEnv(name, env); v != "" {
			return v
		}
	}
	if p.StaticKey != "" {
		return ResolveConfigValue(p.StaticKey, env)
	}
	return ""
}

func lookupEnv(key string, env map[string]string) string {
	if env != nil {
		if v, ok := env[key]; ok && v != "" {
			return v
		}
	}
	return os.Getenv(key)
}

// ResolveConfigValue resolves Pi config values:
// - "!command" executes a shell command and trims stdout (5s limit, briefly cached)
// - "${VAR}" expands environment variables inline
// - "UPPER_SNAKE_NAME" checks env first, else returns literal value.
func ResolveConfigValue(raw string, env map[string]string) string {
	if raw == "" {
		return ""
	}
	if strings.HasPrefix(raw, "!") && len(raw) > 1 {
		return resolveCommandValue(raw[1:], env)
	}
	if strings.Contains(raw, "${") {
		return ExpandEnvPlaceholders(raw, env)
	}
	if isEnvVarName(raw) {
		if v := lookupEnv(raw, env); v != "" {
			return v
		}
	}
	return raw
}

// ExpandEnvPlaceholders expands ${VAR} placeholders using env and os.Getenv.
func ExpandEnvPlaceholders(s string, env map[string]string) string {
	var out strings.Builder
	for i := 0; i < len(s); {
		idx := strings.Index(s[i:], "${")
		if idx < 0 {
			out.WriteString(s[i:])
			break
		}
		out.WriteString(s[i : i+idx])
		start := i + idx + 2
		end := strings.IndexByte(s[start:], '}')
		if end < 0 {
			out.WriteString(s[i+idx:])
			break
		}
		varName := s[start : start+end]
		out.WriteString(lookupEnv(varName, env))
		i = start + end + 1
	}
	return out.String()
}

func isEnvVarName(s string) bool {
	if len(s) < 2 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9' && i > 0) || c == '_') {
			return false
		}
	}
	return strings.Contains(s, "_")
}

// Registry manages registered APIDrivers, Providers, AuthStorage, and VirtualModels.
type Registry struct {
	mu            sync.RWMutex
	drivers       map[string]APIDriver
	providers     map[string]*Provider
	order         []string
	authStorage   *AuthStorage
	virtualModels map[string][]VirtualModelDefinition
	oauthOrigins  map[string][]string // extra origins allowed by AllowOAuthOrigin
}

// NewRegistry creates an empty Registry.
func NewRegistry() *Registry {
	return &Registry{
		drivers:       make(map[string]APIDriver),
		providers:     make(map[string]*Provider),
		virtualModels: make(map[string][]VirtualModelDefinition),
	}
}

// Clone creates an independent copy of r so per-session models.json overrides
// never pollute global state.
func (r *Registry) Clone() *Registry {
	r.mu.RLock()
	defer r.mu.RUnlock()
	cp := NewRegistry()
	cp.authStorage = r.authStorage.Clone()
	for k, d := range r.drivers {
		cp.drivers[k] = d
	}
	for _, id := range r.order {
		if p, ok := r.providers[id]; ok {
			pCopy := *p
			pCopy.EnvKeys = append([]string(nil), p.EnvKeys...)
			pCopy.Models = append([]Model(nil), p.Models...)
			if p.AuthHeader != nil {
				pCopy.AuthHeader = BoolPtr(*p.AuthHeader)
			}
			if p.Headers != nil {
				pCopy.Headers = make(map[string]string, len(p.Headers))
				for hk, hv := range p.Headers {
					pCopy.Headers[hk] = hv
				}
			}
			cp.providers[id] = &pCopy
			cp.order = append(cp.order, id)
		}
	}
	for prov, defs := range r.virtualModels {
		cp.virtualModels[prov] = append([]VirtualModelDefinition(nil), defs...)
	}
	if len(r.oauthOrigins) > 0 {
		cp.oauthOrigins = make(map[string][]string, len(r.oauthOrigins))
		for id, origins := range r.oauthOrigins {
			cp.oauthOrigins[id] = slices.Clone(origins)
		}
	}
	return cp
}

// SetAuthStorage attaches an AuthStorage (<agentDir>/auth.json) to r.
func (r *Registry) SetAuthStorage(store *AuthStorage) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.authStorage = store
}

// AuthStorage returns the attached AuthStorage, if any.
func (r *Registry) AuthStorage() *AuthStorage {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.authStorage
}

// RegisterAPIDriver registers or replaces a protocol driver.
func (r *Registry) RegisterAPIDriver(d APIDriver) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.drivers[d.API()] = d
}

// CloseSession notifies stateful APIDrivers that sessionID has ended.
func (r *Registry) CloseSession(sessionID string) {
	if r == nil || strings.TrimSpace(sessionID) == "" {
		return
	}
	r.mu.RLock()
	drivers := make([]APIDriver, 0, len(r.drivers))
	for _, d := range r.drivers {
		drivers = append(drivers, d)
	}
	r.mu.RUnlock()
	for _, d := range drivers {
		if sc, ok := d.(SessionCloser); ok {
			sc.CloseSession(sessionID)
		}
	}
}

// Close shuts down any io.Closer APIDrivers owned by r.
func (r *Registry) Close() error {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	drivers := make([]APIDriver, 0, len(r.drivers))
	for _, d := range r.drivers {
		drivers = append(drivers, d)
	}
	r.mu.RUnlock()
	var firstErr error
	for _, d := range drivers {
		if c, ok := d.(interface{ Close() error }); ok {
			if err := c.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	}
	return firstErr
}

// RegisterProvider registers or replaces a model provider plugin.
func (r *Registry) RegisterProvider(p Provider) {
	r.mu.Lock()
	defer r.mu.Unlock()
	normModels := make([]Model, len(p.Models))
	for i, m := range p.Models {
		if m.Provider == "" {
			m.Provider = p.ID
		}
		if m.API == "" {
			m.API = p.API
		}
		if m.BaseURL == "" {
			m.BaseURL = p.BaseURL
		}
		if m.Name == "" {
			m.Name = m.ID
		}
		if len(m.Input) == 0 {
			m.Input = []string{"text"}
		}
		if p.AuthHeader != nil && (m.Compat == nil || m.Compat.AuthHeader == nil) {
			m.Compat = MergeCompat(&Compat{AuthHeader: BoolPtr(*p.AuthHeader)}, m.Compat)
		}
		normModels[i] = m
	}
	p.Models = normModels
	if _, exists := r.providers[p.ID]; !exists {
		r.order = append(r.order, p.ID)
	}
	cp := p
	r.providers[p.ID] = &cp
}

// UnregisterProvider removes a dynamically registered provider by ID.
func (r *Registry) UnregisterProvider(id string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.providers, id)
	for i, existing := range r.order {
		if existing == id {
			r.order = append(r.order[:i], r.order[i+1:]...)
			break
		}
	}
}

// RegisterVirtualModel registers or replaces a virtual router model under def.Provider.
func (r *Registry) RegisterVirtualModel(def VirtualModelDefinition) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.virtualModels == nil {
		r.virtualModels = make(map[string][]VirtualModelDefinition)
	}
	list := r.virtualModels[def.Provider]
	replaced := false
	for i, existing := range list {
		if existing.ID == def.ID {
			list[i] = def
			replaced = true
			break
		}
	}
	if !replaced {
		list = append(list, def)
	}
	r.virtualModels[def.Provider] = list
}

// UnregisterVirtualModel removes a virtual model by provider and ID.
func (r *Registry) UnregisterVirtualModel(providerID, modelID string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	list := r.virtualModels[providerID]
	for i, existing := range list {
		if existing.ID == modelID {
			r.virtualModels[providerID] = append(list[:i], list[i+1:]...)
			if len(r.virtualModels[providerID]) == 0 {
				delete(r.virtualModels, providerID)
			}
			return
		}
	}
}

// VirtualModel looks up a registered VirtualModelDefinition.
func (r *Registry) VirtualModel(providerID, modelID string) (VirtualModelDefinition, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	for _, d := range r.virtualModels[providerID] {
		if d.ID == modelID {
			return d, true
		}
	}
	return VirtualModelDefinition{}, false
}

func (r *Registry) modelsForProviderLocked(providerID string) []Model {
	var out []Model
	if p, ok := r.providers[providerID]; ok {
		out = append(out, p.Models...)
	}
	for _, vm := range r.virtualModels[providerID] {
		out = append(out, vm.ToCatalogModel())
	}
	return out
}

func (r *Registry) orderedProviderIDsLocked() []string {
	seen := make(map[string]bool, len(r.order)+len(r.virtualModels))
	out := make([]string, 0, len(r.order)+len(r.virtualModels))
	for _, id := range r.order {
		seen[id] = true
		out = append(out, id)
	}
	var extra []string
	for prov := range r.virtualModels {
		if !seen[prov] {
			extra = append(extra, prov)
		}
	}
	sort.Strings(extra)
	return append(out, extra...)
}

func (r *Registry) resolveKeyLocked(providerID, explicit string, env map[string]string) string {
	if explicit != "" {
		return explicit
	}
	if r.authStorage != nil {
		if k, hasStored := r.authStorage.ResolveKey(providerID, env); hasStored {
			return k
		}
	}
	if p, ok := r.providers[providerID]; ok {
		return p.APIKey("", env)
	}
	return ""
}

func (r *Registry) providerHasAuthLocked(providerID string, env map[string]string) bool {
	if r.authStorage != nil && r.authStorage.HasUsableCredential(providerID, env) {
		return true
	}
	if r.resolveKeyLocked(providerID, "", env) != "" {
		return true
	}
	if p, ok := r.providers[providerID]; ok && p != nil {
		if len(p.Headers) > 0 {
			return true
		}
		if p.AuthHeader != nil && !*p.AuthHeader {
			return true
		}
		if p.HasAuth != nil && p.HasAuth(env) {
			return true
		}
	}
	if len(r.virtualModels[providerID]) > 0 {
		return true
	}
	return false
}

// HasConfiguredAuth reports whether providerID has credentials via auth.json, env, StaticKey, headers, authHeader:false, HasAuth, or virtual models.
func (r *Registry) HasConfiguredAuth(providerID string, env map[string]string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.providerHasAuthLocked(providerID, env)
}

// Provider returns a registered provider by ID.
func (r *Registry) Provider(id string) (*Provider, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	p, ok := r.providers[id]
	if !ok {
		return nil, false
	}
	cp := *p
	return &cp, true
}

// ResolveModel looks up (provider, modelID); if provider is empty, searches all providers (including virtual models).
func (r *Registry) ResolveModel(providerID, modelID string) (Model, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if providerID != "" {
		models := r.modelsForProviderLocked(providerID)
		if len(models) == 0 {
			return Model{}, false
		}
		if modelID == "" {
			return models[0], true
		}
		for _, m := range models {
			if m.ID == modelID {
				return m, true
			}
		}
		return Model{}, false
	}
	for _, id := range r.orderedProviderIDsLocked() {
		models := r.modelsForProviderLocked(id)
		if modelID == "" && len(models) > 0 {
			return models[0], true
		}
		for _, m := range models {
			if m.ID == modelID {
				return m, true
			}
		}
	}
	return Model{}, false
}

// AllModels returns all models across registered providers (and virtual models) in deterministic order.
func (r *Registry) AllModels() []Model {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []Model
	for _, id := range r.orderedProviderIDsLocked() {
		out = append(out, r.modelsForProviderLocked(id)...)
	}
	return out
}

// AvailableModels returns models whose provider has configured auth (auth.json, env, StaticKey, headers, authHeader:false, HasAuth, or virtual models).
func (r *Registry) AvailableModels(env map[string]string) []Model {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []Model
	for _, id := range r.orderedProviderIDsLocked() {
		if r.providerHasAuthLocked(id, env) {
			out = append(out, r.modelsForProviderLocked(id)...)
		}
	}
	if len(out) == 0 {
		// Fall back to all registered models when running before key setup so get_state / set_model work.
		for _, id := range r.orderedProviderIDsLocked() {
			out = append(out, r.modelsForProviderLocked(id)...)
		}
	}
	return out
}

// ResolveAPIKey resolves the API key for providerID (explicit -> auth.json -> env -> models.json).
func (r *Registry) ResolveAPIKey(providerID, explicit string, env map[string]string) string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.resolveKeyLocked(providerID, explicit, env)
}

// errorStream returns a finished stream carrying a single error event.
func errorStream(model Model, message string) *EventStream {
	s := NewEventStream(4)
	errMsg := Message{
		Role:            RoleAssistant,
		Content:         []ContentBlock{},
		ContentIsBlocks: true,
		API:             model.API,
		Provider:        model.Provider,
		Model:           model.ID,
		StopReason:      StopError,
		ErrorMessage:    message,
		Timestamp:       NowMillis(),
	}
	s.Push(AssistantMessageEvent{Type: AssistantEventError, Reason: StopError, Error: &errMsg})
	s.End(&errMsg)
	return s
}

// Stream dispatches a model stream request through the registered APIDriver (routing virtual models if needed).
func (r *Registry) Stream(ctx context.Context, model Model, transcript TranscriptContext, opts StreamOptions) *EventStream {
	origProvider := model.Provider
	wasVirtual := model.API == VirtualModelAPI
	if wasVirtual {
		vm, hasVM := r.VirtualModel(model.Provider, model.ID)
		if !hasVM || vm.Route == nil {
			return errorStream(model, fmt.Sprintf("Virtual model %s/%s has no registered router", model.Provider, model.ID))
		}
		routed, err := vm.Route(ctx, ModelRouteRequest{
			Model:         model,
			ThinkingLevel: opts.Reasoning,
			Reason:        RouteReasonDirect,
			Messages:      transcript.Messages,
		})
		if err != nil {
			return errorStream(model, err.Error())
		}
		model = routed.Model
		if routed.ThinkingLevel != "" {
			opts.Reasoning = routed.ThinkingLevel
		}
	}

	r.mu.RLock()
	if wasVirtual && model.Provider != origProvider && opts.APIKey != "" {
		if origKey := r.resolveKeyLocked(origProvider, "", opts.Env); origKey != "" && opts.APIKey == origKey {
			opts.APIKey = ""
		}
	}
	driver, ok := r.drivers[model.API]
	var provCopy *Provider
	if p := r.providers[model.Provider]; p != nil {
		cp := *p
		provCopy = &cp
	}
	authStore := r.authStorage
	allowedOrigins := r.oauthOrigins
	r.mu.RUnlock()

	if !ok {
		return errorStream(model, fmt.Sprintf("No API driver registered for %q", model.API))
	}
	if model.BaseURL == "" && provCopy != nil {
		model.BaseURL = provCopy.BaseURL
	}

	// Callers often resolve the key first and pass it in. A stored OAuth token arriving that
	// way gets the same origin check and refresh handling as one resolved here.
	if owner, owned := authStore.ownsOAuthToken(opts.APIKey); owned {
		if owner != model.Provider {
			if !oauthOriginAllowed(owner, model.BaseURL, allowedOrigins[owner]) {
				return errorStream(model, oauthOriginError(owner, model.BaseURL).Error())
			}
		} else {
			opts.APIKey = ""
		}
	}

	usingOAuth := false
	if opts.APIKey == "" {
		resolvedKey := ""
		if authStore != nil {
			stored, hasOAuth := authStore.Read(model.Provider, opts.Env)
			hasOAuth = hasOAuth && stored.Type == CredentialOAuth
			if hasOAuth && !oauthOriginAllowed(model.Provider, model.BaseURL, allowedOrigins[model.Provider]) {
				// The endpoint was overridden: only a key configured for it may be used.
				if provCopy != nil {
					resolvedKey = provCopy.APIKey("", opts.Env)
				}
				if resolvedKey == "" {
					return errorStream(model, oauthOriginError(model.Provider, model.BaseURL).Error())
				}
			} else {
				key, hasStored, refreshErr := authStore.ResolveOrRefreshKey(ctx, model.Provider, opts.Env)
				if refreshErr != nil {
					// If an ambient env or StaticKey fallback exists, allow it; otherwise surface the refresh failure cleanly.
					if provCopy != nil {
						resolvedKey = provCopy.APIKey("", opts.Env)
					}
					if resolvedKey == "" {
						return errorStream(model, fmt.Sprintf("OAuth token refresh failed for %s: %v", model.Provider, refreshErr))
					}
				} else if hasStored {
					resolvedKey = key
					owner, owned := authStore.ownsOAuthToken(key)
					usingOAuth = owned && owner == model.Provider
					if usingOAuth && !oauthOriginAllowed(owner, model.BaseURL, allowedOrigins[owner]) {
						return errorStream(model, oauthOriginError(owner, model.BaseURL).Error())
					}
				}
			}
		}
		if resolvedKey == "" && provCopy != nil {
			resolvedKey = provCopy.APIKey("", opts.Env)
		}
		opts.APIKey = resolvedKey
	}
	if provCopy != nil {
		if provCopy.AuthHeader != nil && (model.Compat == nil || model.Compat.AuthHeader == nil) {
			model.Compat = MergeCompat(&Compat{AuthHeader: BoolPtr(*provCopy.AuthHeader)}, model.Compat)
		}
		if len(provCopy.Headers) > 0 {
			merged := make(map[string]string, len(provCopy.Headers)+len(opts.Headers))
			for k, v := range provCopy.Headers {
				merged[k] = ExpandEnvPlaceholders(v, opts.Env)
			}
			for k, v := range opts.Headers {
				merged[k] = v
			}
			opts.Headers = merged
		}
		if h := provCopy.SessionHeader; h != "" {
			id := strings.TrimSpace(opts.SessionID)
			if id == "" {
				id = rand.Text()
			}
			merged := map[string]string{h: id}
			for k, v := range opts.Headers {
				merged[k] = v
			}
			opts.Headers = merged
		}
	}
	if usingOAuth {
		return streamWithOAuthRetry(ctx, driver, authStore, model, transcript, opts)
	}
	return driver.Stream(ctx, model, transcript, opts)
}

// streamWithOAuthRetry runs one request with a stored OAuth token. If the server answers 401
// before any content, it refreshes the token and retries exactly once.
func streamWithOAuthRetry(ctx context.Context, driver APIDriver, store *AuthStorage, model Model, transcript TranscriptContext, opts StreamOptions) *EventStream {
	out := NewEventStream(0)
	go func() {
		first := driver.Stream(ctx, model, transcript, opts)
		var held []AssistantMessageEvent
		committed := false
		for ev := range first.Events() {
			if !committed && (ev.Type == AssistantEventStart || ev.Type == AssistantEventError) {
				held = append(held, ev)
				continue
			}
			committed = true
			for _, h := range held {
				out.Push(h)
			}
			held = nil
			out.Push(ev)
		}
		result := first.Result()
		if !committed && result.StopReason == StopError && isUnauthorizedError(result.ErrorMessage) && ctx.Err() == nil {
			key, _, err := store.refreshRejected(ctx, model.Provider, opts.APIKey)
			if err == nil && key != "" && key != opts.APIKey {
				retry := opts
				retry.APIKey = key
				second := driver.Stream(ctx, model, transcript, retry)
				for ev := range second.Events() {
					out.Push(ev)
				}
				final := second.Result()
				out.End(&final)
				return
			}
			if err != nil {
				result.ErrorMessage += fmt.Sprintf(" (token refresh also failed: %v)", err)
				for i := range held {
					if held[i].Type == AssistantEventError {
						held[i].Error = &result
					}
				}
			}
		}
		for _, h := range held {
			out.Push(h)
		}
		out.End(&result)
	}()
	return out
}

// MergeCompat merges base and override Compat structs field-by-field (override wins on non-nil/non-empty).
func MergeCompat(base, override *Compat) *Compat {
	if base == nil && override == nil {
		return nil
	}
	var out Compat
	if base != nil {
		out = *base
	}
	if override != nil {
		if override.SupportsStore != nil {
			out.SupportsStore = override.SupportsStore
		}
		if override.SupportsDeveloperRole != nil {
			out.SupportsDeveloperRole = override.SupportsDeveloperRole
		}
		if override.SupportsReasoningEffort != nil {
			out.SupportsReasoningEffort = override.SupportsReasoningEffort
		}
		if override.SupportsUsageInStreaming != nil {
			out.SupportsUsageInStreaming = override.SupportsUsageInStreaming
		}
		if override.SupportsFinishReason != nil {
			out.SupportsFinishReason = override.SupportsFinishReason
		}
		if override.MaxTokensField != "" {
			out.MaxTokensField = override.MaxTokensField
		}
		if override.RequiresToolResultName != nil {
			out.RequiresToolResultName = override.RequiresToolResultName
		}
		if override.RequiresAssistantAfterToolResult != nil {
			out.RequiresAssistantAfterToolResult = override.RequiresAssistantAfterToolResult
		}
		if override.RequiresThinkingAsText != nil {
			out.RequiresThinkingAsText = override.RequiresThinkingAsText
		}
		if override.RequiresReasoningContentOnAssistantMessages != nil {
			out.RequiresReasoningContentOnAssistantMessages = override.RequiresReasoningContentOnAssistantMessages
		}
		if override.ThinkingFormat != "" {
			out.ThinkingFormat = override.ThinkingFormat
		}
		if override.SupportsStrictMode != nil {
			out.SupportsStrictMode = override.SupportsStrictMode
		}
		if override.SupportsMidConvoSystemMessages != nil {
			out.SupportsMidConvoSystemMessages = override.SupportsMidConvoSystemMessages
		}
		if override.SupportsMidConvoToolAdditions != nil {
			out.SupportsMidConvoToolAdditions = override.SupportsMidConvoToolAdditions
		}
		if override.SessionAffinityFormat != "" {
			out.SessionAffinityFormat = override.SessionAffinityFormat
		}
		if override.SupportsLongCacheRetention != nil {
			out.SupportsLongCacheRetention = override.SupportsLongCacheRetention
		}
		if override.SupportsExplicitPromptCacheMode != nil {
			out.SupportsExplicitPromptCacheMode = override.SupportsExplicitPromptCacheMode
		}
		if override.SupportsMaxOutputTokens != nil {
			out.SupportsMaxOutputTokens = override.SupportsMaxOutputTokens
		}
		if override.SupportsOpenAIGrammarTools != nil {
			out.SupportsOpenAIGrammarTools = override.SupportsOpenAIGrammarTools
		}
		if override.SupportsAdditionalTools != nil {
			out.SupportsAdditionalTools = override.SupportsAdditionalTools
		}
		if override.SupportsToolSearch != nil {
			out.SupportsToolSearch = override.SupportsToolSearch
		}
		if override.AuthHeader != nil {
			out.AuthHeader = override.AuthHeader
		}
	}
	return &out
}

// StripJSONComments removes UTF-8 BOM, // line comments, /* */ block comments, and trailing commas
// outside of JSON string literals so JSONC config files parse cleanly with encoding/json.
func StripJSONComments(input []byte) []byte {
	s := strings.TrimPrefix(string(input), "\uFEFF")
	var out strings.Builder
	out.Grow(len(s))

	inStr := false
	escaped := false
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inStr {
			out.WriteByte(c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		if c == '"' {
			inStr = true
			out.WriteByte(c)
			continue
		}
		if c == '/' && i+1 < len(s) {
			if s[i+1] == '/' {
				i += 2
				for i < len(s) && s[i] != '\n' {
					i++
				}
				if i < len(s) {
					out.WriteByte('\n')
				}
				continue
			}
			if s[i+1] == '*' {
				i += 2
				for i+1 < len(s) && !(s[i] == '*' && s[i+1] == '/') {
					if s[i] == '\n' {
						out.WriteByte('\n')
					}
					i++
				}
				i++ // skip '/'
				continue
			}
		}
		out.WriteByte(c)
	}
	return []byte(out.String())
}

var datedModelSuffixRe = regexp.MustCompile(`-\d{8}$`)

func isModelAlias(id string) bool {
	return strings.HasSuffix(id, "-latest") || !datedModelSuffixRe.MatchString(id)
}

// FuzzyMatchModels filters models matching query against ID, Name, or Label (case-insensitive).
func FuzzyMatchModels(query string, models []Model) []Model {
	low := strings.ToLower(strings.TrimSpace(query))
	if low == "" {
		return nil
	}
	var out []Model
	for _, m := range models {
		if strings.Contains(strings.ToLower(m.ID), low) ||
			strings.Contains(strings.ToLower(m.Name), low) ||
			(m.Label != "" && strings.Contains(strings.ToLower(m.Label), low)) {
			out = append(out, m)
		}
	}
	return out
}

// BestFuzzyModelMatch selects the highest-priority model from fuzzy matches:
// 1. Lowest Rank (default 0)
// 2. Non-dated aliases (or -latest) over dated snapshots (-YYYYMMDD)
// 3. Lexicographically latest ID (descending)
func BestFuzzyModelMatch(matches []Model) (Model, bool) {
	if len(matches) == 0 {
		return Model{}, false
	}
	lowestRank := matches[0].Rank
	for _, m := range matches[1:] {
		if m.Rank < lowestRank {
			lowestRank = m.Rank
		}
	}
	ranked := make([]Model, 0, len(matches))
	for _, m := range matches {
		if m.Rank == lowestRank {
			ranked = append(ranked, m)
		}
	}
	aliases := make([]Model, 0, len(ranked))
	for _, m := range ranked {
		if isModelAlias(m.ID) {
			aliases = append(aliases, m)
		}
	}
	pool := ranked
	if len(aliases) > 0 {
		pool = aliases
	}
	best := pool[0]
	for _, m := range pool[1:] {
		if m.ID > best.ID {
			best = m
		}
	}
	return best, true
}

// SortModelsForList sorts models by provider ascending, then Rank ascending, then ID ascending
// (matching pi-coding-agent v1.9.0 --list-models).
func SortModelsForList(models []Model) {
	sort.SliceStable(models, func(i, j int) bool {
		if models[i].Provider != models[j].Provider {
			return models[i].Provider < models[j].Provider
		}
		if models[i].Rank != models[j].Rank {
			return models[i].Rank < models[j].Rank
		}
		return models[i].ID < models[j].ID
	})
}

type modelOverrideJSON struct {
	Name             string            `json:"name"`
	Label            *string           `json:"label"`
	Rank             *int              `json:"rank"`
	Reasoning        *bool             `json:"reasoning"`
	ThinkingLevelMap map[string]any    `json:"thinkingLevelMap"`
	ReasoningEfforts json.RawMessage   `json:"reasoningEfforts"`
	Input            []string          `json:"input"`
	Cost             *ModelCost        `json:"cost"`
	ContextWindow    int               `json:"contextWindow"`
	MaxTokens        int               `json:"maxTokens"`
	Headers          map[string]string `json:"headers"`
	Compat           *Compat           `json:"compat"`
}

// modelsJSONFile matches Pi's <agentDir>/models.json schema (including provider-level compat, authHeader, reasoningEfforts & modelOverrides).
type modelsJSONFile struct {
	Providers map[string]struct {
		Name           string                       `json:"name"`
		BaseURL        string                       `json:"baseUrl"`
		API            string                       `json:"api"`
		APIKey         string                       `json:"apiKey"`
		AuthHeader     *bool                        `json:"authHeader"`
		Headers        map[string]string            `json:"headers"`
		Compat         *Compat                      `json:"compat"`
		ModelOverrides map[string]modelOverrideJSON `json:"modelOverrides"`
		Models         []struct {
			ID               string            `json:"id"`
			Name             string            `json:"name"`
			Label            string            `json:"label"`
			Rank             *int              `json:"rank"`
			API              string            `json:"api"`
			BaseURL          string            `json:"baseUrl"`
			Reasoning        *bool             `json:"reasoning"`
			ThinkingLevelMap map[string]any    `json:"thinkingLevelMap"`
			ReasoningEfforts json.RawMessage   `json:"reasoningEfforts"`
			Input            []string          `json:"input"`
			Cost             *ModelCost        `json:"cost"`
			ContextWindow    int               `json:"contextWindow"`
			MaxTokens        int               `json:"maxTokens"`
			Headers          map[string]string `json:"headers"`
			Compat           *Compat           `json:"compat"`
		} `json:"models"`
	} `json:"providers"`
}

// parseReasoningEfforts converts either an array of supported levels (e.g. ["low","medium","high"])
// or a map (e.g. {"low":"low","xhigh":"xhigh"}) into a ThinkingLevelMap compatible with Pi.
func parseReasoningEfforts(raw json.RawMessage) map[string]any {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil
	}
	if strings.HasPrefix(trimmed, "[") {
		var list []string
		if err := json.Unmarshal(raw, &list); err != nil || len(list) == 0 {
			return nil
		}
		allowed := make(map[string]bool, len(list))
		for _, item := range list {
			if s := strings.ToLower(strings.TrimSpace(item)); s != "" {
				allowed[s] = true
			}
		}
		out := make(map[string]any, len(AllThinkingLevels))
		for _, lvl := range AllThinkingLevels {
			k := string(lvl)
			if allowed[k] {
				if lvl == ThinkingOff {
					out[k] = "none"
				} else {
					out[k] = k
				}
			} else if lvl != ThinkingOff {
				out[k] = nil
			}
		}
		return out
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err == nil && len(m) > 0 {
		return m
	}
	return nil
}

func isNativeOpenAIBaseURL(baseURL string) bool {
	low := strings.ToLower(strings.TrimSpace(baseURL))
	return strings.Contains(low, "api.openai.com") || strings.Contains(low, ".openai.azure.com")
}

// CustomCompatDefaults returns safe compatibility defaults for custom third-party
// OpenAI-compatible endpoints (matching DS-Bot's CUSTOM_COMPAT), preventing 400 rejections
// on gateways that do not support OpenAI's "developer" role or "store" field unless explicitly overridden.
func CustomCompatDefaults(api, baseURL string) *Compat {
	if isNativeOpenAIBaseURL(baseURL) {
		return nil
	}
	switch api {
	case "openai-responses":
		return &Compat{
			SupportsStore:         BoolPtr(false),
			SupportsDeveloperRole: BoolPtr(false),
		}
	case "openai-completions":
		return &Compat{
			SupportsStore:         BoolPtr(false),
			SupportsDeveloperRole: BoolPtr(false),
			MaxTokensField:        "max_tokens",
		}
	default:
		return nil
	}
}

func mergeThinkingMap(base, override map[string]any) map[string]any {
	if len(base) == 0 && len(override) == 0 {
		return nil
	}
	out := make(map[string]any, len(base)+len(override))
	for k, v := range base {
		out[k] = v
	}
	for k, v := range override {
		out[k] = v
	}
	return out
}

func applyModelOverride(m Model, ov modelOverrideJSON) Model {
	if ov.Name != "" {
		m.Name = ov.Name
	}
	if ov.Label != nil {
		m.Label = *ov.Label
	}
	if ov.Rank != nil {
		m.Rank = *ov.Rank
	}
	if ov.Reasoning != nil {
		m.Reasoning = *ov.Reasoning
	}
	if eff := parseReasoningEfforts(ov.ReasoningEfforts); len(eff) > 0 {
		m.ThinkingLevelMap = mergeThinkingMap(m.ThinkingLevelMap, eff)
		if ov.Reasoning == nil {
			m.Reasoning = true
		}
	}
	if len(ov.ThinkingLevelMap) > 0 {
		m.ThinkingLevelMap = mergeThinkingMap(m.ThinkingLevelMap, ov.ThinkingLevelMap)
	}
	if len(ov.Input) > 0 {
		m.Input = ov.Input
	}
	if ov.Cost != nil {
		m.Cost = *ov.Cost
	}
	if ov.ContextWindow > 0 {
		m.ContextWindow = ov.ContextWindow
	}
	if ov.MaxTokens > 0 {
		m.MaxTokens = ov.MaxTokens
	}
	if len(ov.Headers) > 0 {
		if m.Headers == nil {
			m.Headers = make(map[string]string, len(ov.Headers))
		}
		for k, v := range ov.Headers {
			m.Headers[k] = v
		}
	}
	m.Compat = MergeCompat(m.Compat, ov.Compat)
	return m
}

// LoadModelsJSON loads custom/override providers from a Pi models.json file.
func (r *Registry) LoadModelsJSON(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	var parsed modelsJSONFile
	if err := json.Unmarshal(StripJSONComments(data), &parsed); err != nil {
		return fmt.Errorf("parsing %s: %w", path, err)
	}
	ids := make([]string, 0, len(parsed.Providers))
	for id := range parsed.Providers {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	var problems []error
	for _, id := range ids {
		cfg := parsed.Providers[id]
		existing, hasExisting := r.Provider(id)
		api := cfg.API
		if api == "" && hasExisting {
			api = existing.API
		}
		if api == "" {
			api = "openai-completions"
		}
		baseURL := cfg.BaseURL
		if baseURL == "" && hasExisting {
			baseURL = existing.BaseURL
		}
		var models []Model
		existingByID := make(map[string]Model)
		if hasExisting {
			for _, em := range existing.Models {
				if baseURL != "" {
					em.BaseURL = baseURL
				}
				em.Compat = MergeCompat(em.Compat, cfg.Compat)
				if ov, hasOv := cfg.ModelOverrides[em.ID]; hasOv {
					em = applyModelOverride(em, ov)
				}
				existingByID[em.ID] = em
			}
		}
		if hasExisting && len(cfg.Models) == 0 {
			for _, em := range existing.Models {
				models = append(models, existingByID[em.ID])
			}
		} else {
			overridden := make(map[string]bool, len(cfg.Models))
			customModels := make([]Model, 0, len(cfg.Models))
			for _, cm := range cfg.Models {
				prev, hasPrev := existingByID[cm.ID]
				// Settings left out come from the built-in model being overridden, else from
				// what is known about the model ID.
				known := prev
				if !hasPrev {
					known = Model{ID: cm.ID}
					FillModelDefaults(&known)
				}
				ctxWin := cm.ContextWindow
				if ctxWin <= 0 {
					ctxWin = known.ContextWindow
				}
				if ctxWin <= 0 {
					ctxWin = defaultContextWindow
				}
				maxTok := cm.MaxTokens
				if maxTok <= 0 {
					maxTok = min(cmp.Or(known.MaxTokens, defaultMaxTokens), ctxWin)
				}
				input := cm.Input
				if len(input) == 0 {
					input = known.Input
				}
				cost := known.Cost
				if cm.Cost != nil {
					cost = *cm.Cost
				}
				mAPI := cm.API
				if mAPI == "" {
					if hasPrev && prev.API != "" {
						mAPI = prev.API
					} else {
						mAPI = api
					}
				}
				mBase := cm.BaseURL
				if mBase == "" {
					mBase = baseURL
				}
				var baseCompat *Compat
				if hasPrev {
					baseCompat = MergeCompat(prev.Compat, cfg.Compat)
				} else if hasExisting && len(existing.Models) > 0 {
					baseCompat = MergeCompat(existing.Models[0].Compat, cfg.Compat)
				} else {
					baseCompat = MergeCompat(CustomCompatDefaults(mAPI, mBase), cfg.Compat)
				}
				if cfg.AuthHeader != nil {
					baseCompat = MergeCompat(&Compat{AuthHeader: BoolPtr(*cfg.AuthHeader)}, baseCompat)
				}
				compat := MergeCompat(baseCompat, cm.Compat)

				var baseMap map[string]any
				if hasPrev {
					baseMap = prev.ThinkingLevelMap
				}
				effMap := parseReasoningEfforts(cm.ReasoningEfforts)
				tMap := mergeThinkingMap(mergeThinkingMap(baseMap, effMap), cm.ThinkingLevelMap)
				reasoning := known.Reasoning
				if cm.Reasoning != nil {
					reasoning = *cm.Reasoning
				}
				reasoning = reasoning || len(effMap) > 0
				if !hasPrev && reasoning && len(tMap) == 0 {
					tMap = known.ThinkingLevelMap
				}

				label := cm.Label
				if label == "" && hasPrev {
					label = prev.Label
				}
				rank := 0
				if cm.Rank != nil {
					rank = *cm.Rank
				} else if hasPrev {
					rank = prev.Rank
				}

				built := Model{
					ID:               cm.ID,
					Name:             cm.Name,
					Label:            label,
					Rank:             rank,
					API:              mAPI,
					Provider:         id,
					BaseURL:          mBase,
					Reasoning:        reasoning,
					ThinkingLevelMap: tMap,
					Input:            input,
					Cost:             cost,
					ContextWindow:    ctxWin,
					MaxTokens:        maxTok,
					Headers:          cm.Headers,
					Compat:           compat,
				}
				if ov, hasOv := cfg.ModelOverrides[cm.ID]; hasOv {
					built = applyModelOverride(built, ov)
				}
				overridden[cm.ID] = true
				customModels = append(customModels, built)
			}
			if hasExisting {
				for _, em := range existing.Models {
					if overridden[em.ID] {
						for _, cust := range customModels {
							if cust.ID == em.ID {
								models = append(models, cust)
								break
							}
						}
					} else {
						models = append(models, existingByID[em.ID])
					}
				}
				for _, cust := range customModels {
					already := false
					for _, em := range existing.Models {
						if em.ID == cust.ID {
							already = true
							break
						}
					}
					if !already {
						models = append(models, cust)
					}
				}
			} else {
				models = customModels
			}
		}
		var envKeys []string
		if hasExisting {
			envKeys = existing.EnvKeys
		}
		staticKey := cfg.APIKey
		if staticKey == "" && hasExisting {
			staticKey = existing.StaticKey
		}
		provName := cfg.Name
		if provName == "" {
			if hasExisting && existing.Name != "" {
				provName = existing.Name
			} else {
				provName = id
			}
		}
		authHeader := cfg.AuthHeader
		if authHeader == nil && hasExisting && existing.AuthHeader != nil {
			authHeader = BoolPtr(*existing.AuthHeader)
		}
		var hasAuthFn func(map[string]string) bool
		var resolveKeyFn func(map[string]string) string
		if hasExisting {
			hasAuthFn = existing.HasAuth
			resolveKeyFn = existing.ResolveKey
		}
		r.RegisterProvider(Provider{
			ID:         id,
			Name:       provName,
			BaseURL:    baseURL,
			API:        api,
			EnvKeys:    envKeys,
			StaticKey:  staticKey,
			AuthHeader: authHeader,
			Headers:    cfg.Headers,
			Models:     models,
			ResolveKey: resolveKeyFn,
			HasAuth:    hasAuthFn,
		})
	}
	return errors.Join(problems...)
}

// CustomProviderOptions configures a custom OpenAI-compatible provider ("openai-responses" or "openai-completions").
type CustomProviderOptions struct {
	ID         string
	Name       string
	BaseURL    string
	API        string // "openai-responses" or "openai-completions" (default: "openai-responses" if empty)
	APIKey     string
	EnvKeys    []string
	AuthHeader *bool
	Headers    map[string]string
	Compat     *Compat
	Models     []Model
	// LiteralModels uses Models exactly as given. Otherwise unset fields, including a false
	// Reasoning, are filled in from what is known about each model ID.
	LiteralModels bool
}

// NewCustomProvider constructs a Provider for a custom OpenAI Responses or Chat Completions endpoint,
// applying safe third-party gateway defaults (CustomCompatDefaults) unless overridden.
func NewCustomProvider(opts CustomProviderOptions) Provider {
	api := strings.TrimSpace(opts.API)
	if api == "" {
		api = "openai-responses"
	}
	name := strings.TrimSpace(opts.Name)
	if name == "" {
		name = opts.ID
	}
	baseCompat := MergeCompat(CustomCompatDefaults(api, opts.BaseURL), opts.Compat)
	if opts.AuthHeader != nil {
		baseCompat = MergeCompat(&Compat{AuthHeader: BoolPtr(*opts.AuthHeader)}, baseCompat)
	}
	models := make([]Model, len(opts.Models))
	for i, m := range opts.Models {
		if m.API == "" {
			m.API = api
		}
		if m.Provider == "" {
			m.Provider = opts.ID
		}
		if m.BaseURL == "" {
			m.BaseURL = opts.BaseURL
		}
		if !opts.LiteralModels {
			FillModelDefaults(&m)
		}
		if m.ContextWindow <= 0 {
			m.ContextWindow = defaultContextWindow
		}
		if m.MaxTokens <= 0 {
			m.MaxTokens = min(defaultMaxTokens, m.ContextWindow)
		}
		m.Compat = MergeCompat(baseCompat, m.Compat)
		models[i] = m
	}
	return Provider{
		ID:         opts.ID,
		Name:       name,
		BaseURL:    opts.BaseURL,
		API:        api,
		EnvKeys:    slices.Clone(opts.EnvKeys),
		StaticKey:  opts.APIKey,
		AuthHeader: opts.AuthHeader,
		Headers:    opts.Headers,
		Models:     models,
	}
}

package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
)

// APIDriver implements a wire protocol (e.g. "openai-completions", and future
// "anthropic-messages", "openai-responses", "google-generative-ai", etc.).
type APIDriver interface {
	API() string
	Stream(ctx context.Context, model Model, transcript TranscriptContext, opts StreamOptions) *EventStream
}

// Provider defines a pluggable model provider (e.g. "deepseek", or custom entries from models.json).
type Provider struct {
	ID         string
	Name       string
	BaseURL    string
	API        string
	EnvKeys    []string          // Environment variable names checked in order (e.g. ["DEEPSEEK_API_KEY"])
	StaticKey  string            // Optional literal/resolved key from models.json
	Headers    map[string]string // Optional provider-level headers
	Models     []Model
	ResolveKey func(env map[string]string) string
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
// - "!command" executes a shell command and trims stdout
// - "${VAR}" expands environment variables inline
// - "UPPER_SNAKE_NAME" checks env first, else returns literal value.
func ResolveConfigValue(raw string, env map[string]string) string {
	if raw == "" {
		return ""
	}
	if strings.HasPrefix(raw, "!") && len(raw) > 1 {
		command := raw[1:]
		var cmd *exec.Cmd
		extraEnv := make([]string, 0, len(env)+1)
		for k, v := range env {
			extraEnv = append(extraEnv, k+"="+v)
		}
		if runtime.GOOS == "windows" {
			if bashPath, err := exec.LookPath("bash.exe"); err == nil && !strings.Contains(strings.ToLower(bashPath), `\windowsapps\`) {
				const runner = `: "${PI_BASH_COMMAND?pi: the command was not passed in PI_BASH_COMMAND}"; eval -- "unset PI_BASH_COMMAND; $PI_BASH_COMMAND"`
				cmd = exec.Command(bashPath, "-c", runner)
				extraEnv = append(extraEnv, "PI_BASH_COMMAND="+command)
			} else {
				cmd = exec.Command("cmd.exe", "/d", "/s", "/c", command)
			}
		} else {
			cmd = exec.Command("sh", "-c", command)
		}
		if len(extraEnv) > 0 {
			cmd.Env = append(os.Environ(), extraEnv...)
		}
		out, err := cmd.Output()
		if err == nil {
			return strings.TrimSpace(string(out))
		}
		return ""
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

// HasConfiguredAuth reports whether providerID has credentials via auth.json, env, StaticKey, headers, or virtual models.
func (r *Registry) HasConfiguredAuth(providerID string, env map[string]string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.resolveKeyLocked(providerID, "", env) != "" {
		return true
	}
	if p, ok := r.providers[providerID]; ok && len(p.Headers) > 0 {
		return true
	}
	if len(r.virtualModels[providerID]) > 0 {
		return true
	}
	return false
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

// AvailableModels returns models whose provider has configured auth (auth.json, env, StaticKey, headers, or virtual models).
func (r *Registry) AvailableModels(env map[string]string) []Model {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []Model
	for _, id := range r.orderedProviderIDsLocked() {
		p := r.providers[id]
		hasAuth := r.resolveKeyLocked(id, "", env) != "" || (p != nil && len(p.Headers) > 0) || len(r.virtualModels[id]) > 0
		if hasAuth {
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

// Stream dispatches a model stream request through the registered APIDriver (routing virtual models if needed).
func (r *Registry) Stream(ctx context.Context, model Model, transcript TranscriptContext, opts StreamOptions) *EventStream {
	origProvider := model.Provider
	wasVirtual := model.API == VirtualModelAPI
	if wasVirtual {
		vm, hasVM := r.VirtualModel(model.Provider, model.ID)
		if !hasVM || vm.Route == nil {
			s := NewEventStream(4)
			errMsg := Message{
				Role:            RoleAssistant,
				Content:         []ContentBlock{},
				ContentIsBlocks: true,
				API:             model.API,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      StopError,
				ErrorMessage:    fmt.Sprintf("Virtual model %s/%s has no registered router", model.Provider, model.ID),
				Timestamp:       NowMillis(),
			}
			s.Push(AssistantMessageEvent{Type: AssistantEventError, Reason: StopError, Error: &errMsg})
			s.End(&errMsg)
			return s
		}
		routed, err := vm.Route(ctx, ModelRouteRequest{
			Model:         model,
			ThinkingLevel: opts.Reasoning,
			Reason:        RouteReasonDirect,
			Messages:      transcript.Messages,
		})
		if err != nil {
			s := NewEventStream(4)
			errMsg := Message{
				Role:            RoleAssistant,
				Content:         []ContentBlock{},
				ContentIsBlocks: true,
				API:             model.API,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      StopError,
				ErrorMessage:    err.Error(),
				Timestamp:       NowMillis(),
			}
			s.Push(AssistantMessageEvent{Type: AssistantEventError, Reason: StopError, Error: &errMsg})
			s.End(&errMsg)
			return s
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
	prov := r.providers[model.Provider]
	resolvedKey := r.resolveKeyLocked(model.Provider, opts.APIKey, opts.Env)
	r.mu.RUnlock()

	if !ok {
		s := NewEventStream(4)
		errMsg := Message{
			Role:            RoleAssistant,
			Content:         []ContentBlock{},
			ContentIsBlocks: true,
			API:             model.API,
			Provider:        model.Provider,
			Model:           model.ID,
			StopReason:      StopError,
			ErrorMessage:    fmt.Sprintf("No API driver registered for %q", model.API),
			Timestamp:       NowMillis(),
		}
		s.Push(AssistantMessageEvent{Type: AssistantEventError, Reason: StopError, Error: &errMsg})
		s.End(&errMsg)
		return s
	}

	if opts.APIKey == "" {
		opts.APIKey = resolvedKey
	}
	if prov != nil && len(prov.Headers) > 0 {
		merged := make(map[string]string, len(prov.Headers)+len(opts.Headers))
		for k, v := range prov.Headers {
			merged[k] = ExpandEnvPlaceholders(v, opts.Env)
		}
		for k, v := range opts.Headers {
			merged[k] = v
		}
		opts.Headers = merged
	}
	return driver.Stream(ctx, model, transcript, opts)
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
	Input            []string          `json:"input"`
	Cost             *ModelCost        `json:"cost"`
	ContextWindow    int               `json:"contextWindow"`
	MaxTokens        int               `json:"maxTokens"`
	Headers          map[string]string `json:"headers"`
	Compat           *Compat           `json:"compat"`
}

// modelsJSONFile matches Pi's <agentDir>/models.json schema (including provider-level compat & modelOverrides).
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
			Reasoning        bool              `json:"reasoning"`
			ThinkingLevelMap map[string]any    `json:"thinkingLevelMap"`
			Input            []string          `json:"input"`
			Cost             ModelCost         `json:"cost"`
			ContextWindow    int               `json:"contextWindow"`
			MaxTokens        int               `json:"maxTokens"`
			Headers          map[string]string `json:"headers"`
			Compat           *Compat           `json:"compat"`
		} `json:"models"`
	} `json:"providers"`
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
				ctxWin := cm.ContextWindow
				if ctxWin <= 0 {
					if hasPrev && prev.ContextWindow > 0 {
						ctxWin = prev.ContextWindow
					} else {
						ctxWin = 128000
					}
				}
				maxTok := cm.MaxTokens
				if maxTok <= 0 {
					if hasPrev && prev.MaxTokens > 0 {
						maxTok = prev.MaxTokens
					} else {
						maxTok = 16384
					}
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
					baseCompat = prev.Compat
				} else if hasExisting && len(existing.Models) > 0 {
					baseCompat = MergeCompat(existing.Models[0].Compat, cfg.Compat)
				} else {
					baseCompat = cfg.Compat
				}
				compat := MergeCompat(baseCompat, cm.Compat)

				var baseMap map[string]any
				if hasPrev {
					baseMap = prev.ThinkingLevelMap
				}
				tMap := mergeThinkingMap(baseMap, cm.ThinkingLevelMap)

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
					Reasoning:        cm.Reasoning,
					ThinkingLevelMap: tMap,
					Input:            cm.Input,
					Cost:             cm.Cost,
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
		r.RegisterProvider(Provider{
			ID:        id,
			Name:      provName,
			BaseURL:   baseURL,
			API:       api,
			EnvKeys:   envKeys,
			StaticKey: staticKey,
			Headers:   cfg.Headers,
			Models:    models,
		})
	}
	return nil
}

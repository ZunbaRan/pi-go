// Package copilot implements the "github-copilot" APIDriver, which sends each model to the
// Copilot endpoint that serves it, and reads the models an account may use.
//
// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.
package copilot

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/oauth"
	"pi-go/pkg/ai/openai"
)

const (
	// ProviderID and DriverName are both "github-copilot".
	ProviderID = ai.ProviderGitHubCopilot
	DriverName = "github-copilot"
	// DefaultBaseURL is the Copilot API.
	DefaultBaseURL = "https://api.githubcopilot.com"

	// integrationID names the kind of integration. Copilot serves chat only to known ones.
	integrationID = "vscode-chat"
)

// LoginGitHubCopilotDevice signs in with GitHub's device flow. Store the credential under
// ProviderID; it is refreshed automatically from then on.
func LoginGitHubCopilotDevice(ctx context.Context, interaction oauth.Interaction) (ai.Credential, error) {
	return oauth.LoginGitHubCopilotDevice(ctx, interaction, oauth.GitHubCopilotOptions{})
}

// Driver implements ai.APIDriver for GitHub Copilot.
type Driver struct {
	chat      *openai.Driver
	responses *openai.ResponsesDriver
	exchange  oauth.GitHubCopilotOptions
	trusted   func(baseURL string) bool // whether an exchanged token may be sent there

	mu     sync.Mutex
	tokens map[[sha256.Size]byte]ai.Credential
}

// New creates a Copilot driver.
func New() *Driver {
	d := &Driver{
		chat:      openai.New(),
		responses: openai.NewResponses(),
		trusted:   isCopilotHost,
		tokens:    make(map[[sha256.Size]byte]ai.Credential),
	}
	d.chat.Endpoint.API = DriverName
	d.responses.Endpoint.API = DriverName
	return d
}

// API returns "github-copilot".
func (d *Driver) API() string { return DriverName }

func isCopilotHost(baseURL string) bool {
	u, err := url.Parse(baseURL)
	if err != nil || u.Scheme != "https" || u.Port() != "" {
		return false
	}
	host := strings.ToLower(u.Hostname())
	return host == "api.githubcopilot.com" || strings.HasSuffix(host, ".githubcopilot.com")
}

var gptVersion = regexp.MustCompile(`^gpt-(\d+)`)

// UsesResponses reports whether Copilot serves a model at /responses instead of
// /chat/completions: GPT-5 and later, except gpt-5-mini.
func UsesResponses(modelID string) bool {
	id := strings.ToLower(modelID)
	if id == "gpt-5-mini" || strings.HasPrefix(id, "gpt-5-mini-") {
		return false
	}
	m := gptVersion.FindStringSubmatch(id)
	if m == nil {
		return false
	}
	major, err := strconv.Atoi(m[1])
	return err == nil && major >= 5
}

// Stream sends the request to the endpoint that serves the model.
func (d *Driver) Stream(ctx context.Context, model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
	if model.BaseURL == "" {
		model.BaseURL = DefaultBaseURL
	}
	if isGitHubToken(opts.APIKey) {
		token, err := d.copilotToken(ctx, model.BaseURL, opts)
		if err != nil {
			turn := ai.NewTurn(model)
			return turn.Run(ctx, opts, func() (ai.StreamRequest, error) { return ai.StreamRequest{}, err }, nil)
		}
		opts.APIKey = token
	}
	headers := requestHeaders(model, transcript.Messages)
	for k, v := range opts.Headers {
		headers[http.CanonicalHeaderKey(k)] = v
	}
	opts.Headers = headers
	if UsesResponses(model.ID) {
		return d.responses.Stream(ctx, model, transcript, opts)
	}
	return d.chat.Stream(ctx, model, transcript, opts)
}

func baseHeaders() map[string]string {
	h := oauth.GitHubCopilotHeaders()
	h["Copilot-Integration-Id"] = integrationID
	return h
}

func requestHeaders(model ai.Model, messages []ai.Message) map[string]string {
	h := baseHeaders()
	h["Openai-Intent"] = "conversation-edits"
	// Copilot counts requests a user started, not the follow-ups of an agent's tool calls.
	h["X-Initiator"] = "agent"
	if n := len(messages); n > 0 && messages[n-1].Role == ai.RoleUser {
		h["X-Initiator"] = "user"
	}
	if model.SupportsImages() && slices.ContainsFunc(messages, func(m ai.Message) bool {
		return slices.ContainsFunc(m.Content, func(b ai.ContentBlock) bool { return b.Type == ai.ContentImage })
	}) {
		h["Copilot-Vision-Request"] = "true"
	}
	if strings.HasPrefix(strings.ToLower(model.ID), "claude-") {
		h["Anthropic-Beta"] = "interleaved-thinking-2025-05-14"
	}
	return h
}

// isGitHubToken recognizes a GitHub token, as given in COPILOT_GITHUB_TOKEN, which has to be
// exchanged before use. Copilot tokens look like "tid=...;exp=...".
func isGitHubToken(key string) bool {
	for _, p := range []string{"ghu_", "gho_", "ghp_", "github_pat_"} {
		if strings.HasPrefix(key, p) {
			return true
		}
	}
	return false
}

func (d *Driver) copilotToken(ctx context.Context, baseURL string, opts ai.StreamOptions) (string, error) {
	if !d.trusted(baseURL) {
		return "", errors.New("refusing to send a Copilot token to a custom base URL")
	}
	id := sha256.Sum256([]byte(opts.APIKey))
	d.mu.Lock()
	defer d.mu.Unlock() // concurrent requests share one exchange
	if c, ok := d.tokens[id]; ok && time.Now().UnixMilli() < c.Expires {
		return c.Access, nil
	}
	exchange := d.exchange
	if opts.HTTPClient != nil {
		exchange.HTTPClient = opts.HTTPClient
	}
	c, err := oauth.ExchangeGitHubCopilotToken(ctx, opts.APIKey, exchange)
	if err != nil {
		return "", err
	}
	d.tokens[id] = c
	return c.Access, nil
}

type wireModel struct {
	ID             string  `json:"id"`
	Name           string  `json:"name"`
	Version        string  `json:"version"`
	PickerEnabled  bool    `json:"model_picker_enabled"`
	PickerCategory *string `json:"model_picker_category"`
	Policy         struct {
		State string `json:"state"`
	} `json:"policy"`
	Capabilities struct {
		Type   string `json:"type"`
		Limits struct {
			ContextWindow int `json:"max_context_window_tokens"`
			Prompt        int `json:"max_prompt_tokens"`
			Output        int `json:"max_output_tokens"`
		} `json:"limits"`
		Supports struct {
			Vision *bool    `json:"vision"`
			Effort []string `json:"reasoning_effort"`
		} `json:"supports"`
	} `json:"capabilities"`
}

// FetchModels lists the chat models the account behind a Copilot token may use. Models whose
// terms the account has not accepted on GitHub are left out. An empty baseURL uses DefaultBaseURL.
func FetchModels(ctx context.Context, client *http.Client, baseURL, copilotToken string) ([]ai.Model, error) {
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	header := http.Header{}
	for k, v := range baseHeaders() {
		header.Set(k, v)
	}
	header.Set("Authorization", "Bearer "+copilotToken)
	var body struct {
		Data []wireModel `json:"data"`
	}
	if err := ai.GetJSON(ctx, client, ProviderID, strings.TrimRight(baseURL, "/")+"/models", header, &body); err != nil {
		return nil, err
	}

	var order []string
	newest := map[string]wireModel{} // several versions can share a display name
	for _, m := range body.Data {
		if m.ID == "" || m.Capabilities.Type != "chat" || m.Policy.State == "disabled" || (!m.PickerEnabled && m.PickerCategory == nil) {
			continue
		}
		name := cmp.Or(m.Name, m.ID)
		if old, ok := newest[name]; !ok {
			order = append(order, name)
			newest[name] = m
		} else if m.Version > old.Version {
			newest[name] = m
		}
	}
	models := make([]ai.Model, 0, len(order))
	for _, name := range order {
		w := newest[name]
		m := describe(w.ID, name)
		m.BaseURL = baseURL
		limits := w.Capabilities.Limits
		if n := cmp.Or(limits.Prompt, limits.ContextWindow); n > 0 {
			m.ContextWindow = n
		}
		if limits.Output > 0 {
			m.MaxTokens = limits.Output
		}
		if v := w.Capabilities.Supports.Vision; v != nil {
			m.Input = []string{"text"}
			if *v {
				m.Input = append(m.Input, "image")
			}
		}
		if e := w.Capabilities.Supports.Effort; len(e) > 0 {
			m.Reasoning, m.ThinkingLevelMap = true, ai.ThinkingLevelMapFromEfforts(e)
		}
		models = append(models, m)
	}
	return models, nil
}

// describe fills in a model's abilities. Copilot is not billed per token, so it has no price.
func describe(id, name string) ai.Model {
	m := ai.DescribeModel(id, name)
	m.Provider, m.API, m.BaseURL = ProviderID, DriverName, DefaultBaseURL
	m.Cost = ai.ModelCost{}
	return m
}

// RefreshModels replaces the registry's Copilot models with those of the signed-in account.
func RefreshModels(ctx context.Context, r *ai.Registry) error {
	store := r.AuthStorage()
	if store == nil {
		return errors.New("not signed in to GitHub Copilot")
	}
	if _, ok := store.ReadType(ProviderID, ai.CredentialOAuth); !ok {
		return errors.New("not signed in to GitHub Copilot")
	}
	token, _, err := store.ResolveOrRefreshKey(ctx, ProviderID, nil)
	if err != nil {
		return err
	}
	models, err := FetchModels(ctx, nil, "", token)
	if err != nil {
		return err
	}
	if len(models) == 0 {
		return errors.New("GitHub Copilot lists no models for this account")
	}
	p := Provider()
	p.Models = models
	r.RegisterProvider(p)
	return nil
}

// Provider returns the GitHub Copilot provider with commonly available models. RefreshModels
// replaces them with the account's own.
func Provider() ai.Provider {
	p := ai.Provider{
		ID:      ProviderID,
		Name:    "GitHub Copilot",
		BaseURL: DefaultBaseURL,
		API:     DriverName,
		EnvKeys: []string{"COPILOT_GITHUB_TOKEN"},
	}
	for _, m := range [][2]string{
		{"claude-opus-5.6", "Claude Opus 5.6"},
		{"claude-sonnet-5.6", "Claude Sonnet 5.6"},
		{"claude-haiku-5.5", "Claude Haiku 5.5"},
		{"gpt-6.3-astra", "GPT-6.3 Astra"},
		{"gpt-6.2-sol", "GPT-6.2 Sol"},
		{"gpt-6-luna", "GPT-6 Luna"},
		{"gemini-4-neon", "Gemini 4 Neon"},
		{"gemini-4-hydrogen", "Gemini 4 Hydrogen"},
		{"kimi-k3.1-pro", "Kimi K3.1 Pro"},
	} {
		p.Models = append(p.Models, describe(m[0], m[1]))
	}
	return p
}

// Register installs the Copilot driver and provider.
func Register(r *ai.Registry) {
	r.RegisterAPIDriver(New())
	r.RegisterProvider(Provider())
}

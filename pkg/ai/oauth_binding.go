package ai

import (
	"errors"
	"fmt"
	"net/url"
	"strings"
)

// Built-in provider IDs. They are reserved: an entry in models.json may adjust one, but an
// OAuth sign-in stored for it is only ever sent to the hosts in builtinOAuthHosts.
const (
	ProviderOpenAI             = "openai"
	ProviderOpenAICodex        = "openai-codex"
	ProviderAnthropic          = "anthropic"
	ProviderClaudeSubscription = "claude-subscription"
	ProviderGoogle             = "google"
	ProviderGemini             = "gemini"
	ProviderDeepSeek           = "deepseek"
	ProviderOpenRouter         = "openrouter"
	ProviderAzure              = "azure"
	ProviderGitHubCopilot      = "github-copilot"
	ProviderAntigravity        = "antigravity"
)

var googleOAuthHosts = []string{"generativelanguage.googleapis.com", "aiplatform.googleapis.com", "cloudcode-pa.googleapis.com"}

// builtinOAuthHosts lists the upstream hosts each reserved provider's OAuth tokens may be
// sent to. ".example.com" matches subdomains only.
var builtinOAuthHosts = map[string][]string{
	ProviderOpenAI:             {"api.openai.com", ".api.openai.com"},
	ProviderOpenAICodex:        {"chatgpt.com"},
	ProviderAnthropic:          {"api.anthropic.com"},
	ProviderClaudeSubscription: {"api.anthropic.com"},
	ProviderGoogle:             googleOAuthHosts,
	ProviderGemini:             googleOAuthHosts,
	ProviderDeepSeek:           {"api.deepseek.com"},
	ProviderOpenRouter:         {"openrouter.ai"},
	ProviderAzure:              {".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com"},
	ProviderGitHubCopilot:      {"api.githubcopilot.com", ".githubcopilot.com"},
	ProviderAntigravity:        googleOAuthHosts,
}

// ErrReservedProvider reports an attempt to define a custom provider under a built-in ID.
var ErrReservedProvider = errors.New("provider ID is reserved for a built-in provider")

// ErrClaudeSubscriptionUnsupported explains why the reserved "claude-subscription" ID has no driver.
var ErrClaudeSubscriptionUnsupported = errors.New(
	`provider "claude-subscription" is not supported: Claude subscription sign-in is only for Anthropic's own apps; use provider "anthropic" with an API key`)

// IsReservedProviderID reports whether id names a built-in provider.
func IsReservedProviderID(id string) bool {
	_, ok := builtinOAuthHosts[id]
	return ok
}

// originOf returns the lower-case "scheme://host[:port]" of rawURL, without default ports.
func originOf(rawURL string) (scheme, host, port string, ok bool) {
	u, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || u.Host == "" || u.User != nil {
		return "", "", "", false
	}
	scheme = strings.ToLower(u.Scheme)
	port = u.Port()
	if (scheme == "https" && port == "443") || (scheme == "http" && port == "80") {
		port = ""
	}
	return scheme, strings.ToLower(strings.TrimSuffix(u.Hostname(), ".")), port, true
}

// oauthOriginAllowed reports whether providerID's OAuth token may be sent to baseURL.
// Providers that are not built in own their credentials, so they are not restricted.
func oauthOriginAllowed(providerID, baseURL string, extra []string) bool {
	hosts, reserved := builtinOAuthHosts[providerID]
	if !reserved {
		return true
	}
	scheme, host, port, ok := originOf(baseURL)
	if !ok {
		return false
	}
	if providerID == ProviderAntigravity && scheme == "acp" {
		return true // local subprocess transport; no token leaves the machine
	}
	for _, allowed := range extra {
		if s, h, p, aok := originOf(allowed); aok && s == scheme && h == host && p == port {
			return true
		}
	}
	if scheme != "https" || port != "" {
		return false
	}
	for _, h := range hosts {
		if host == h || (strings.HasPrefix(h, ".") && strings.HasSuffix(host, h)) {
			return true
		}
	}
	return false
}

func oauthOriginError(providerID, baseURL string) error {
	target := "an unspecified endpoint"
	if scheme, host, port, ok := originOf(baseURL); ok {
		target = scheme + "://" + host
		if port != "" {
			target += ":" + port
		}
	}
	return fmt.Errorf("refusing to send the %s OAuth sign-in to %s; configure an API key to use a custom base URL", providerID, target)
}

// AllowOAuthOrigin additionally permits providerID's OAuth token to be sent to origin
// (scheme, host and port, compared exactly). Only application code can call this; nothing in
// models.json can.
func (r *Registry) AllowOAuthOrigin(providerID, origin string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.oauthOrigins == nil {
		r.oauthOrigins = make(map[string][]string)
	}
	r.oauthOrigins[providerID] = append(r.oauthOrigins[providerID], origin)
}

// RegisterCustomProvider registers a user-defined provider, rejecting built-in IDs.
func (r *Registry) RegisterCustomProvider(p Provider) error {
	if strings.TrimSpace(p.ID) == "" {
		return errors.New("custom provider needs an ID")
	}
	if IsReservedProviderID(p.ID) {
		return fmt.Errorf("%q: %w", p.ID, ErrReservedProvider)
	}
	r.RegisterProvider(p)
	return nil
}

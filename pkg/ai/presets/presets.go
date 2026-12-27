// Package presets defines providers that need no driver of their own: hosts that speak one of
// the protocols pi-go already implements.
//
// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.
package presets

import (
	"cmp"
	"context"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/anthropic"
	"pi-go/pkg/ai/google"
	"pi-go/pkg/ai/openai"
)

// Provider IDs.
const (
	MoonshotID            = "moonshot"
	ZAICodingPlanID       = "zai-coding-plan"
	VolcengineID          = "volcengine"
	OllamaID              = "ollama"
	OpenCodeGoID          = "opencode-go"
	AIHubMixID            = "aihubmix"
	CloudflareAIGatewayID = "cloudflare-ai-gateway"
)

// Base URLs.
const (
	MoonshotBaseURL      = "https://api.moonshot.ai/v1"
	ZAICodingPlanBaseURL = "https://api.z.ai/api/coding/paas/v4"
	VolcengineBaseURL    = "https://ark.cn-beijing.volces.com/api/v3"
	OllamaBaseURL        = "http://localhost:11434/v1"
	OpenCodeGoBaseURL    = "https://opencode.ai/inference/go/v1"
	AIHubMixBaseURL      = "https://api.inferera.com/v1"
)

func chatProvider(id, name, baseURL string, envKeys []string, modelIDs ...string) ai.Provider {
	p := ai.Provider{ID: id, Name: name, BaseURL: baseURL, API: openai.DriverName, EnvKeys: envKeys}
	for _, m := range modelIDs {
		p.Models = append(p.Models, ai.DescribeModel(m, ""))
	}
	return p
}

// Moonshot returns the Moonshot AI (Kimi) platform.
func Moonshot() ai.Provider {
	return chatProvider(MoonshotID, "Moonshot AI", MoonshotBaseURL, []string{"MOONSHOT_API_KEY"},
		"kimi-k3.1-pro", "kimi-k3.1-pro-highspeed", "kimi-k3")
}

// ZAICodingPlan returns Z.AI's GLM Coding Plan.
func ZAICodingPlan() ai.Provider {
	return chatProvider(ZAICodingPlanID, "Z.AI Coding Plan", ZAICodingPlanBaseURL, []string{"ZHIPU_API_KEY", "ZAI_API_KEY"},
		"glm-5.4", "glm-5.3", "glm-5.3-flash")
}

// Volcengine returns Volcengine Ark (Doubao).
func Volcengine() ai.Provider {
	p := chatProvider(VolcengineID, "Volcengine Ark", VolcengineBaseURL, []string{"ARK_API_KEY"},
		"doubao-seed-2-2-turbo-261215", "doubao-seed-2-1-pro-260915", "doubao-seed-2-1-lite-260915")
	for i := range p.Models {
		// Ark switches thinking with the same "thinking" object as DeepSeek.
		p.Models[i].Compat = &ai.Compat{ThinkingFormat: "deepseek"}
	}
	return p
}

// Ollama returns a local Ollama server. OLLAMA_HOST may name another address. It has no models
// until DiscoverModels has asked the server what is installed.
func Ollama() ai.Provider {
	p := chatProvider(OllamaID, "Ollama", ollamaBaseURL(os.Getenv("OLLAMA_HOST")), []string{"OLLAMA_API_KEY"})
	p.StaticKey = "ollama" // the server ignores it
	return p
}

func ollamaBaseURL(host string) string {
	host = strings.TrimRight(strings.TrimSpace(host), "/")
	if host == "" {
		return OllamaBaseURL
	}
	if !strings.Contains(host, "://") {
		host = "http://" + host
	}
	scheme, rest, _ := strings.Cut(host, "://")
	addr, path, hasPath := strings.Cut(rest, "/")
	// OLLAMA_HOST is also the server's bind address.
	addr = strings.Replace(addr, "0.0.0.0", "127.0.0.1", 1)
	if scheme == "http" && !regexp.MustCompile(`:\d+$`).MatchString(addr) {
		addr += ":11434"
	}
	if !hasPath {
		path = "v1"
	}
	return scheme + "://" + addr + "/" + path
}

var openCodeProtocols = []struct {
	prefix *regexp.Regexp
	api    string
}{
	{regexp.MustCompile(`(?i)^(?:minimax-|qwen|claude-)`), anthropic.DriverName},
	{regexp.MustCompile(`(?i)^(?:muse-|grok-|gpt-)`), openai.ResponsesDriverName},
	{regexp.MustCompile(`(?i)^gemini-`), google.DriverName},
}

// OpenCodeGoAPI returns the protocol OpenCode Go serves a model with.
func OpenCodeGoAPI(modelID string) string {
	for _, p := range openCodeProtocols {
		if p.prefix.MatchString(modelID) {
			return p.api
		}
	}
	return openai.DriverName
}

// ResolveOpenCodeGoBaseURL maps empty and retired OpenCode URLs to the current one.
func ResolveOpenCodeGoBaseURL(baseURL string) string {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	switch baseURL {
	case "", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/v1", "https://opencode.ai/inference/v1":
		return OpenCodeGoBaseURL
	}
	return baseURL
}

// OpenCodeGo returns the OpenCode Go plan.
func OpenCodeGo() ai.Provider {
	p := chatProvider(OpenCodeGoID, "OpenCode Go", OpenCodeGoBaseURL, []string{"OPENCODE_API_KEY"},
		"glm-5.4", "kimi-k3.2-flash", "deepseek-v4.1-flash", "qwen4-max", "minimax-m4")
	p.SessionHeader = "x-opencode-session" // required
	for i := range p.Models {
		p.Models[i].API = OpenCodeGoAPI(p.Models[i].ID)
	}
	return p
}

// ResolveAIHubMixBaseURL maps empty and retired AIHubMix URLs to the current one.
func ResolveAIHubMixBaseURL(baseURL string) string {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	switch strings.TrimPrefix(baseURL, "https://") {
	case "", "aihubmix.com", "aihubmix.com/v1", "api.aihubmix.com", "api.aihubmix.com/v1":
		return AIHubMixBaseURL
	}
	return baseURL
}

// AIHubMix returns the AIHubMix gateway.
func AIHubMix() ai.Provider {
	return chatProvider(AIHubMixID, "AIHubMix", AIHubMixBaseURL, []string{"AIHUBMIX_API_KEY"},
		"claude-opus-5-6", "claude-sonnet-5-6", "gpt-6.3-astra", "gemini-4-neon")
}

// CloudflareAIGateway returns a Cloudflare AI Gateway, reached through Cloudflare's REST API with
// an API token. Empty arguments come from CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_GATEWAY_ID;
// without an account the provider has no models.
func CloudflareAIGateway(accountID, gatewayID string) ai.Provider {
	accountID = cmp.Or(accountID, strings.TrimSpace(os.Getenv("CLOUDFLARE_ACCOUNT_ID")))
	gatewayID = cmp.Or(gatewayID, strings.TrimSpace(os.Getenv("CLOUDFLARE_GATEWAY_ID")), "default")
	envKeys := []string{"CLOUDFLARE_API_TOKEN"}
	if accountID == "" {
		return chatProvider(CloudflareAIGatewayID, "Cloudflare AI Gateway", "", envKeys)
	}
	p := chatProvider(CloudflareAIGatewayID, "Cloudflare AI Gateway",
		"https://api.cloudflare.com/client/v4/accounts/"+url.PathEscape(accountID)+"/ai/v1", envKeys,
		"anthropic/claude-opus-5.6", "anthropic/claude-sonnet-5.6", "openai/gpt-6.3-astra", "google/gemini-4-neon")
	for i := range p.Models {
		p.Models[i].Headers = map[string]string{"cf-aig-gateway-id": gatewayID}
	}
	return p
}

// DiscoverModels lists the models an OpenAI-compatible provider offers at /models, with
// abilities filled in from their IDs.
func DiscoverModels(ctx context.Context, client *http.Client, p ai.Provider, apiKey string) ([]ai.Model, error) {
	header := http.Header{}
	if apiKey != "" {
		header.Set("Authorization", "Bearer "+apiKey)
	}
	for k, v := range p.Headers {
		header.Set(k, v)
	}
	var body struct {
		Data []struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"data"`
	}
	if err := ai.GetJSON(ctx, client, p.ID, strings.TrimRight(p.BaseURL, "/")+"/models", header, &body); err != nil {
		return nil, err
	}
	models := make([]ai.Model, 0, len(body.Data))
	for _, d := range body.Data {
		if d.ID == "" {
			continue
		}
		m := ai.DescribeModel(d.ID, d.Name)
		m.Provider, m.API, m.BaseURL = p.ID, p.API, p.BaseURL
		if p.ID == OpenCodeGoID {
			m.API = OpenCodeGoAPI(d.ID)
		}
		models = append(models, m)
	}
	return models, nil
}

// All returns every preset, configured from the environment.
func All() []ai.Provider {
	return []ai.Provider{
		Moonshot(), ZAICodingPlan(), Volcengine(), OpenCodeGo(), AIHubMix(), CloudflareAIGateway("", ""), Ollama(),
	}
}

// Register installs every preset. Their drivers must be registered separately.
func Register(r *ai.Registry) {
	for _, p := range All() {
		r.RegisterProvider(p)
	}
}

// Package azure implements the "azure-openai" and "azure-openai-responses" APIDrivers for
// deployments on Azure OpenAI. A model's ID is the name of its deployment.
//
// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.
package azure

import (
	"cmp"
	"errors"
	"net/url"
	"os"
	"strings"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/openai"
)

const (
	ProviderID = ai.ProviderAzure
	// ChatDriverName serves Chat Completions deployments.
	ChatDriverName = "azure-openai"
	// ResponsesDriverName serves deployments through the Responses API.
	ResponsesDriverName = "azure-openai-responses"
	// DefaultAPIVersion selects Azure's versionless API. A dated version, such as "2024-10-21",
	// selects the older API, which addresses deployments by URL.
	DefaultAPIVersion = "v1"
)

func getenv(env map[string]string, names ...string) string {
	for _, n := range names {
		if v := cmp.Or(strings.TrimSpace(env[n]), strings.TrimSpace(os.Getenv(n))); v != "" {
			return v
		}
	}
	return ""
}

// endpointURL builds the request URL for a deployment. The base is the model's BaseURL,
// AZURE_OPENAI_ENDPOINT or AZURE_RESOURCE_NAME, in that order. An "api-version" in the base's
// query wins over AZURE_OPENAI_API_VERSION.
func endpointURL(model ai.Model, env map[string]string, path string) (string, error) {
	base := cmp.Or(strings.TrimSpace(model.BaseURL), getenv(env, "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_BASE_URL"))
	if base == "" {
		name := getenv(env, "AZURE_RESOURCE_NAME")
		if name == "" {
			return "", errors.New("Azure OpenAI needs AZURE_RESOURCE_NAME, AZURE_OPENAI_ENDPOINT or a baseUrl")
		}
		base = "https://" + name + ".openai.azure.com"
	}
	u, err := url.Parse(base)
	if err != nil || u.Host == "" {
		return "", errors.New("the Azure OpenAI base URL is not a valid URL")
	}
	query := u.Query()
	version := cmp.Or(query.Get("api-version"), getenv(env, "AZURE_OPENAI_API_VERSION", "AZURE_API_VERSION"), DefaultAPIVersion)

	prefix := strings.TrimRight(u.Path, "/")
	host := strings.ToLower(u.Hostname())
	onAzure := strings.HasSuffix(host, ".azure.com") || strings.HasSuffix(host, ".azure.us") || strings.HasSuffix(host, ".azure.cn")
	if onAzure && !strings.Contains(prefix+"/", "/openai/") {
		prefix += "/openai"
	}
	versionless := version == "v1" || version == "preview" || version == "latest"
	switch {
	case strings.HasSuffix(prefix, path):
		path = "" // the base is already the full endpoint
	case strings.Contains(prefix, "/deployments/"), strings.HasSuffix(prefix, "/v1"):
	case versionless:
		if onAzure {
			prefix += "/v1"
		}
	case path == "/responses": // dated versions take the deployment from the body
	default:
		prefix += "/deployments/" + url.PathEscape(model.ID)
	}
	query.Set("api-version", version)

	out := url.URL{Scheme: u.Scheme, Host: u.Host, RawQuery: query.Encode()}
	return out.Scheme + "://" + out.Host + prefix + path + "?" + out.RawQuery, nil
}

func endpoint(api, path string) openai.Endpoint {
	return openai.Endpoint{
		API:       api,
		KeyHeader: "api-key",
		URL: func(model ai.Model, env map[string]string) (string, error) {
			return endpointURL(model, env, path)
		},
	}
}

// NewChat creates the "azure-openai" driver.
func NewChat() *openai.Driver {
	d := openai.New()
	d.Endpoint = endpoint(ChatDriverName, "/chat/completions")
	return d
}

// NewResponses creates the "azure-openai-responses" driver.
func NewResponses() *openai.ResponsesDriver {
	d := openai.NewResponses()
	d.Endpoint = endpoint(ResponsesDriverName, "/responses")
	return d
}

// Provider returns the Azure provider for the given deployments. Deployment names are the
// account's own; ones that contain a model's name get that model's capabilities.
func Provider(deployments ...string) ai.Provider {
	p := ai.Provider{
		ID:      ProviderID,
		Name:    "Azure OpenAI",
		API:     ResponsesDriverName,
		EnvKeys: []string{"AZURE_API_KEY", "AZURE_OPENAI_API_KEY"},
	}
	for _, d := range deployments {
		if d = strings.TrimSpace(d); d != "" {
			p.Models = append(p.Models, ai.DescribeModel(d, ""))
		}
	}
	return p
}

// Register installs the Azure drivers and provider. Deployments come from the comma-separated
// AZURE_OPENAI_DEPLOYMENTS, or from models.json.
func Register(r *ai.Registry) {
	r.RegisterAPIDriver(NewChat())
	r.RegisterAPIDriver(NewResponses())
	r.RegisterProvider(Provider(strings.Split(os.Getenv("AZURE_OPENAI_DEPLOYMENTS"), ",")...))
}

package google

import "pi-go/pkg/ai"

// Provider returns the Gemini API provider.
func Provider() ai.Provider {
	p := ai.Provider{
		ID:      ai.ProviderGoogle,
		Name:    "Google Gemini",
		BaseURL: DefaultBaseURL,
		API:     DriverName,
		EnvKeys: []string{"GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY"},
	}
	for _, m := range [][2]string{
		{"gemini-4-neon", "Gemini 4 Neon"},
		{"gemini-4-hydrogen", "Gemini 4 Hydrogen"},
		{"gemini-4-carbon", "Gemini 4 Carbon"},
		{"gemini-3.8-flash", "Gemini 3.8 Flash"},
		{"gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"},
		{"gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview"},
		{"gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite"},
	} {
		p.Models = append(p.Models, ai.DescribeModel(m[0], m[1]))
	}
	return p
}

// Register installs the Gemini driver under both of its names, and the provider.
func Register(r *ai.Registry) {
	r.RegisterAPIDriver(New())
	alias := New()
	alias.Name = DriverAlias
	r.RegisterAPIDriver(alias)
	r.RegisterProvider(Provider())
}

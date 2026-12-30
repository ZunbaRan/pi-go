// Package builtins registers every HTTP provider and driver that ships with pi-go.
package builtins

import (
	"pi-go/pkg/ai"
	"pi-go/pkg/ai/anthropic"
	"pi-go/pkg/ai/azure"
	"pi-go/pkg/ai/copilot"
	"pi-go/pkg/ai/deepseek"
	"pi-go/pkg/ai/google"
	"pi-go/pkg/ai/oauth"
	"pi-go/pkg/ai/openai"
	"pi-go/pkg/ai/openrouter"
	"pi-go/pkg/ai/presets"
)

// RegisterCore installs DeepSeek and the OpenAI family. DeepSeek comes first because the first
// provider with credentials supplies the default model.
func RegisterCore(r *ai.Registry) {
	oauth.RegisterRefreshers()
	deepseek.Register(r)
	openai.RegisterAll(r)
}

// RegisterExtended installs the remaining providers.
func RegisterExtended(r *ai.Registry) {
	anthropic.Register(r)
	google.Register(r)
	openrouter.Register(r)
	azure.Register(r)
	copilot.Register(r)
	presets.Register(r)
}

// Register installs everything.
func Register(r *ai.Registry) {
	RegisterCore(r)
	RegisterExtended(r)
}

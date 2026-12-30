// Package oauth implements official public-client OAuth 2.0 PKCE and Device Code
// authentication flows for OpenAI ("Sign in with ChatGPT" dynamic agent client and
// OpenAI Codex CLI OAuth), aligned 1:1 with @earendil-works/pi-ai v1.9.0.
package oauth

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"fmt"
	"html"
	"net/http"
	"syscall"
	"time"

	"pi-go/pkg/ai"
)

func init() {
	RegisterRefreshers()
}

// RegisterRefreshers installs the built-in OAuth token refreshers into ai.AuthStorage's global registry.
func RegisterRefreshers() {
	ai.RegisterOAuthRefresher(OpenAIProviderID, func(ctx context.Context, cred ai.Credential) (ai.Credential, error) {
		return RefreshOpenAIChatGPTToken(ctx, cred, OpenAIChatGPTOptions{})
	})
	ai.RegisterOAuthRefresher(OpenAICodexProviderID, func(ctx context.Context, cred ai.Credential) (ai.Credential, error) {
		return RefreshOpenAICodexToken(ctx, cred, OpenAICodexOptions{})
	})
	ai.RegisterOAuthRefresher(GitHubCopilotProviderID, func(ctx context.Context, cred ai.Credential) (ai.Credential, error) {
		return RefreshGitHubCopilotToken(ctx, cred, GitHubCopilotOptions{})
	})
	ai.RegisterOAuthRefresher(ClaudeSubscriptionProviderID, func(ctx context.Context, cred ai.Credential) (ai.Credential, error) {
		return RefreshClaudeSubscriptionToken(ctx, cred, ClaudeSubscriptionOptions{})
	})
}

// DeviceCodePrompt carries headless OAuth device-code instructions for the user.
type DeviceCodePrompt struct {
	UserCode         string
	VerificationURI  string
	IntervalSeconds  float64
	ExpiresInSeconds int
}

// Interaction connects an interactive CLI or host UI to an OAuth login flow.
type Interaction struct {
	// OnAuthURL is called when the user should open an authorization URL in a browser.
	OnAuthURL func(url, instructions string)
	// OnDeviceCode is called during a headless device-code flow.
	OnDeviceCode func(prompt DeviceCodePrompt)
	// OnProgress reports step transitions (e.g. exchanging code for tokens).
	OnProgress func(message string)
	// PromptManualInput optionally prompts the user to paste the final redirect URL or code
	// concurrently while the local loopback callback server waits. Return context.Canceled
	// or an error when cancelled.
	PromptManualInput func(ctx context.Context, message, placeholder string) (string, error)
}

func (in Interaction) notifyAuthURL(u, instructions string) {
	if in.OnAuthURL != nil {
		in.OnAuthURL(u, instructions)
	}
}

func (in Interaction) notifyDeviceCode(p DeviceCodePrompt) {
	if in.OnDeviceCode != nil {
		in.OnDeviceCode(p)
	}
}

func (in Interaction) notifyProgress(msg string) {
	if in.OnProgress != nil {
		in.OnProgress(msg)
	}
}

// notifyCallbackUnavailable tells the user why the browser will not return to pi by itself.
func (in Interaction) notifyCallbackUnavailable(port int, err error) {
	reason := "could not be opened"
	if errors.Is(err, syscall.EADDRINUSE) {
		reason = "is busy (another login or the Codex CLI may be using it)"
	}
	msg := fmt.Sprintf("Local callback port %d %s.", port, reason)
	if in.PromptManualInput != nil {
		msg += " After signing in, copy the final URL from your browser's address bar and paste it here."
	}
	in.notifyProgress(msg)
}

func newHTTPClient() *http.Client {
	c := ai.NewHTTPClient()
	c.Timeout = 30 * time.Second
	return c
}

// GeneratePKCE generates an RFC 7636 S256 PKCE code_verifier and code_challenge.
func GeneratePKCE() (verifier, challenge string, err error) {
	buf := make([]byte, 32)
	if _, err := rand.Read(buf); err != nil {
		return "", "", fmt.Errorf("generating PKCE random bytes: %w", err)
	}
	verifier = base64.RawURLEncoding.EncodeToString(buf)
	sum := sha256.Sum256([]byte(verifier))
	challenge = base64.RawURLEncoding.EncodeToString(sum[:])
	return verifier, challenge, nil
}

// ComputePKCEChallenge computes the S256 code_challenge for a given verifier.
func ComputePKCEChallenge(verifier string) string {
	sum := sha256.Sum256([]byte(verifier))
	return base64.RawURLEncoding.EncodeToString(sum[:])
}

func randomBase64URL(n int) (string, error) {
	buf := make([]byte, n)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(buf), nil
}

func writeOAuthHTML(w http.ResponseWriter, status int, title, detail string) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	safeTitle := html.EscapeString(title)
	safeDetail := html.EscapeString(detail)
	body := fmt.Sprintf(`<!doctype html><html><head><meta charset="utf-8"><title>%s</title>`+
		`<style>body{font-family:system-ui,-apple-system,sans-serif;padding:2.5rem;max-width:36rem;margin:0 auto;color:#111}</style>`+
		`</head><body><h2>%s</h2>`, safeTitle, safeTitle)
	if safeDetail != "" {
		body += fmt.Sprintf(`<p>%s</p>`, safeDetail)
	}
	body += `</body></html>`
	_, _ = w.Write([]byte(body))
}

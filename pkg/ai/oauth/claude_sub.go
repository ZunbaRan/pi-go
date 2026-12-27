package oauth

// Adapted from Alma (https://github.com/yetone/alma, server-go/internal/claudesub).
// MIT License — Copyright (c) 2025-2026 yetone.

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/claudesub"
)

const ClaudeSubscriptionProviderID = ai.ProviderClaudeSubscription

// ClaudeSubscriptionOptions configures endpoints and HTTP transport for Claude Pro/Max OAuth.
type ClaudeSubscriptionOptions struct {
	AuthorizeURL string
	RedirectURI  string
	TokenURL     string
	ProfileURL   string
	UsageURL     string
	ClientID     string
	Scopes       string
	HTTPClient   *http.Client
}

func (o ClaudeSubscriptionOptions) withDefaults() ClaudeSubscriptionOptions {
	if o.AuthorizeURL == "" {
		o.AuthorizeURL = claudesub.AuthorizeURL
	}
	if o.RedirectURI == "" {
		o.RedirectURI = claudesub.RedirectURI
	}
	if o.TokenURL == "" {
		o.TokenURL = claudesub.TokenURL
	}
	if o.ProfileURL == "" {
		o.ProfileURL = claudesub.ProfileURL
	}
	if o.UsageURL == "" {
		o.UsageURL = claudesub.UsageURL
	}
	if o.ClientID == "" {
		o.ClientID = claudesub.ClientID
	}
	if o.Scopes == "" {
		o.Scopes = claudesub.Scopes
	}
	if o.HTTPClient == nil {
		o.HTTPClient = newHTTPClient()
	}
	return o
}

// LoginClaudeSubscription runs the PKCE manual code#state authorization flow for Claude Pro/Max.
func LoginClaudeSubscription(ctx context.Context, interaction Interaction, opts ClaudeSubscriptionOptions) (ai.Credential, error) {
	opts = opts.withDefaults()
	if interaction.PromptManualInput == nil {
		return ai.Credential{}, errors.New("Claude Subscription sign-in requires PromptManualInput to submit the authorization code")
	}
	authURL, verifier, state, err := claudesub.BuildAuthorizeURL(opts.AuthorizeURL, opts.ClientID, opts.RedirectURI, opts.Scopes)
	if err != nil {
		return ai.Credential{}, err
	}
	interaction.notifyAuthURL(authURL, "Authorize in your browser, then copy the displayed code#state and paste it back here.")
	rawInput, err := interaction.PromptManualInput(ctx, "Paste the Claude authorization code (code#state):", "code#state")
	if err != nil {
		return ai.Credential{}, cancelledOr(ctx, err)
	}
	code, gotState, err := claudesub.ParseManualCode(rawInput, state)
	if err != nil {
		return ai.Credential{}, err
	}
	interaction.notifyProgress("Exchanging authorization code for Claude subscription tokens...")
	tok, err := claudesub.ExchangeCode(ctx, opts.HTTPClient, opts.TokenURL, opts.ClientID, opts.RedirectURI, code, gotState, verifier)
	if err != nil {
		return ai.Credential{}, cancelledOr(ctx, err)
	}
	return buildClaudeSubscriptionCredential(tok, ""), nil
}

// RefreshClaudeSubscriptionToken refreshes an expired Claude subscription OAuth token.
// Transient 429 or 5xx failures return an error without wiping stored credentials.
func RefreshClaudeSubscriptionToken(ctx context.Context, cred ai.Credential, opts ClaudeSubscriptionOptions) (ai.Credential, error) {
	opts = opts.withDefaults()
	if strings.TrimSpace(cred.Refresh) == "" {
		return ai.Credential{}, errors.New("Claude subscription credential has no refresh token; please sign in again")
	}
	tok, err := claudesub.RefreshToken(ctx, opts.HTTPClient, opts.TokenURL, opts.ClientID, cred.Refresh)
	if err != nil {
		return ai.Credential{}, err
	}
	return buildClaudeSubscriptionCredential(tok, cred.AccountID), nil
}

func buildClaudeSubscriptionCredential(tok *claudesub.TokenResponse, prevAccountID string) ai.Credential {
	expSec := tok.ExpiresIn
	if expSec <= 0 {
		expSec = 3600
	}
	// Subtract 5 minutes safety margin matching Alma's 300s pre-expiry refresh rule.
	expiresMs := time.Now().Add(time.Duration(expSec)*time.Second - 5*time.Minute).UnixMilli()
	acctID := strings.TrimSpace(tok.Account.UUID)
	if acctID == "" {
		acctID = strings.TrimSpace(prevAccountID)
	}
	var scopes []string
	if strings.TrimSpace(tok.Scope) != "" {
		scopes = strings.Fields(tok.Scope)
	}
	return ai.Credential{
		Type:      ai.CredentialOAuth,
		Access:    strings.TrimSpace(tok.AccessToken),
		Refresh:   strings.TrimSpace(tok.RefreshToken),
		Expires:   expiresMs,
		ClientID:  claudesub.ClientID,
		AccountID: acctID,
		Scopes:    scopes,
	}
}

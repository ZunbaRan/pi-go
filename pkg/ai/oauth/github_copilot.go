package oauth

// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"pi-go/pkg/ai"
)

const (
	GitHubCopilotProviderID = ai.ProviderGitHubCopilot
	// GitHubCopilotClientID is the GitHub App that Copilot's device sign-in uses. Tokens issued
	// to other apps cannot be exchanged for a Copilot token.
	GitHubCopilotClientID       = "Iv1.b507a08c87ecfe98"
	GitHubDeviceCodeURL         = "https://github.com/login/device/code"
	GitHubAccessTokenURL        = "https://github.com/login/oauth/access_token"
	GitHubCopilotTokenURL       = "https://api.github.com/copilot_internal/v2/token"
	copilotExpiryMargin         = 5 * time.Minute
	defaultDevicePollInterval   = 5 * time.Second
	defaultDeviceCodeExpiry     = 15 * time.Minute
	devicePollSlowDownIncrement = 5 * time.Second
)

// ErrGitHubCopilotSignInExpired means GitHub no longer accepts the stored sign-in.
var ErrGitHubCopilotSignInExpired = errors.New("GitHub sign-in is no longer valid or has no Copilot access; sign in to GitHub Copilot again")

// GitHubCopilotOptions overrides the endpoints of the Copilot sign-in.
type GitHubCopilotOptions struct {
	DeviceCodeURL   string
	AccessTokenURL  string
	CopilotTokenURL string
	HTTPClient      *http.Client

	wait func(ctx context.Context, d time.Duration) error // replaced in tests
}

func (o GitHubCopilotOptions) withDefaults() GitHubCopilotOptions {
	if o.DeviceCodeURL == "" {
		o.DeviceCodeURL = GitHubDeviceCodeURL
	}
	if o.AccessTokenURL == "" {
		o.AccessTokenURL = GitHubAccessTokenURL
	}
	if o.CopilotTokenURL == "" {
		o.CopilotTokenURL = GitHubCopilotTokenURL
	}
	if o.HTTPClient == nil {
		o.HTTPClient = newHTTPClient()
	}
	if o.wait == nil {
		o.wait = func(ctx context.Context, d time.Duration) error {
			t := time.NewTimer(d)
			defer t.Stop()
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-t.C:
				return nil
			}
		}
	}
	return o
}

// GitHubCopilotHeaders identify the client to Copilot's endpoints, which require an editor and
// plugin version. They name pi-go itself.
func GitHubCopilotHeaders() map[string]string {
	return map[string]string{
		"User-Agent":            ai.UserAgent,
		"Editor-Version":        ai.UserAgent,
		"Editor-Plugin-Version": ai.UserAgent,
	}
}

func (o GitHubCopilotOptions) do(ctx context.Context, method, endpoint string, form url.Values, authorization string) (int, []byte, error) {
	var body io.Reader
	if form != nil {
		body = strings.NewReader(form.Encode())
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint, body)
	if err != nil {
		return 0, nil, err
	}
	for k, v := range GitHubCopilotHeaders() {
		req.Header.Set(k, v)
	}
	req.Header.Set("Accept", "application/json")
	if form != nil {
		req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	}
	if authorization != "" {
		req.Header.Set("Authorization", authorization)
	}
	resp, err := o.HTTPClient.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return resp.StatusCode, data, err
}

// LoginGitHubCopilotDevice signs in to GitHub with the device flow and exchanges the result for
// a Copilot token.
func LoginGitHubCopilotDevice(ctx context.Context, interaction Interaction, opts GitHubCopilotOptions) (ai.Credential, error) {
	opts = opts.withDefaults()
	status, body, err := opts.do(ctx, http.MethodPost, opts.DeviceCodeURL,
		url.Values{"client_id": {GitHubCopilotClientID}, "scope": {"read:user"}}, "")
	if err != nil {
		return ai.Credential{}, cancelledOr(ctx, err)
	}
	var device struct {
		DeviceCode      string  `json:"device_code"`
		UserCode        string  `json:"user_code"`
		VerificationURI string  `json:"verification_uri"`
		ExpiresIn       int     `json:"expires_in"`
		Interval        float64 `json:"interval"`
	}
	if status/100 != 2 || json.Unmarshal(body, &device) != nil || device.DeviceCode == "" || device.UserCode == "" {
		return ai.Credential{}, fmt.Errorf("GitHub device code request failed (%d)", status)
	}
	if u, err := url.Parse(device.VerificationURI); err != nil || (u.Scheme != "https" && u.Scheme != "http") {
		return ai.Credential{}, errors.New("GitHub returned an invalid verification URL")
	}
	interval := time.Duration(device.Interval * float64(time.Second))
	if interval <= 0 {
		interval = defaultDevicePollInterval
	}
	expiry := time.Duration(device.ExpiresIn) * time.Second
	if expiry <= 0 {
		expiry = defaultDeviceCodeExpiry
	}
	interaction.notifyDeviceCode(DeviceCodePrompt{
		UserCode:         device.UserCode,
		VerificationURI:  device.VerificationURI,
		IntervalSeconds:  interval.Seconds(),
		ExpiresInSeconds: int(expiry.Seconds()),
	})

	githubToken, err := opts.pollDeviceToken(ctx, device.DeviceCode, interval, expiry)
	if err != nil {
		return ai.Credential{}, cancelledOr(ctx, err)
	}
	interaction.notifyProgress("Signed in to GitHub. Getting a Copilot token...")
	cred, err := ExchangeGitHubCopilotToken(ctx, githubToken, opts)
	if err != nil {
		return ai.Credential{}, cancelledOr(ctx, err)
	}
	return cred, nil
}

func cancelledOr(ctx context.Context, err error) error {
	if ctx.Err() != nil {
		return errors.New("login cancelled")
	}
	return err
}

func (o GitHubCopilotOptions) pollDeviceToken(ctx context.Context, deviceCode string, interval, expiry time.Duration) (string, error) {
	form := url.Values{
		"client_id":   {GitHubCopilotClientID},
		"device_code": {deviceCode},
		"grant_type":  {"urn:ietf:params:oauth:grant-type:device_code"},
	}
	for waited := time.Duration(0); waited < expiry; {
		if err := o.wait(ctx, interval); err != nil {
			return "", err
		}
		waited += interval
		_, body, err := o.do(ctx, http.MethodPost, o.AccessTokenURL, form, "")
		if err != nil {
			if ctx.Err() != nil {
				return "", ctx.Err()
			}
			continue // a network hiccup does not end the sign-in
		}
		var r struct {
			AccessToken string  `json:"access_token"`
			Error       string  `json:"error"`
			Description string  `json:"error_description"`
			Interval    float64 `json:"interval"`
		}
		if json.Unmarshal(body, &r) != nil {
			continue
		}
		if r.AccessToken != "" {
			return r.AccessToken, nil
		}
		switch r.Error {
		case "", "authorization_pending":
		case "slow_down":
			// RFC 8628: wait 5 seconds longer from now on. GitHub also states the new interval.
			interval = max(interval+devicePollSlowDownIncrement, time.Duration(r.Interval*float64(time.Second)))
		case "expired_token":
			return "", errors.New("the device code expired before authorization was completed")
		case "access_denied":
			return "", errors.New("GitHub authorization was denied")
		default:
			if r.Description == "" {
				r.Description = r.Error
			}
			return "", fmt.Errorf("GitHub authorization failed: %s", r.Description)
		}
	}
	return "", errors.New("the device code expired before authorization was completed")
}

// ExchangeGitHubCopilotToken trades a GitHub token for a short-lived Copilot token. In the
// returned credential Access is the Copilot token, Refresh the GitHub token, and Expires falls
// five minutes before the Copilot token's own expiry so that it is renewed in time.
func ExchangeGitHubCopilotToken(ctx context.Context, githubToken string, opts GitHubCopilotOptions) (ai.Credential, error) {
	opts = opts.withDefaults()
	if strings.TrimSpace(githubToken) == "" {
		return ai.Credential{}, ErrGitHubCopilotSignInExpired
	}
	status, body, err := opts.do(ctx, http.MethodGet, opts.CopilotTokenURL, nil, "token "+githubToken)
	if err != nil {
		return ai.Credential{}, fmt.Errorf("Copilot token request failed: %w", err)
	}
	var r struct {
		Token     string `json:"token"`
		ExpiresAt int64  `json:"expires_at"`
		Message   string `json:"message"`
	}
	_ = json.Unmarshal(body, &r)
	switch {
	case status == http.StatusUnauthorized:
		return ai.Credential{}, ErrGitHubCopilotSignInExpired
	case status/100 != 2:
		if r.Message != "" {
			return ai.Credential{}, fmt.Errorf("Copilot token request failed (%d): %s", status, r.Message)
		}
		return ai.Credential{}, fmt.Errorf("Copilot token request failed (%d)", status)
	case r.Token == "" || r.ExpiresAt <= 0:
		return ai.Credential{}, errors.New("Copilot token response is missing the token or its expiry")
	}
	return ai.Credential{
		Type:    ai.CredentialOAuth,
		Access:  r.Token,
		Refresh: githubToken,
		Expires: time.Unix(r.ExpiresAt, 0).Add(-copilotExpiryMargin).UnixMilli(),
	}, nil
}

// RefreshGitHubCopilotToken renews the Copilot token of a stored credential.
func RefreshGitHubCopilotToken(ctx context.Context, cred ai.Credential, opts GitHubCopilotOptions) (ai.Credential, error) {
	next, err := ExchangeGitHubCopilotToken(ctx, cred.Refresh, opts)
	if err != nil {
		return ai.Credential{}, err
	}
	cred.Access, cred.Expires = next.Access, next.Expires
	return cred, nil
}

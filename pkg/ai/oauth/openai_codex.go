package oauth

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"pi-go/pkg/ai"
)

const (
	OpenAICodexProviderID            = "openai-codex"
	OpenAICodexClientID              = "app_EMoamEEZ73f0CkXaXp7hrann"
	OpenAICodexAuthBaseURL           = "https://auth.openai.com"
	OpenAICodexAuthorizeURL          = OpenAICodexAuthBaseURL + "/oauth/authorize"
	OpenAICodexTokenURL              = OpenAICodexAuthBaseURL + "/oauth/token"
	OpenAICodexRedirectURI           = "http://localhost:1455/auth/callback"
	OpenAICodexDeviceUserCodeURL     = OpenAICodexAuthBaseURL + "/api/accounts/deviceauth/usercode"
	OpenAICodexDeviceTokenURL        = OpenAICodexAuthBaseURL + "/api/accounts/deviceauth/token"
	OpenAICodexDeviceVerificationURI = OpenAICodexAuthBaseURL + "/codex/device"
	OpenAICodexDeviceRedirectURI     = OpenAICodexAuthBaseURL + "/deviceauth/callback"
	OpenAICodexDeviceTimeoutSeconds  = 15 * 60
	OpenAICodexScope                 = "openid profile email offline_access"
	OpenAIJWTAuthClaim               = "https://api.openai.com/auth"
)

// OpenAICodexOptions configures OpenAI Codex Browser PKCE & Headless Device-Code OAuth flows.
type OpenAICodexOptions struct {
	Originator        string
	CallbackHost      string
	CallbackPort      int // defaults to 1455 when 0; negative binds ephemeral port in tests
	AuthorizeURL      string
	TokenURL          string
	RedirectURI       string
	DeviceUserCodeURL string
	DeviceTokenURL    string
	VerificationURI   string
	DeviceRedirectURI string
	DeviceTimeoutSecs int
	HTTPClient        *http.Client
}

func resolveOpenAICodexOptions(opts OpenAICodexOptions) OpenAICodexOptions {
	if strings.TrimSpace(opts.Originator) == "" {
		opts.Originator = "pi"
	}
	if strings.TrimSpace(opts.CallbackHost) == "" {
		if envHost := strings.TrimSpace(os.Getenv("PI_OAUTH_CALLBACK_HOST")); envHost != "" {
			opts.CallbackHost = envHost
		} else {
			opts.CallbackHost = DefaultCallbackHost
		}
	}
	if opts.CallbackPort == 0 {
		opts.CallbackPort = DefaultCallbackPort
	} else if opts.CallbackPort < 0 {
		opts.CallbackPort = 0
	}
	if strings.TrimSpace(opts.AuthorizeURL) == "" {
		opts.AuthorizeURL = OpenAICodexAuthorizeURL
	}
	if strings.TrimSpace(opts.TokenURL) == "" {
		opts.TokenURL = OpenAICodexTokenURL
	}
	if strings.TrimSpace(opts.RedirectURI) == "" {
		opts.RedirectURI = OpenAICodexRedirectURI
	}
	if strings.TrimSpace(opts.DeviceUserCodeURL) == "" {
		opts.DeviceUserCodeURL = OpenAICodexDeviceUserCodeURL
	}
	if strings.TrimSpace(opts.DeviceTokenURL) == "" {
		opts.DeviceTokenURL = OpenAICodexDeviceTokenURL
	}
	if strings.TrimSpace(opts.VerificationURI) == "" {
		opts.VerificationURI = OpenAICodexDeviceVerificationURI
	}
	if strings.TrimSpace(opts.DeviceRedirectURI) == "" {
		opts.DeviceRedirectURI = OpenAICodexDeviceRedirectURI
	}
	if opts.DeviceTimeoutSecs <= 0 {
		opts.DeviceTimeoutSecs = OpenAICodexDeviceTimeoutSeconds
	}
	if opts.HTTPClient == nil {
		opts.HTTPClient = newHTTPClient()
	}
	return opts
}

// ExtractChatGPTAccountID decodes a ChatGPT/Codex OAuth JWT access token and returns chatgpt_account_id.
func ExtractChatGPTAccountID(accessToken string) (string, error) {
	parts := strings.Split(strings.TrimSpace(accessToken), ".")
	if len(parts) != 3 {
		return "", errors.New("failed to extract accountId from token: not a valid JWT")
	}
	payloadBytes, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		// Try standard padded base64url / base64 fallback
		payloadBytes, err = base64.URLEncoding.DecodeString(parts[1])
		if err != nil {
			return "", fmt.Errorf("failed to extract accountId from token: %w", err)
		}
	}
	var claims map[string]any
	if err := json.Unmarshal(payloadBytes, &claims); err != nil {
		return "", fmt.Errorf("failed to extract accountId from token: %w", err)
	}
	authObj, _ := claims[OpenAIJWTAuthClaim].(map[string]any)
	accountID, _ := authObj["chatgpt_account_id"].(string)
	accountID = strings.TrimSpace(accountID)
	if accountID == "" {
		return "", errors.New("failed to extract accountId from token: missing chatgpt_account_id claim")
	}
	return accountID, nil
}

// ParseCodexAuthorizationInput extracts code and optional state from a pasted callback URL,
// `code#state`, query string, or bare code string (matching pi-ai openai-codex.js).
func ParseCodexAuthorizationInput(raw string) (code, state string) {
	v := strings.TrimSpace(raw)
	if v == "" {
		return "", ""
	}
	if u, err := url.Parse(v); err == nil && u.Scheme != "" && u.Host != "" {
		return strings.TrimSpace(u.Query().Get("code")), strings.TrimSpace(u.Query().Get("state"))
	}
	if idx := strings.IndexByte(v, '#'); idx >= 0 {
		return strings.TrimSpace(v[:idx]), strings.TrimSpace(v[idx+1:])
	}
	if strings.Contains(v, "code=") {
		if q, err := url.ParseQuery(strings.TrimPrefix(v, "?")); err == nil {
			return strings.TrimSpace(q.Get("code")), strings.TrimSpace(q.Get("state"))
		}
	}
	return v, ""
}

// LoginOpenAICodexBrowser executes the OpenAI Codex Browser PKCE OAuth flow.
// When port 1455 is already occupied (e.g. by the Codex CLI), falls back cleanly to PromptManualInput.
func LoginOpenAICodexBrowser(ctx context.Context, interaction Interaction, opts OpenAICodexOptions) (ai.Credential, error) {
	rawPort := opts.CallbackPort
	customRedirect := strings.TrimSpace(opts.RedirectURI) != ""
	opts = resolveOpenAICodexOptions(opts)
	if rawPort < 0 {
		opts.CallbackPort = 0
	}

	verifier, challenge, err := GeneratePKCE()
	if err != nil {
		return ai.Credential{}, err
	}
	stateBuf := make([]byte, 16)
	if _, err := rand.Read(stateBuf); err != nil {
		return ai.Credential{}, err
	}
	state := hex.EncodeToString(stateBuf)

	type cbOutcome struct {
		code string
		err  error
	}
	cbCh := make(chan cbOutcome, 2)
	var once sync.Once
	deliver := func(o cbOutcome) {
		once.Do(func() { cbCh <- o })
	}

	var srv *http.Server
	redirectURI := opts.RedirectURI
	ln, listenErr := net.Listen("tcp", fmt.Sprintf("%s:%d", opts.CallbackHost, opts.CallbackPort))
	if listenErr == nil {
		actualPort := ln.Addr().(*net.TCPAddr).Port
		if !customRedirect && actualPort != DefaultCallbackPort {
			redirectURI = fmt.Sprintf("http://localhost:%d%s", actualPort, DefaultCallbackPath)
		}
		mux := http.NewServeMux()
		mux.HandleFunc(DefaultCallbackPath, func(w http.ResponseWriter, r *http.Request) {
			q := r.URL.Query()
			// Check state before anything else: any local page can request this URL, and only
			// the real authorization server knows the state, so nothing else may end the login.
			if strings.TrimSpace(q.Get("state")) != state {
				writeOAuthHTML(w, http.StatusBadRequest, "Invalid OAuth callback (state mismatch).", "")
				return
			}
			if errParam := strings.TrimSpace(q.Get("error")); errParam != "" {
				writeOAuthHTML(w, http.StatusBadRequest, "OpenAI authentication failed.", "Error: "+errParam)
				deliver(cbOutcome{err: fmt.Errorf("OpenAI Codex authorization failed: %s", errParam)})
				return
			}
			gotCode := strings.TrimSpace(q.Get("code"))
			if gotCode == "" {
				writeOAuthHTML(w, http.StatusBadRequest, "Invalid OAuth callback (missing code).", "")
				return
			}
			writeOAuthHTML(w, http.StatusOK, "OpenAI authentication completed. You can close this window.", "")
			deliver(cbOutcome{code: gotCode})
		})
		srv = &http.Server{Handler: mux}
		srv.SetKeepAlivesEnabled(false)
		go func() {
			_ = srv.Serve(ln)
		}()
		defer func() {
			_ = srv.Close()
			_ = ln.Close()
		}()
	} else {
		interaction.notifyCallbackUnavailable(opts.CallbackPort, listenErr)
	}
	if listenErr != nil && interaction.PromptManualInput == nil {
		return ai.Credential{}, fmt.Errorf("failed to bind OAuth callback server on %s:%d and no manual input prompt is available: %w", opts.CallbackHost, opts.CallbackPort, listenErr)
	}

	authURL, err := url.Parse(opts.AuthorizeURL)
	if err != nil {
		return ai.Credential{}, err
	}
	q := url.Values{}
	q.Set("response_type", "code")
	q.Set("client_id", OpenAICodexClientID)
	q.Set("redirect_uri", redirectURI)
	q.Set("scope", OpenAICodexScope)
	q.Set("code_challenge", challenge)
	q.Set("code_challenge_method", "S256")
	q.Set("state", state)
	q.Set("id_token_add_organizations", "true")
	q.Set("codex_cli_simplified_flow", "true")
	q.Set("originator", opts.Originator)
	authURL.RawQuery = q.Encode()

	interaction.notifyAuthURL(authURL.String(), "A browser window should open. Complete login to finish.")

	manualCtx, cancelManual := context.WithCancel(ctx)
	defer cancelManual()
	if interaction.PromptManualInput != nil {
		go func() {
			input, pErr := interaction.PromptManualInput(
				manualCtx,
				"Complete login in your browser, or paste the authorization code / redirect URL here:",
				redirectURI,
			)
			if pErr != nil || manualCtx.Err() != nil {
				return
			}
			parsedCode, parsedState := ParseCodexAuthorizationInput(input)
			if parsedState != "" && parsedState != state {
				deliver(cbOutcome{err: errors.New("state mismatch")})
				return
			}
			if parsedCode == "" {
				deliver(cbOutcome{err: errors.New("missing authorization code")})
				return
			}
			deliver(cbOutcome{code: parsedCode})
		}()
	}

	var code string
	select {
	case <-ctx.Done():
		return ai.Credential{}, errors.New("login cancelled")
	case out := <-cbCh:
		if out.err != nil {
			if ctx.Err() != nil {
				return ai.Credential{}, errors.New("login cancelled")
			}
			return ai.Credential{}, out.err
		}
		code = out.code
	}

	interaction.notifyProgress("Exchanging authorization code for Codex tokens...")
	return exchangeOpenAICodexCode(ctx, opts, code, verifier, redirectURI)
}

// LoginOpenAICodexDeviceCode executes OpenAI Codex's headless Device-Code OAuth flow
// (POST /api/accounts/deviceauth/usercode -> user visits /codex/device -> poll /api/accounts/deviceauth/token -> /oauth/token).
func LoginOpenAICodexDeviceCode(ctx context.Context, interaction Interaction, opts OpenAICodexOptions) (ai.Credential, error) {
	opts = resolveOpenAICodexOptions(opts)

	reqBody, _ := json.Marshal(map[string]string{"client_id": OpenAICodexClientID})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, opts.DeviceUserCodeURL, bytes.NewReader(reqBody))
	if err != nil {
		return ai.Credential{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := opts.HTTPClient.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return ai.Credential{}, errors.New("login cancelled")
		}
		return ai.Credential{}, err
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		if resp.StatusCode == http.StatusNotFound {
			return ai.Credential{}, errors.New("OpenAI Codex device code login is not enabled for this server; use browser login or verify the server URL")
		}
		return ai.Credential{}, fmt.Errorf("OpenAI Codex device code request failed (%d): %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err != nil {
		return ai.Credential{}, fmt.Errorf("invalid OpenAI Codex device code response: %w", err)
	}
	deviceAuthID, _ := raw["device_auth_id"].(string)
	userCode, _ := raw["user_code"].(string)
	var intervalSecs float64
	hasInterval := false
	switch v := raw["interval"].(type) {
	case float64:
		intervalSecs = v
		hasInterval = true
	case string:
		if parsed, pErr := strconv.ParseFloat(strings.TrimSpace(v), 64); pErr == nil {
			intervalSecs = parsed
			hasInterval = true
		}
	}
	if strings.TrimSpace(deviceAuthID) == "" || strings.TrimSpace(userCode) == "" || !hasInterval || intervalSecs < 0 {
		return ai.Credential{}, fmt.Errorf("invalid OpenAI Codex device code response: %s", strings.TrimSpace(string(body)))
	}

	interaction.notifyDeviceCode(DeviceCodePrompt{
		UserCode:         userCode,
		VerificationURI:  opts.VerificationURI,
		IntervalSeconds:  intervalSecs,
		ExpiresInSeconds: opts.DeviceTimeoutSecs,
	})

	deadline := time.Now().Add(time.Duration(opts.DeviceTimeoutSecs) * time.Second)
	pollInterval := time.Duration(intervalSecs * float64(time.Second))
	if pollInterval < 10*time.Millisecond {
		pollInterval = 10 * time.Millisecond
	}

	pollPayload, _ := json.Marshal(map[string]string{
		"device_auth_id": deviceAuthID,
		"user_code":      userCode,
	})

	for {
		if time.Now().After(deadline) {
			return ai.Credential{}, errors.New("device code expired before authorization was completed")
		}
		timer := time.NewTimer(pollInterval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ai.Credential{}, errors.New("login cancelled")
		case <-timer.C:
		}

		pReq, err := http.NewRequestWithContext(ctx, http.MethodPost, opts.DeviceTokenURL, bytes.NewReader(pollPayload))
		if err != nil {
			return ai.Credential{}, err
		}
		pReq.Header.Set("Content-Type", "application/json")
		pResp, err := opts.HTTPClient.Do(pReq)
		if err != nil {
			if ctx.Err() != nil {
				return ai.Credential{}, errors.New("login cancelled")
			}
			return ai.Credential{}, err
		}
		pBody, _ := io.ReadAll(io.LimitReader(pResp.Body, 64*1024))
		pResp.Body.Close()

		if pResp.StatusCode >= 200 && pResp.StatusCode < 300 {
			var tok struct {
				AuthorizationCode string `json:"authorization_code"`
				CodeVerifier      string `json:"code_verifier"`
			}
			if err := json.Unmarshal(pBody, &tok); err != nil || strings.TrimSpace(tok.AuthorizationCode) == "" || strings.TrimSpace(tok.CodeVerifier) == "" {
				return ai.Credential{}, fmt.Errorf("invalid OpenAI Codex device auth token response: %s", strings.TrimSpace(string(pBody)))
			}
			interaction.notifyProgress("Device authorized; exchanging authorization code for tokens...")
			return exchangeOpenAICodexCode(ctx, opts, tok.AuthorizationCode, tok.CodeVerifier, opts.DeviceRedirectURI)
		}

		if pResp.StatusCode == http.StatusForbidden || pResp.StatusCode == http.StatusNotFound {
			continue
		}

		errCode := extractDeviceErrorCode(pBody)
		switch errCode {
		case "deviceauth_authorization_pending", "authorization_pending":
			continue
		case "slow_down":
			pollInterval += 5 * time.Second
			continue
		default:
			return ai.Credential{}, fmt.Errorf("OpenAI Codex device auth failed (%d): %s", pResp.StatusCode, strings.TrimSpace(string(pBody)))
		}
	}
}

func extractDeviceErrorCode(body []byte) string {
	var parsed map[string]any
	if json.Unmarshal(body, &parsed) != nil {
		return ""
	}
	switch errVal := parsed["error"].(type) {
	case string:
		return errVal
	case map[string]any:
		if code, ok := errVal["code"].(string); ok {
			return code
		}
	}
	return ""
}

func exchangeOpenAICodexCode(ctx context.Context, opts OpenAICodexOptions, code, verifier, redirectURI string) (ai.Credential, error) {
	form := url.Values{}
	form.Set("grant_type", "authorization_code")
	form.Set("client_id", OpenAICodexClientID)
	form.Set("code", code)
	form.Set("code_verifier", verifier)
	form.Set("redirect_uri", redirectURI)
	return requestOpenAICodexCredential(ctx, opts, form, "exchange")
}

// RefreshOpenAICodexToken refreshes an OpenAI Codex OAuth token using client_id app_EMoamEEZ73f0CkXaXp7hrann.
func RefreshOpenAICodexToken(ctx context.Context, cred ai.Credential, opts OpenAICodexOptions) (ai.Credential, error) {
	opts = resolveOpenAICodexOptions(opts)
	if strings.TrimSpace(cred.Refresh) == "" {
		return ai.Credential{}, errors.New("OpenAI Codex token refresh error: missing refresh token")
	}
	form := url.Values{}
	form.Set("grant_type", "refresh_token")
	form.Set("refresh_token", cred.Refresh)
	form.Set("client_id", OpenAICodexClientID)
	return requestOpenAICodexCredential(ctx, opts, form, "refresh")
}

func requestOpenAICodexCredential(ctx context.Context, opts OpenAICodexOptions, form url.Values, op string) (ai.Credential, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, opts.TokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return ai.Credential{}, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")

	resp, err := opts.HTTPClient.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return ai.Credential{}, errors.New("login cancelled")
		}
		return ai.Credential{}, fmt.Errorf("OpenAI Codex token %s error: %w", op, err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(body))
		if msg == "" {
			msg = resp.Status
		}
		return ai.Credential{}, fmt.Errorf("OpenAI Codex token %s failed (%d): %s", op, resp.StatusCode, msg)
	}

	var tok struct {
		AccessToken  string  `json:"access_token"`
		RefreshToken string  `json:"refresh_token"`
		ExpiresIn    float64 `json:"expires_in"`
	}
	if err := json.Unmarshal(body, &tok); err != nil || strings.TrimSpace(tok.AccessToken) == "" || strings.TrimSpace(tok.RefreshToken) == "" || tok.ExpiresIn <= 0 {
		return ai.Credential{}, fmt.Errorf("OpenAI Codex token %s response is missing required fields", op) // the body may hold a token
	}
	accountID, err := ExtractChatGPTAccountID(tok.AccessToken)
	if err != nil {
		return ai.Credential{}, err
	}
	expires := ai.NowMillis() + int64(tok.ExpiresIn*1000) - ExpiryMarginMs
	return ai.Credential{
		Type:      ai.CredentialOAuth,
		Access:    tok.AccessToken,
		Refresh:   tok.RefreshToken,
		Expires:   expires,
		ClientID:  OpenAICodexClientID,
		AccountID: accountID,
	}, nil
}

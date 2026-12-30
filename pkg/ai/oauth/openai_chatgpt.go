package oauth

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"
	"sync"
	"syscall"

	"pi-go/pkg/ai"
)

const (
	OpenAIProviderID          = "openai"
	DynamicAgentClientID      = "dynamic_agent_client"
	DefaultAgentNameHint      = "Pi"
	OpenAIChatGPTAuthorizeURL = "https://auth.openai.com/api/accounts/authorize"
	OpenAIChatGPTTokenURL     = "https://auth.openai.com/api/accounts/oauth/token"
	OpenAIAPIResource         = "https://api.openai.com/v1"
	DefaultCallbackHost       = "127.0.0.1"
	DefaultCallbackPort       = 1455
	DefaultCallbackPath       = "/auth/callback"
	DirectTokenScope          = "chatgpt.tokens.use.direct"
	OpenAIChatGPTScope        = "openid profile email offline_access resource.invoke " + DirectTokenScope
	ExpiryMarginMs            = 3 * 60 * 1000
)

// OpenAIChatGPTOptions configures OpenAI's official "Sign in with ChatGPT" public-client OAuth flow.
type OpenAIChatGPTOptions struct {
	AgentDir     string
	DeviceID     string
	AgentName    string
	CallbackHost string
	// CallbackPort defaults to 1455 when 0; pass a negative value (e.g. -1) in tests to bind an ephemeral port.
	CallbackPort int
	AuthorizeURL string
	TokenURL     string
	Resource     string
	HTTPClient   *http.Client
}

// ChatGPTCallbackResult holds the authorization code and dynamically issued client_id returned by OpenAI.
type ChatGPTCallbackResult struct {
	Code     string
	ClientID string
}

var (
	errOAuthStateMissing  = errors.New("missing OAuth state")
	errOAuthStateMismatch = errors.New("OAuth state mismatch")
)

// authorizationDeniedError is an "error" parameter returned by the authorization server.
type authorizationDeniedError string

func (e authorizationDeniedError) Error() string {
	return "ChatGPT authorization failed: " + string(e)
}

// ParseOpenAIChatGPTCallback validates query parameters from OpenAI's dynamic-client OAuth callback.
func ParseOpenAIChatGPTCallback(u *url.URL, expectedState string) (ChatGPTCallbackResult, error) {
	if u == nil {
		return ChatGPTCallbackResult{}, errors.New("invalid callback URL")
	}
	q := u.Query()
	// Check state before anything else: only the real authorization server knows it, so a
	// forged callback must not be able to report a failure.
	state := q.Get("state")
	if state == "" {
		return ChatGPTCallbackResult{}, errOAuthStateMissing
	}
	if state != expectedState {
		return ChatGPTCallbackResult{}, errOAuthStateMismatch
	}
	if errParam := strings.TrimSpace(q.Get("error")); errParam != "" {
		return ChatGPTCallbackResult{}, authorizationDeniedError(errParam)
	}
	code := strings.TrimSpace(q.Get("code"))
	if code == "" {
		return ChatGPTCallbackResult{}, errors.New("missing authorization code")
	}
	clientID := strings.TrimSpace(q.Get("client_id"))
	if clientID == "" {
		return ChatGPTCallbackResult{}, errors.New("OpenAI OAuth registration callback did not contain an issued client ID")
	}
	return ChatGPTCallbackResult{Code: code, ClientID: clientID}, nil
}

// ParseOpenAIChatGPTManualCallback validates a user-pasted final redirect URL.
func ParseOpenAIChatGPTManualCallback(rawInput, expectedRedirectURI, expectedState string) (ChatGPTCallbackResult, error) {
	parsed, err := url.Parse(strings.TrimSpace(rawInput))
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return ChatGPTCallbackResult{}, errors.New("paste the full callback URL from the browser")
	}
	exp, err := url.Parse(expectedRedirectURI)
	if err == nil {
		if !strings.EqualFold(parsed.Scheme, exp.Scheme) || !strings.EqualFold(parsed.Host, exp.Host) || parsed.Path != exp.Path {
			return ChatGPTCallbackResult{}, fmt.Errorf("the pasted callback URL must start with %s", expectedRedirectURI)
		}
	}
	return ParseOpenAIChatGPTCallback(parsed, expectedState)
}

func resolveOpenAIChatGPTOptions(opts OpenAIChatGPTOptions) OpenAIChatGPTOptions {
	if strings.TrimSpace(opts.AgentName) == "" {
		opts.AgentName = DefaultAgentNameHint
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
		opts.AuthorizeURL = OpenAIChatGPTAuthorizeURL
	}
	if strings.TrimSpace(opts.TokenURL) == "" {
		opts.TokenURL = OpenAIChatGPTTokenURL
	}
	if strings.TrimSpace(opts.Resource) == "" {
		opts.Resource = OpenAIAPIResource
	}
	if opts.HTTPClient == nil {
		opts.HTTPClient = newHTTPClient()
	}
	return opts
}

// LoginOpenAIChatGPT runs OpenAI's official "Sign in with ChatGPT" dynamic public-client OAuth flow,
// returning an ai.Credential ready for auth.json under provider "openai" -> https://api.openai.com/v1/responses.
func LoginOpenAIChatGPT(ctx context.Context, interaction Interaction, opts OpenAIChatGPTOptions) (ai.Credential, error) {
	rawPort := opts.CallbackPort
	opts = resolveOpenAIChatGPTOptions(opts)
	if rawPort < 0 {
		opts.CallbackPort = 0
	}

	deviceID := strings.TrimSpace(opts.DeviceID)
	if deviceID == "" {
		var err error
		deviceID, err = EnsureDeviceID(opts.AgentDir)
		if err != nil {
			return ai.Credential{}, err
		}
	}
	hostURI, err := AgentHostURI(deviceID)
	if err != nil {
		return ai.Credential{}, err
	}

	verifier, challenge, err := GeneratePKCE()
	if err != nil {
		return ai.Credential{}, err
	}
	state, err := randomBase64URL(32)
	if err != nil {
		return ai.Credential{}, err
	}
	nonce, err := randomBase64URL(32)
	if err != nil {
		return ai.Credential{}, err
	}

	bindAddr := fmt.Sprintf("%s:%d", opts.CallbackHost, opts.CallbackPort)
	ln, listenErr := net.Listen("tcp", bindAddr)
	callbackPort := opts.CallbackPort
	if listenErr == nil {
		callbackPort = ln.Addr().(*net.TCPAddr).Port
	} else {
		interaction.notifyCallbackUnavailable(opts.CallbackPort, listenErr)
		if interaction.PromptManualInput == nil {
			if errors.Is(listenErr, syscall.EADDRINUSE) {
				return ai.Credential{}, fmt.Errorf("port %d is in use, probably by an unfinished login in another pi session or by the Codex CLI; cancel that login and try again", opts.CallbackPort)
			}
			return ai.Credential{}, fmt.Errorf("starting OAuth callback listener on %s: %w", bindAddr, listenErr)
		}
	}
	redirectURI := fmt.Sprintf("http://127.0.0.1:%d%s", callbackPort, DefaultCallbackPath)

	type cbOutcome struct {
		res ChatGPTCallbackResult
		err error
	}
	cbCh := make(chan cbOutcome, 2)
	var once sync.Once
	deliver := func(o cbOutcome) {
		once.Do(func() { cbCh <- o })
	}

	mux := http.NewServeMux()
	mux.HandleFunc(DefaultCallbackPath, func(w http.ResponseWriter, r *http.Request) {
		u := *r.URL
		res, parseErr := ParseOpenAIChatGPTCallback(&u, state)
		var denied authorizationDeniedError
		if errors.As(parseErr, &denied) {
			writeOAuthHTML(w, http.StatusBadRequest, "ChatGPT was not connected.", "Error: "+string(denied))
			deliver(cbOutcome{err: parseErr})
			return
		}
		if parseErr != nil {
			// Do not terminate the server on stray requests with mismatched state; return 400 HTML.
			writeOAuthHTML(w, http.StatusBadRequest, parseErr.Error(), "")
			return
		}
		writeOAuthHTML(w, http.StatusOK, "ChatGPT authentication completed. You can close this window.", "")
		deliver(cbOutcome{res: res})
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		writeOAuthHTML(w, http.StatusNotFound, "Callback route not found.", "")
	})

	if listenErr == nil {
		srv := &http.Server{Handler: mux}
		// Disable keep-alives so spare browser connections never linger into subsequent logins.
		srv.SetKeepAlivesEnabled(false)
		go func() {
			if sErr := srv.Serve(ln); sErr != nil && !errors.Is(sErr, http.ErrServerClosed) {
				deliver(cbOutcome{err: sErr})
			}
		}()
		defer func() {
			_ = srv.Close()
			_ = ln.Close()
		}()
	}

	authURL, err := url.Parse(opts.AuthorizeURL)
	if err != nil {
		return ai.Credential{}, fmt.Errorf("invalid authorize URL: %w", err)
	}
	q := url.Values{}
	q.Set("client_id", DynamicAgentClientID)
	q.Set("agent_name_hint", opts.AgentName)
	q.Set("ext_agent_host_id", hostURI)
	q.Set("response_type", "code")
	q.Set("redirect_uri", redirectURI)
	q.Set("resource", opts.Resource)
	q.Set("scope", OpenAIChatGPTScope)
	q.Set("state", state)
	q.Set("code_challenge", challenge)
	q.Set("code_challenge_method", "S256")
	q.Set("nonce", nonce)
	authURL.RawQuery = q.Encode()

	interaction.notifyAuthURL(
		authURL.String(),
		"Complete sign-in in your browser. If the callback does not complete automatically, paste the final redirect URL.",
	)

	manualCtx, cancelManual := context.WithCancel(ctx)
	defer cancelManual()
	if interaction.PromptManualInput != nil {
		go func() {
			input, pErr := interaction.PromptManualInput(
				manualCtx,
				"Complete login in your browser, or paste the final redirect URL here:",
				redirectURI,
			)
			if pErr != nil || manualCtx.Err() != nil {
				return
			}
			res, parseErr := ParseOpenAIChatGPTManualCallback(input, redirectURI, state)
			deliver(cbOutcome{res: res, err: parseErr})
		}()
	}

	var callbackRes ChatGPTCallbackResult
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
		callbackRes = out.res
	}

	interaction.notifyProgress("Exchanging authorization code for tokens...")
	return exchangeOpenAIChatGPTCode(ctx, opts, callbackRes.Code, verifier, callbackRes.ClientID, redirectURI)
}

func exchangeOpenAIChatGPTCode(ctx context.Context, opts OpenAIChatGPTOptions, code, verifier, clientID, redirectURI string) (ai.Credential, error) {
	form := url.Values{}
	form.Set("grant_type", "authorization_code")
	form.Set("client_id", clientID)
	form.Set("code", code)
	form.Set("code_verifier", verifier)
	form.Set("redirect_uri", redirectURI)
	form.Set("resource", opts.Resource)

	tok, err := requestOpenAIChatGPTToken(ctx, opts, form)
	if err != nil {
		return ai.Credential{}, err
	}
	if strings.TrimSpace(tok.IDToken) == "" {
		return ai.Credential{}, errors.New("OpenAI OAuth token response did not contain an ID token")
	}
	return credentialFromOpenAIChatGPTToken(tok, clientID)
}

// RefreshOpenAIChatGPTToken exchanges a stored refresh_token + dynamically issued clientId
// for a fresh direct-API ChatGPT access token.
func RefreshOpenAIChatGPTToken(ctx context.Context, cred ai.Credential, opts OpenAIChatGPTOptions) (ai.Credential, error) {
	opts = resolveOpenAIChatGPTOptions(opts)
	clientID := strings.TrimSpace(cred.ClientID)
	if clientID == "" {
		return ai.Credential{}, errors.New("stored OpenAI OAuth credential does not contain an issued client ID; reconnect ChatGPT")
	}
	if strings.TrimSpace(cred.Refresh) == "" {
		return ai.Credential{}, errors.New("stored OpenAI OAuth credential does not contain a refresh token; reconnect ChatGPT")
	}
	form := url.Values{}
	form.Set("grant_type", "refresh_token")
	form.Set("client_id", clientID)
	form.Set("refresh_token", cred.Refresh)
	form.Set("resource", opts.Resource)

	tok, err := requestOpenAIChatGPTToken(ctx, opts, form)
	if err != nil {
		return ai.Credential{}, err
	}
	return credentialFromOpenAIChatGPTToken(tok, clientID)
}

type openAIChatGPTTokenPayload struct {
	AccessToken  string  `json:"access_token"`
	RefreshToken string  `json:"refresh_token"`
	IDToken      string  `json:"id_token"`
	Scope        string  `json:"scope"`
	ExpiresIn    float64 `json:"expires_in"`
}

func requestOpenAIChatGPTToken(ctx context.Context, opts OpenAIChatGPTOptions, form url.Values) (openAIChatGPTTokenPayload, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, opts.TokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return openAIChatGPTTokenPayload{}, err
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")

	resp, err := opts.HTTPClient.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return openAIChatGPTTokenPayload{}, errors.New("login cancelled")
		}
		return openAIChatGPTTokenPayload{}, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(body))
		if msg == "" {
			msg = resp.Status
		}
		return openAIChatGPTTokenPayload{}, fmt.Errorf("OpenAI OAuth token request failed (%d): %s", resp.StatusCode, msg)
	}
	var raw any
	if err := json.Unmarshal(body, &raw); err != nil {
		return openAIChatGPTTokenPayload{}, fmt.Errorf("OpenAI OAuth token response parse error: %w", err)
	}
	if _, isObj := raw.(map[string]any); !isObj {
		return openAIChatGPTTokenPayload{}, errors.New("OpenAI OAuth token response must be an object")
	}
	var tok openAIChatGPTTokenPayload
	if err := json.Unmarshal(body, &tok); err != nil {
		return openAIChatGPTTokenPayload{}, fmt.Errorf("OpenAI OAuth token response decode error: %w", err)
	}
	return tok, nil
}

func credentialFromOpenAIChatGPTToken(tok openAIChatGPTTokenPayload, clientID string) (ai.Credential, error) {
	if strings.TrimSpace(tok.AccessToken) == "" {
		return ai.Credential{}, errors.New("OpenAI OAuth token response has invalid access_token")
	}
	if strings.TrimSpace(tok.RefreshToken) == "" {
		return ai.Credential{}, errors.New("OpenAI OAuth token response has invalid refresh_token")
	}
	if strings.TrimSpace(tok.Scope) == "" {
		return ai.Credential{}, errors.New("OpenAI OAuth token response has invalid scope")
	}
	if tok.ExpiresIn <= 0 {
		return ai.Credential{}, errors.New("OpenAI OAuth token response has invalid expires_in")
	}
	scopes := strings.Fields(tok.Scope)
	if !slices.Contains(scopes, DirectTokenScope) {
		return ai.Credential{}, fmt.Errorf("OpenAI OAuth grant did not include %s", DirectTokenScope)
	}
	expires := ai.NowMillis() + int64(tok.ExpiresIn*1000) - ExpiryMarginMs
	return ai.Credential{
		Type:     ai.CredentialOAuth,
		Access:   tok.AccessToken,
		Refresh:  tok.RefreshToken,
		Expires:  expires,
		ClientID: clientID,
		Scopes:   scopes,
	}, nil
}

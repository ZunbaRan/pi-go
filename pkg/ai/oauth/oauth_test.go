package oauth_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/oauth"
)

func makeFakeCodexJWT(accountID string) string {
	hdr := base64.RawURLEncoding.EncodeToString([]byte(`{"alg":"RS256","typ":"JWT"}`))
	payloadBytes, _ := json.Marshal(map[string]any{
		"sub": "user_123",
		oauth.OpenAIJWTAuthClaim: map[string]any{
			"chatgpt_account_id": accountID,
		},
	})
	payload := base64.RawURLEncoding.EncodeToString(payloadBytes)
	sig := base64.RawURLEncoding.EncodeToString([]byte("fake-sig"))
	return hdr + "." + payload + "." + sig
}

func TestRFC7636PKCEAndDeviceIDPersistence(t *testing.T) {
	// RFC 7636 Appendix B test vector
	const rfcVerifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
	const rfcChallenge = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
	if got := oauth.ComputePKCEChallenge(rfcVerifier); got != rfcChallenge {
		t.Fatalf("ComputePKCEChallenge = %q, want RFC 7636 %q", got, rfcChallenge)
	}

	v, c, err := oauth.GeneratePKCE()
	if err != nil {
		t.Fatalf("GeneratePKCE failed: %v", err)
	}
	if len(v) < 43 || oauth.ComputePKCEChallenge(v) != c {
		t.Fatalf("invalid generated PKCE pair: verifier=%q challenge=%q", v, c)
	}

	dir := t.TempDir()
	settingsPath := filepath.Join(dir, "settings.json")
	if err := os.WriteFile(settingsPath, []byte(`{"defaultProvider":"openai","customFlag":true}`), 0o600); err != nil {
		t.Fatal(err)
	}

	id1, err := oauth.EnsureDeviceID(dir)
	if err != nil || !oauth.IsValidUUID(id1) {
		t.Fatalf("EnsureDeviceID(1) = %q, err=%v", id1, err)
	}
	id2, err := oauth.EnsureDeviceID(dir)
	if err != nil || id2 != id1 {
		t.Fatalf("EnsureDeviceID(2) = %q, want stable %q (err=%v)", id2, id1, err)
	}

	raw, _ := os.ReadFile(settingsPath)
	var saved map[string]any
	if err := json.Unmarshal(raw, &saved); err != nil {
		t.Fatalf("settings.json corrupted: %v", err)
	}
	if saved["defaultProvider"] != "openai" || saved["customFlag"] != true {
		t.Fatalf("existing settings lost: %+v", saved)
	}
	hostURI, err := oauth.AgentHostURI(id1)
	if err != nil || hostURI != "urn:uuid:"+id1 {
		t.Fatalf("AgentHostURI = %q, err=%v", hostURI, err)
	}
}

func TestOpenAIChatGPTDynamicClientLoginRefreshAndSingleflightAuthStorage(t *testing.T) {
	var seenChallenge string
	var tokenCalls atomic.Int32

	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tokenCalls.Add(1)
		if err := r.ParseForm(); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		grant := r.FormValue("grant_type")
		switch grant {
		case "authorization_code":
			if r.FormValue("client_id") != "dyn_client_issued_99" {
				http.Error(w, "wrong issued client_id", http.StatusBadRequest)
				return
			}
			if r.FormValue("resource") != oauth.OpenAIAPIResource {
				http.Error(w, "missing resource", http.StatusBadRequest)
				return
			}
			verifier := r.FormValue("code_verifier")
			if oauth.ComputePKCEChallenge(verifier) != seenChallenge {
				http.Error(w, "PKCE S256 mismatch", http.StatusBadRequest)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"access_token":  "chatgpt_direct_tok_1",
				"refresh_token": "chatgpt_refresh_tok_1",
				"id_token":      "eyJ.fake.idtoken",
				"scope":         oauth.OpenAIChatGPTScope,
				"expires_in":    3600,
			})

		case "refresh_token":
			if r.FormValue("client_id") != "dyn_client_issued_99" || r.FormValue("refresh_token") != "chatgpt_refresh_tok_1" {
				http.Error(w, "invalid refresh params", http.StatusUnauthorized)
				return
			}
			time.Sleep(30 * time.Millisecond)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"access_token":  "chatgpt_direct_tok_refreshed_2",
				"refresh_token": "chatgpt_refresh_tok_2",
				"scope":         oauth.OpenAIChatGPTScope,
				"expires_in":    3600,
			})

		default:
			http.Error(w, "unsupported grant_type", http.StatusBadRequest)
		}
	}))
	defer tokenSrv.Close()

	agentDir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	var authURLErr error
	interaction := oauth.Interaction{
		OnAuthURL: func(rawAuthURL, _ string) {
			u, err := url.Parse(rawAuthURL)
			if err != nil {
				authURLErr = err
				return
			}
			q := u.Query()
			if q.Get("client_id") != oauth.DynamicAgentClientID {
				authURLErr = fmt.Errorf("client_id = %q, want %q", q.Get("client_id"), oauth.DynamicAgentClientID)
				return
			}
			if q.Get("code_challenge_method") != "S256" || !strings.HasPrefix(q.Get("ext_agent_host_id"), "urn:uuid:") {
				authURLErr = fmt.Errorf("invalid PKCE or host ID in %s", rawAuthURL)
				return
			}
			if !strings.Contains(q.Get("scope"), oauth.DirectTokenScope) {
				authURLErr = fmt.Errorf("missing direct token scope in %q", q.Get("scope"))
				return
			}
			seenChallenge = q.Get("code_challenge")
			redirectURI := q.Get("redirect_uri")
			state := q.Get("state")

			go func() {
				// 1. Simulate a stray request with wrong state — callback server must return 400 and stay alive!
				badResp, err := http.Get(redirectURI + "?code=stray&state=wrong_state&client_id=bad")
				if err == nil {
					_ = badResp.Body.Close()
				}
				// 2. Send real browser callback with dynamically issued client_id
				cbURL := fmt.Sprintf("%s?code=auth_code_abc&state=%s&client_id=dyn_client_issued_99",
					redirectURI, url.QueryEscape(state))
				goodResp, err := http.Get(cbURL)
				if err == nil {
					_ = goodResp.Body.Close()
				}
			}()
		},
	}

	cred, err := oauth.LoginOpenAIChatGPT(ctx, interaction, oauth.OpenAIChatGPTOptions{
		AgentDir:     agentDir,
		CallbackPort: -1, // ephemeral loopback port
		AuthorizeURL: tokenSrv.URL + "/authorize",
		TokenURL:     tokenSrv.URL + "/token",
	})
	if err != nil {
		t.Fatalf("LoginOpenAIChatGPT failed: %v", err)
	}
	if authURLErr != nil {
		t.Fatalf("authorize URL check failed: %v", authURLErr)
	}
	if cred.Access != "chatgpt_direct_tok_1" || cred.ClientID != "dyn_client_issued_99" {
		t.Fatalf("unexpected credential: %+v", cred)
	}

	// Verify validation failures on missing direct scope or missing issued client_id
	badURL, _ := url.Parse("http://127.0.0.1:1455/auth/callback?code=c1&state=s1")
	if _, err := oauth.ParseOpenAIChatGPTCallback(badURL, "s1"); err == nil || !strings.Contains(err.Error(), "issued client ID") {
		t.Fatalf("expected missing issued client ID error, got %v", err)
	}

	// Test singleflight auto-refresh in ai.AuthStorage across 16 concurrent goroutines
	authPath := filepath.Join(agentDir, "auth.json")
	store, err := ai.LoadAuthStorage(authPath)
	if err != nil {
		t.Fatal(err)
	}
	expiredCred := cred
	expiredCred.Expires = ai.NowMillis() - 5000 // expired 5s ago
	if err := store.Set("openai", expiredCred); err != nil {
		t.Fatal(err)
	}

	var refreshHits atomic.Int32
	store.SetRefresher("openai", func(rCtx context.Context, c ai.Credential) (ai.Credential, error) {
		refreshHits.Add(1)
		return oauth.RefreshOpenAIChatGPTToken(rCtx, c, oauth.OpenAIChatGPTOptions{
			TokenURL: tokenSrv.URL + "/token",
		})
	})

	var wg sync.WaitGroup
	errs := make(chan error, 16)
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			tok, ok, rErr := store.ResolveOrRefreshKey(ctx, "openai", nil)
			if rErr != nil {
				errs <- rErr
				return
			}
			if !ok || tok != "chatgpt_direct_tok_refreshed_2" {
				errs <- fmt.Errorf("got tok=%q ok=%v, want chatgpt_direct_tok_refreshed_2", tok, ok)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Fatalf("concurrent refresh error: %v", e)
	}
	if hits := refreshHits.Load(); hits != 1 {
		t.Fatalf("expected singleflight refreshHits == 1, got %d", hits)
	}

	// Reload from disk and verify persisted refreshed token + 0600 file mode
	info, err := os.Stat(authPath)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Errorf("auth.json mode = %o, want 0600", info.Mode().Perm())
	}
	reloaded, err := ai.LoadAuthStorage(authPath)
	if err != nil {
		t.Fatal(err)
	}
	gotTok, ok := reloaded.ResolveKey("openai", nil)
	if !ok || gotTok != "chatgpt_direct_tok_refreshed_2" {
		t.Fatalf("persisted token = %q (ok=%v), want chatgpt_direct_tok_refreshed_2", gotTok, ok)
	}
}

func TestOpenAICodexBrowserAndDeviceCodeOAuthFlows(t *testing.T) {
	jwtBrowser := makeFakeCodexJWT("acct_browser_777")
	jwtDevice := makeFakeCodexJWT("acct_device_888")

	var pollAttempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/accounts/deviceauth/usercode":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"device_auth_id": "dev_auth_42",
				"user_code":      "ABCD-1234",
				"interval":       "0.02", // 20ms for fast unit test
			})

		case "/api/accounts/deviceauth/token":
			n := pollAttempts.Add(1)
			if n == 1 {
				w.WriteHeader(http.StatusForbidden) // 403 -> pending per upstream openai-codex.js
				return
			}
			if n == 2 {
				w.WriteHeader(http.StatusBadRequest)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"error": map[string]any{"code": "deviceauth_authorization_pending"},
				})
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"authorization_code": "dev_exch_code_9",
				"code_verifier":      "dev_server_verifier_9",
			})

		case "/oauth/token":
			_ = r.ParseForm()
			code := r.FormValue("code")
			tok := jwtBrowser
			if code == "dev_exch_code_9" {
				if r.FormValue("redirect_uri") != oauth.OpenAICodexDeviceRedirectURI {
					http.Error(w, "wrong device redirect_uri", http.StatusBadRequest)
					return
				}
				tok = jwtDevice
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"access_token":  tok,
				"refresh_token": "codex_ref_1",
				"expires_in":    1800,
			})
		}
	}))
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	// 1. Browser PKCE flow via pasted code#state manual fallback
	var capturedState string
	stateReady := make(chan struct{})
	browserCred, err := oauth.LoginOpenAICodexBrowser(ctx, oauth.Interaction{
		OnAuthURL: func(rawURL, _ string) {
			u, _ := url.Parse(rawURL)
			capturedState = u.Query().Get("state")
			close(stateReady)
		},
		PromptManualInput: func(pCtx context.Context, _, _ string) (string, error) {
			select {
			case <-pCtx.Done():
				return "", pCtx.Err()
			case <-stateReady:
				return "browser_code_1#" + capturedState, nil
			}
		},
	}, oauth.OpenAICodexOptions{
		CallbackPort: -1,
		AuthorizeURL: srv.URL + "/oauth/authorize",
		TokenURL:     srv.URL + "/oauth/token",
	})
	if err != nil {
		t.Fatalf("LoginOpenAICodexBrowser failed: %v", err)
	}
	if browserCred.AccountID != "acct_browser_777" {
		t.Fatalf("browser AccountID = %q, want acct_browser_777", browserCred.AccountID)
	}

	// 2. Headless Device-Code flow
	var sawPrompt oauth.DeviceCodePrompt
	devCred, err := oauth.LoginOpenAICodexDeviceCode(ctx, oauth.Interaction{
		OnDeviceCode: func(p oauth.DeviceCodePrompt) {
			sawPrompt = p
		},
	}, oauth.OpenAICodexOptions{
		DeviceUserCodeURL: srv.URL + "/api/accounts/deviceauth/usercode",
		DeviceTokenURL:    srv.URL + "/api/accounts/deviceauth/token",
		TokenURL:          srv.URL + "/oauth/token",
	})
	if err != nil {
		t.Fatalf("LoginOpenAICodexDeviceCode failed: %v", err)
	}
	if sawPrompt.UserCode != "ABCD-1234" || devCred.AccountID != "acct_device_888" {
		t.Fatalf("unexpected device flow result: prompt=%+v cred=%+v", sawPrompt, devCred)
	}
	if pollAttempts.Load() != 3 {
		t.Fatalf("expected 3 device poll attempts, got %d", pollAttempts.Load())
	}
}

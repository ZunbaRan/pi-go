package oauth

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/pkg/ai"
)

func TestChatGPTCallbackChecksStateBeforeError(t *testing.T) {
	_, err := ParseOpenAIChatGPTCallback(&url.URL{RawQuery: "error=access_denied&state=forged"}, "real")
	if err == nil || strings.Contains(err.Error(), "access_denied") {
		t.Errorf("forged error was accepted: %v", err)
	}
	_, err = ParseOpenAIChatGPTCallback(&url.URL{RawQuery: "error=access_denied&state=real"}, "real")
	if err == nil || !strings.Contains(err.Error(), "access_denied") {
		t.Errorf("genuine error was lost: %v", err)
	}
}

// A page in the user's browser can hit the loopback port, but must not be able to end the login.
func TestCodexLoginSurvivesForgedCallback(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	got := make(chan error, 1)
	in := Interaction{OnAuthURL: func(raw, _ string) {
		go func() {
			u, _ := url.Parse(raw)
			cb, state := u.Query().Get("redirect_uri"), u.Query().Get("state")
			for _, q := range []string{"?error=access_denied", "?error=access_denied&state=forged", "?error=server_error&state=" + state} {
				resp, err := http.Get(cb + q)
				if err != nil {
					got <- err
					return
				}
				resp.Body.Close()
			}
		}()
	}}
	_, err := LoginOpenAICodexBrowser(ctx, in, OpenAICodexOptions{CallbackPort: -1})
	if err == nil || !strings.Contains(err.Error(), "server_error") {
		t.Errorf("login ended with %v, want the genuine server_error", err)
	}
	select {
	case err := <-got:
		t.Error(err)
	default:
	}
}

func TestBusyCallbackPortIsReported(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	port := ln.Addr().(*net.TCPAddr).Port
	for name, login := range map[string]func(context.Context, Interaction) error{
		"codex": func(ctx context.Context, in Interaction) error {
			_, err := LoginOpenAICodexBrowser(ctx, in, OpenAICodexOptions{CallbackHost: "127.0.0.1", CallbackPort: port})
			return err
		},
		"chatgpt": func(ctx context.Context, in Interaction) error {
			_, err := LoginOpenAIChatGPT(ctx, in, OpenAIChatGPTOptions{CallbackHost: "127.0.0.1", CallbackPort: port, AgentDir: t.TempDir()})
			return err
		},
	} {
		var progress []string
		ctx, cancel := context.WithCancel(context.Background())
		in := Interaction{
			OnProgress: func(m string) { progress = append(progress, m) },
			PromptManualInput: func(ctx context.Context, _, _ string) (string, error) {
				cancel()
				return "", errors.New("no input")
			},
		}
		if err := login(ctx, in); err == nil {
			t.Errorf("%s: login succeeded", name)
		}
		cancel()
		if len(progress) == 0 || !strings.Contains(progress[0], "busy") {
			t.Errorf("%s: progress = %q", name, progress)
		}
	}
}

func copilotServer(t *testing.T, polls ...string) (GitHubCopilotOptions, *[]time.Duration) {
	t.Helper()
	var n atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("POST /device", func(w http.ResponseWriter, r *http.Request) {
		if r.FormValue("client_id") != GitHubCopilotClientID {
			t.Errorf("client_id = %q", r.FormValue("client_id"))
		}
		io.WriteString(w, `{"device_code":"dc","user_code":"AB-CD","verification_uri":"https://github.com/login/device","expires_in":900,"interval":7}`)
	})
	mux.HandleFunc("POST /token", func(w http.ResponseWriter, r *http.Request) {
		if r.FormValue("device_code") != "dc" {
			t.Errorf("device_code = %q", r.FormValue("device_code"))
		}
		io.WriteString(w, polls[min(int(n.Add(1)), len(polls))-1])
	})
	mux.HandleFunc("GET /copilot", func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("Authorization") {
		case "token gh":
			json.NewEncoder(w).Encode(map[string]any{"token": "tid=1", "expires_at": 2_000_000_000})
		case "token flaky":
			w.WriteHeader(503)
		default:
			w.WriteHeader(401)
		}
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	var waits []time.Duration
	return GitHubCopilotOptions{
		DeviceCodeURL: srv.URL + "/device", AccessTokenURL: srv.URL + "/token", CopilotTokenURL: srv.URL + "/copilot",
		wait: func(ctx context.Context, d time.Duration) error { waits = append(waits, d); return ctx.Err() },
	}, &waits
}

func TestGitHubCopilotDeviceLogin(t *testing.T) {
	opts, waits := copilotServer(t, `{"error":"authorization_pending"}`, `{"error":"slow_down"}`, `{"error":"slow_down","interval":30}`, `{"access_token":"gh"}`)
	var prompt DeviceCodePrompt
	cred, err := LoginGitHubCopilotDevice(context.Background(), Interaction{OnDeviceCode: func(p DeviceCodePrompt) { prompt = p }}, opts)
	if err != nil {
		t.Fatal(err)
	}
	if prompt.UserCode != "AB-CD" || prompt.IntervalSeconds != 7 {
		t.Errorf("prompt = %+v", prompt)
	}
	want := []time.Duration{7 * time.Second, 7 * time.Second, 12 * time.Second, 30 * time.Second}
	if len(*waits) != len(want) {
		t.Fatalf("waits = %v", *waits)
	}
	for i := range want {
		if (*waits)[i] != want[i] {
			t.Fatalf("waits = %v, want %v", *waits, want)
		}
	}
	if cred.Type != ai.CredentialOAuth || cred.Access != "tid=1" || cred.Refresh != "gh" || cred.Expires != (2_000_000_000-300)*1000 {
		t.Errorf("credential = %+v", cred)
	}
}

func TestGitHubCopilotDeviceLoginFailures(t *testing.T) {
	for reply, want := range map[string]string{
		`{"error":"access_denied"}`:                         "denied",
		`{"error":"expired_token"}`:                         "expired",
		`{"error":"authorization_pending"}`:                 "expired", // never approved
		`{"error":"odd","error_description":"weird thing"}`: "weird thing",
	} {
		opts, _ := copilotServer(t, reply)
		if _, err := LoginGitHubCopilotDevice(context.Background(), Interaction{}, opts); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: err = %v", reply, err)
		}
	}
}

func TestGitHubCopilotRefresh(t *testing.T) {
	opts, _ := copilotServer(t, "")
	cred, err := RefreshGitHubCopilotToken(context.Background(), ai.Credential{Refresh: "gh", AccountID: "me"}, opts)
	if err != nil || cred.Access != "tid=1" || cred.Refresh != "gh" || cred.AccountID != "me" {
		t.Errorf("credential = %+v, %v", cred, err)
	}
	if _, err := RefreshGitHubCopilotToken(context.Background(), ai.Credential{Refresh: "revoked"}, opts); !errors.Is(err, ErrGitHubCopilotSignInExpired) {
		t.Errorf("revoked: %v", err)
	}
	if _, err := RefreshGitHubCopilotToken(context.Background(), ai.Credential{Refresh: "flaky"}, opts); err == nil || errors.Is(err, ErrGitHubCopilotSignInExpired) {
		t.Errorf("an outage must not look like a revoked sign-in: %v", err)
	}
}

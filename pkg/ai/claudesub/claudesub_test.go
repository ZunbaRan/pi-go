package claudesub

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestBuildAuthorizeURLUsesDistinctState(t *testing.T) {
	uStr, verifier, state, err := BuildAuthorizeURL("", "", "", "")
	if err != nil {
		t.Fatalf("BuildAuthorizeURL: %v", err)
	}
	if verifier == "" || state == "" || verifier == state {
		t.Fatalf("expected distinct non-empty verifier and state, got verifier=%q state=%q", verifier, state)
	}
	u, err := url.Parse(uStr)
	if err != nil {
		t.Fatalf("url.Parse: %v", err)
	}
	if got := u.Query().Get("state"); got != state {
		t.Errorf("query state = %q, want %q", got, state)
	}
	if strings.Contains(uStr, verifier) {
		t.Errorf("PKCE verifier leaked into authorize URL: %s", uStr)
	}
}

func TestParseManualCodeValidatesState(t *testing.T) {
	code, st, err := ParseManualCode("abc123#state_ok", "state_ok")
	if err != nil || code != "abc123" || st != "state_ok" {
		t.Fatalf("got (%q, %q, %v)", code, st, err)
	}
	if _, _, err := ParseManualCode("abc123#forged_state", "state_ok"); err == nil {
		t.Fatal("expected state mismatch error on forged code#state")
	}
	if _, _, err := ParseManualCode("https://console.anthropic.com/oauth/code/callback?error=access_denied&state=forged", "state_ok"); err == nil || strings.Contains(err.Error(), "access_denied") {
		t.Fatalf("expected state mismatch before error=, got %v", err)
	}
}

func TestRefreshTokenDistinguishesTransient429FromRevoked(t *testing.T) {
	status := http.StatusTooManyRequests
	body := `{"error":"rate_limited"}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	_, err := RefreshToken(context.Background(), srv.Client(), srv.URL, "cid", "rt")
	var perm *PermanentAuthError
	if err == nil || errors.As(err, &perm) {
		t.Fatalf("429 should be transient error, got %v", err)
	}

	status = http.StatusBadRequest
	body = `{"error":"invalid_grant"}`
	_, err = RefreshToken(context.Background(), srv.Client(), srv.URL, "cid", "rt")
	if !errors.As(err, &perm) {
		t.Fatalf("400 invalid_grant should be PermanentAuthError, got %v", err)
	}
}

func TestFetchQuotaAndCloakSignature(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"five_hour": map[string]any{"utilization": 41.6, "resets_at": "2026-12-26T15:00:00Z"},
			"seven_day": map[string]any{"utilization": 18.2, "resets_at": "2026-12-30T00:00:00Z"},
		})
	}))
	defer srv.Close()

	q, err := FetchQuota(context.Background(), srv.Client(), srv.URL, "tok")
	if err != nil || q.FiveHour == nil || q.FiveHour.Utilization != 42 || q.SevenDay == nil || q.SevenDay.Utilization != 18 {
		t.Fatalf("FetchQuota = %+v, err=%v", q, err)
	}

	raw := []byte(`{"model":"claude-opus-5-6","messages":[{"role":"user","content":"hello world"}]}`)
	signed, hdrs, err := DefaultCloak.CloakRequest(raw, "claude-opus-5-6", "s1", "u1", t.TempDir(), true)
	if err != nil {
		t.Fatalf("CloakRequest: %v", err)
	}
	if strings.Contains(string(signed), "cch=00000;") || !strings.Contains(string(signed), "x-anthropic-billing-header:") {
		t.Fatalf("unexpected signed body: %s", signed)
	}
	if hdrs["X-App"] != "cli" {
		t.Fatalf("missing cloak headers: %+v", hdrs)
	}
}

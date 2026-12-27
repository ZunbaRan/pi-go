package ai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func authFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "auth.json")
	if content != "" {
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return path
}

func openAuth(t *testing.T, path string) *AuthStorage {
	t.Helper()
	s, err := LoadAuthStorage(path)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func readRaw(t *testing.T, path string) map[string]json.RawMessage {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("auth.json is not valid JSON: %v\n%s", err, b)
	}
	return m
}

func TestAuthConcurrentWritersLoseNothing(t *testing.T) {
	path := authFile(t, "")
	base := openAuth(t, path)
	var wg sync.WaitGroup
	for i := range 24 {
		store := base.Clone()
		if i%3 == 0 {
			store = openAuth(t, path)
		}
		wg.Go(func() {
			if err := store.Set(fmt.Sprintf("p%d", i), Credential{Key: fmt.Sprintf("k%d", i)}); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if got := readRaw(t, path); len(got) != 24 {
		t.Fatalf("want 24 credentials on disk, got %d", len(got))
	}
	if runtime.GOOS != "windows" {
		info, _ := os.Stat(path)
		if info.Mode().Perm() != 0o600 {
			t.Errorf("auth.json mode = %v, want 0600", info.Mode().Perm())
		}
	}
	left, _ := filepath.Glob(filepath.Join(filepath.Dir(path), ".auth-*.tmp"))
	if len(left) != 0 {
		t.Errorf("temp files left behind: %v", left)
	}
}

func TestAuthQuarantinesMalformedEntries(t *testing.T) {
	path := authFile(t, `{"good":{"type":"api_key","key":"k"},"bad":{"type":"oauth","access":42},"worse":[1]}`)
	s := openAuth(t, path)
	if k, ok := s.ResolveKey("good", nil); !ok || k != "k" {
		t.Fatalf("good entry = %q, %v", k, ok)
	}
	q := s.Quarantined()
	if q["bad"] == "" || q["worse"] == "" || len(q) != 2 {
		t.Fatalf("quarantined = %v", q)
	}
	if err := s.Set("new", Credential{Key: "n"}); err != nil {
		t.Fatal(err)
	}
	raw := readRaw(t, path)
	var bad map[string]any
	if err := json.Unmarshal(raw["bad"], &bad); err != nil || bad["access"] != float64(42) {
		t.Errorf("a malformed entry was altered: %s", raw["bad"])
	}
}

func TestAuthNeverOverwritesUnreadableFile(t *testing.T) {
	path := authFile(t, `{"openai": {`)
	s := &AuthStorage{authPath: path, coord: coordinatorFor(path), data: map[string]authEntry{}}
	if err := s.Set("x", Credential{Key: "k"}); err == nil {
		t.Fatal("Set replaced a file it could not parse")
	}
	if b, _ := os.ReadFile(path); string(b) != `{"openai": {` {
		t.Fatalf("file changed to %q", b)
	}
}

func TestAuthKeepsOAuthAndAPIKeySideBySide(t *testing.T) {
	path := authFile(t, "")
	s := openAuth(t, path)
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(s.Set("openai", Credential{Type: CredentialAPIKey, Key: "sk-1"}))
	must(s.Set("openai", Credential{Type: CredentialOAuth, Access: "tok", Refresh: "r"}))

	s = openAuth(t, path)
	if k, _ := s.ResolveKey("openai", nil); k != "tok" {
		t.Fatalf("active key = %q, want the newest credential", k)
	}
	if c, ok := s.ReadType("openai", CredentialAPIKey); !ok || c.Key != "sk-1" {
		t.Fatalf("the API key was lost: %+v", c)
	}
	// Older readers look for a flat entry.
	var flat struct{ Type, Access string }
	must(json.Unmarshal(readRaw(t, path)["openai"], &flat))
	if flat.Type != "oauth" || flat.Access != "tok" {
		t.Errorf("on-disk entry is not backward compatible: %+v", flat)
	}
	must(s.RemoveOAuth("openai"))
	if k, _ := s.ResolveKey("openai", nil); k != "sk-1" {
		t.Errorf("after signing out key = %q, want sk-1", k)
	}
	must(s.RemoveAPIKey("openai"))
	if _, ok := openAuth(t, path).Read("openai", nil); ok {
		t.Error("credential survived removal of both slots")
	}
}

func TestAuthRefreshIsSharedAcrossClones(t *testing.T) {
	path := authFile(t, `{"p":{"type":"oauth","access":"old","refresh":"r1","expires":1}}`)
	s := openAuth(t, path)
	var calls atomic.Int32
	s.SetRefresher("p", func(_ context.Context, c Credential) (Credential, error) {
		calls.Add(1)
		c.Access, c.Refresh, c.Expires = "new", "r2", NowMillis()+3_600_000
		return c, nil
	})
	var wg sync.WaitGroup
	for range 10 {
		c := s.Clone()
		wg.Go(func() {
			if k, _, err := c.ResolveOrRefreshKey(context.Background(), "p", nil); err != nil || k != "new" {
				t.Errorf("key = %q, err = %v", k, err)
			}
		})
	}
	wg.Wait()
	if n := calls.Load(); n != 1 {
		t.Errorf("refreshed %d times, want 1", n)
	}
}

func TestAuthRefreshDoesNotReviveSignedOutCredential(t *testing.T) {
	path := authFile(t, `{"p":{"type":"oauth","access":"old","refresh":"r1","expires":1}}`)
	s := openAuth(t, path)
	other := s.Clone()
	s.SetRefresher("p", func(_ context.Context, c Credential) (Credential, error) {
		if err := other.Delete("p"); err != nil { // the user signs out mid-refresh
			t.Error(err)
		}
		c.Access, c.Expires = "new", NowMillis()+3_600_000
		return c, nil
	})
	if _, _, err := s.ResolveOrRefreshKey(context.Background(), "p", nil); !errors.Is(err, ErrCredentialRemoved) {
		t.Fatalf("err = %v, want ErrCredentialRemoved", err)
	}
	if _, ok := readRaw(t, path)["p"]; ok {
		t.Error("the signed-out credential came back on disk")
	}
	if _, ok := s.Read("p", nil); ok {
		t.Error("the signed-out credential came back in memory")
	}
}

func TestAuthFailedRefreshKeepsCredential(t *testing.T) {
	path := authFile(t, `{"p":{"type":"oauth","access":"old","refresh":"r1"}}`)
	s := openAuth(t, path)
	s.SetRefresher("p", func(context.Context, Credential) (Credential, error) {
		return Credential{}, errors.New("503")
	})
	if _, owned, err := s.ForceRefreshKey(context.Background(), "p", nil); err == nil || !owned {
		t.Fatalf("owned = %v, err = %v", owned, err)
	}
	if c, ok := openAuth(t, path).Read("p", nil); !ok || c.Refresh != "r1" {
		t.Errorf("credential after failed refresh = %+v, %v", c, ok)
	}
}

func TestResolveConfigValueCommand(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs sh")
	}
	count := filepath.Join(t.TempDir(), "count")
	cmd := "!echo x >> '" + count + "'; echo secret"
	for range 3 {
		if v := ResolveConfigValue(cmd, nil); v != "secret" {
			t.Fatalf("value = %q", v)
		}
	}
	if b, _ := os.ReadFile(count); strings.Count(string(b), "x") != 1 {
		t.Errorf("command ran %d times within the cache period, want 1", strings.Count(string(b), "x"))
	}
	if testing.Short() {
		return
	}
	start := NowMillis()
	if v := ResolveConfigValue("!sleep 30; echo late", nil); v != "" {
		t.Errorf("value = %q, want none after a timeout", v)
	}
	if took := NowMillis() - start; took > 8000 {
		t.Errorf("command held the caller for %dms", took)
	}
}

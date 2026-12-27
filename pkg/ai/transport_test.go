package ai

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func post(url string) StreamRequest {
	return StreamRequest{Provider: "p", URL: url, Header: http.Header{}, Body: []byte(`{"model":"m"}`)}
}

func TestStreamRequestRetries(t *testing.T) {
	for _, c := range []struct {
		name    string
		status  int
		body    string
		retries int
		want    int32
	}{
		{"default", 503, "busy", 0, 3},
		{"disabled", 503, "busy", -1, 1},
		{"explicit", 503, "busy", 1, 2},
		{"client error", 400, "bad", 0, 1},
		{"terminal plan limit", 429, `{"error":{"type":"usage_limit_reached","message":"limit"}}`, 0, 1},
	} {
		t.Run(c.name, func(t *testing.T) {
			var n atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				n.Add(1)
				w.Header().Set("Retry-After-Ms", "1")
				w.WriteHeader(c.status)
				io.WriteString(w, c.body)
			}))
			defer srv.Close()
			sr := post(srv.URL)
			sr.MaxRetries = c.retries
			if _, err := sr.Do(context.Background()); err == nil {
				t.Fatal("want an error")
			}
			if n.Load() != c.want {
				t.Errorf("%d requests, want %d", n.Load(), c.want)
			}
		})
	}
}

func TestWatchdogRestartsForEachAttempt(t *testing.T) {
	var n atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(250 * time.Millisecond) // three attempts together outlast the idle timeout
		if n.Add(1) < 3 {
			w.Header().Set("Retry-After-Ms", "1")
			w.WriteHeader(503)
		}
	}))
	defer srv.Close()
	ctx, dog := NewIdleWatchdog(context.Background(), 600*time.Millisecond)
	defer dog.Stop()
	sr := post(srv.URL)
	sr.Watchdog = dog
	resp, err := sr.Do(ctx)
	if err != nil {
		t.Fatalf("%v (tripped: %v)", err, dog.Tripped())
	}
	resp.Body.Close()
}

func TestTurnIdleTimeoutAndPlainJSONError(t *testing.T) {
	stall := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer stall.Close()
	run := func(url string, opts StreamOptions) Message {
		turn := NewTurn(Model{Provider: "p"})
		return turn.Run(context.Background(), opts, func() (StreamRequest, error) { return post(url), nil },
			func(r io.Reader) error { return ReadSSE(r, func([]byte) error { return nil }) }).Result()
	}
	if res := run(stall.URL, StreamOptions{Timeout: 50 * time.Millisecond}); !strings.Contains(res.ErrorMessage, "idle timeout") {
		t.Errorf("error = %q", res.ErrorMessage)
	}
	plain := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"error":{"message":"no such model","code":1211}}`)
	}))
	defer plain.Close()
	if res := run(plain.URL, StreamOptions{}); res.StopReason != StopError || !strings.Contains(res.ErrorMessage, "[1211]: no such model") {
		t.Errorf("error = %q", res.ErrorMessage)
	}
}

func TestReadSSE(t *testing.T) {
	var got []string
	in := "event: a\r\ndata: one\r\n\r\n: ping\n\ndata: two\ndata:three\n\ndata: tail"
	err := ReadSSE(strings.NewReader(in), func(b []byte) error { got = append(got, string(b)); return nil })
	if err != nil || strings.Join(got, "|") != "one|two\nthree|tail" {
		t.Errorf("got %q, %v", got, err)
	}
}

func resetMultiKeys(t *testing.T) *time.Time {
	now := time.Now()
	old := multiKeys
	multiKeys = &multiKeyState{now: func() time.Time { return now }}
	t.Cleanup(func() { multiKeys = old })
	return &now
}

func TestMultiKeyFailover(t *testing.T) {
	now := resetMultiKeys(t)
	bad := map[string]int{"k1": 429}
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if string(body) != `{"model":"m"}` {
			t.Errorf("body = %q", body)
		}
		key := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		seen = append(seen, key)
		if s := bad[key]; s != 0 {
			w.Header().Set("Retry-After", "120")
			w.WriteHeader(s)
		}
	}))
	defer srv.Close()
	send := func() (int, string) {
		seen = nil
		req, _ := http.NewRequest("POST", srv.URL, strings.NewReader(`{"model":"m"}`))
		req.Header.Set("Authorization", "Bearer k1, k2\nk3")
		resp, err := DoWithKeys(srv.Client(), req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode, strings.Join(seen, " ")
	}
	if s, keys := send(); s != 200 || keys != "k1 k2" {
		t.Errorf("first: %d %q", s, keys)
	}
	if s, keys := send(); s != 200 || keys != "k2" {
		t.Errorf("should stick to the working key: %d %q", s, keys)
	}
	bad = map[string]int{"k2": 401}
	if _, keys := send(); keys != "k2 k3" {
		t.Errorf("k1 is still cooling down: %q", keys)
	}
	bad = map[string]int{"k3": 403}
	*now = now.Add(121 * time.Second)
	if _, keys := send(); keys != "k3 k1" {
		t.Errorf("k1's Retry-After has passed: %q", keys)
	}
	bad = map[string]int{"k1": 400}
	if s, keys := send(); s != 400 || keys != "k1" {
		t.Errorf("a bad request must not burn other keys: %d %q", s, keys)
	}
}

func TestSplitAPIKeys(t *testing.T) {
	if got := SplitAPIKeys(" a, b\n\nc\r\na,"); strings.Join(got, "|") != "a|b|c" {
		t.Errorf("got %q", got)
	}
}

func proxyFor(t *testing.T, c ProxyConfig, target string) string {
	t.Helper()
	s, err := c.compile()
	if err != nil {
		t.Fatal(err)
	}
	u, _ := url.Parse(target)
	p, err := s.proxyFor(u)
	if err != nil {
		t.Fatal(err)
	}
	if p == nil {
		return ""
	}
	return p.String()
}

func TestProxySelection(t *testing.T) {
	const px = "socks5://127.0.0.1:1080"
	c := ProxyConfig{URL: px, Bypass: []string{"corp.example", "203.0.113.0/24"}}
	for target, want := range map[string]string{
		"https://api.openai.com":   px,
		"http://localhost:11434":   "",
		"http://127.8.9.1":         "",
		"http://10.1.2.3":          "",
		"http://172.16.0.1":        "",
		"http://172.32.0.1":        px,
		"http://192.168.1.4:8000":  "",
		"http://nas.local":         "",
		"https://git.corp.example": "",
		"https://notcorp.example":  px,
		"http://203.0.113.9":       "",
		"http://[::1]:8080":        "",
	} {
		if got := proxyFor(t, c, target); got != want {
			t.Errorf("%s -> %q, want %q", target, got, want)
		}
	}
	if got := proxyFor(t, ProxyConfig{URL: px, ProxyLAN: true}, "http://192.168.1.4"); got != px {
		t.Errorf("ProxyLAN: %q", got)
	}
	t.Setenv("HTTPS_PROXY", "http://env.example:3128")
	t.Setenv("NO_PROXY", "skip.example")
	if got := proxyFor(t, ProxyConfig{}, "https://api.openai.com"); got != "http://env.example:3128" {
		t.Errorf("env proxy: %q", got)
	}
	if got := proxyFor(t, ProxyConfig{}, "https://skip.example"); got != "" {
		t.Errorf("NO_PROXY: %q", got)
	}
	if got := proxyFor(t, ProxyConfig{Direct: true}, "https://api.openai.com"); got != "" {
		t.Errorf("Direct: %q", got)
	}
	if err := (SetProxyConfig(ProxyConfig{URL: "ftp://user:hunter2@x"})); err == nil || strings.Contains(err.Error(), "hunter2") {
		t.Errorf("err = %v", err)
	}
}

func TestDroppedLANConnectionGoesDirect(t *testing.T) {
	var direct atomic.Int32
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		direct.Add(1)
		io.Copy(w, r.Body)
	}))
	defer target.Close()

	// A local proxy that takes the request and hangs up without a byte.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	var proxied atomic.Int32
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			proxied.Add(1)
			buf := make([]byte, 4096)
			c.Read(buf)
			c.Close()
		}
	}()

	tr := newProxyTransport()
	now := time.Now()
	tr.now = func() time.Time { return now }
	client := &http.Client{Transport: tr}
	defer tr.CloseIdleConnections()
	ctx, err := WithProxyConfig(context.Background(), ProxyConfig{URL: "http://" + ln.Addr().String(), ProxyLAN: true})
	if err != nil {
		t.Fatal(err)
	}
	send := func() {
		t.Helper()
		req, _ := http.NewRequestWithContext(ctx, "POST", target.URL, strings.NewReader("hello"))
		resp, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if b, _ := io.ReadAll(resp.Body); string(b) != "hello" {
			t.Errorf("body = %q", b)
		}
	}
	send()
	afterFirst := proxied.Load()
	if afterFirst == 0 || direct.Load() != 1 {
		t.Fatalf("proxied %d, direct %d", afterFirst, direct.Load())
	}
	now = now.Add(9 * time.Minute)
	send()
	if proxied.Load() != afterFirst {
		t.Error("the proxy was tried again within 10 minutes")
	}
	now = now.Add(2 * time.Minute)
	send()
	if proxied.Load() == afterFirst {
		t.Error("the direct route was remembered for more than 10 minutes")
	}
}

func TestRedirectDropsKeys(t *testing.T) {
	var leaked string
	other := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		leaked = r.Header.Get("X-Api-Key") + r.Header.Get("Authorization")
	}))
	defer other.Close()
	srv := httptest.NewServer(http.RedirectHandler(other.URL, http.StatusTemporaryRedirect))
	defer srv.Close()
	req, _ := http.NewRequest("GET", srv.URL, nil)
	req.Header.Set("X-Api-Key", "secret")
	req.Header.Set("Authorization", "Bearer secret")
	resp, err := NewHTTPClient().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if leaked != "" {
		t.Errorf("keys were forwarded to another origin: %q", leaked)
	}
}

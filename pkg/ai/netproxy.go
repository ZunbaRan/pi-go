package ai

// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// ProxyConfig selects how provider requests reach the network. The zero value follows
// HTTP_PROXY, HTTPS_PROXY, ALL_PROXY and NO_PROXY.
//
// Loopback, private-LAN, link-local, .local and .internal hosts always connect directly
// unless ProxyLAN is set.
type ProxyConfig struct {
	// URL is an explicit http://, https://, socks5:// or socks5h:// proxy, used instead of
	// the environment's. A bare host:port means http.
	URL string
	// Direct ignores every proxy.
	Direct bool
	// Bypass lists hosts to reach directly, in addition to NO_PROXY: "example.com" (and its
	// subdomains), "*.example.com", globs, IPs, CIDRs, "host:port", "https://host",
	// "<local>" for names without a dot, or "*".
	Bypass []string
	// ProxyLAN sends private-LAN hosts through the proxy too.
	ProxyLAN bool
}

type proxySettings struct {
	ProxyConfig
	explicit *url.URL
}

func (c ProxyConfig) compile() (*proxySettings, error) {
	s := &proxySettings{ProxyConfig: c}
	raw := strings.TrimSpace(c.URL)
	if raw == "" {
		return s, nil
	}
	u, err := parseProxyURL(raw)
	if err != nil {
		return nil, err
	}
	s.explicit = u
	return s, nil
}

func parseProxyURL(raw string) (*url.URL, error) {
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return nil, errors.New("invalid proxy URL") // the URL may hold a password
	}
	switch u.Scheme = strings.ToLower(u.Scheme); u.Scheme {
	case "http", "https", "socks5", "socks5h":
		return u, nil
	default:
		return nil, fmt.Errorf("unsupported proxy scheme %q (want http, https, socks5 or socks5h)", u.Scheme)
	}
}

var globalProxy atomic.Pointer[proxySettings]

// SetProxyConfig sets the process-wide proxy for every client from NewHTTPClient, including
// existing ones.
func SetProxyConfig(c ProxyConfig) error {
	s, err := c.compile()
	if err != nil {
		return err
	}
	globalProxy.Store(s)
	return nil
}

type proxyContextKey struct{}

// WithProxyConfig returns a context whose requests use c instead of the process-wide proxy.
func WithProxyConfig(ctx context.Context, c ProxyConfig) (context.Context, error) {
	s, err := c.compile()
	if err != nil {
		return ctx, err
	}
	return context.WithValue(ctx, proxyContextKey{}, s), nil
}

func proxySettingsFor(ctx context.Context) *proxySettings {
	if s, ok := ctx.Value(proxyContextKey{}).(*proxySettings); ok {
		return s
	}
	if s := globalProxy.Load(); s != nil {
		return s
	}
	return &proxySettings{}
}

func firstEnv(names ...string) string {
	for _, n := range names {
		if v := strings.TrimSpace(os.Getenv(n)); v != "" {
			return v
		}
	}
	return ""
}

// proxyFor returns the proxy for u, or nil to connect directly.
func (s *proxySettings) proxyFor(u *url.URL) (*url.URL, error) {
	if s.Direct {
		return nil, nil
	}
	proxy := s.explicit
	if proxy == nil {
		var raw string
		if u.Scheme == "https" {
			raw = firstEnv("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
		} else {
			raw = firstEnv("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
		}
		if raw == "" {
			return nil, nil
		}
		var err error
		if proxy, err = parseProxyURL(raw); err != nil {
			return nil, fmt.Errorf("proxy environment variable: %w", err)
		}
	}
	if !s.ProxyLAN && IsPrivateOrLocalHost(u.Hostname()) {
		return nil, nil
	}
	if matchesBypassList(u, splitBypassEntries(firstEnv("NO_PROXY", "no_proxy"))) || matchesBypassList(u, s.Bypass) {
		return nil, nil
	}
	return proxy, nil
}

func normalizeHost(host string) string {
	h := strings.ToLower(strings.TrimSpace(host))
	h = strings.TrimSuffix(strings.TrimPrefix(h, "["), "]")
	h, _, _ = strings.Cut(h, "%") // IPv6 zone
	return strings.TrimSuffix(h, ".")
}

// IsPrivateOrLocalHost reports whether host is loopback, private-LAN, link-local or
// unique-local, or a .localhost, .local or .internal name.
func IsPrivateOrLocalHost(host string) bool {
	h := normalizeHost(host)
	if h == "localhost" {
		return true
	}
	for _, suffix := range []string{".localhost", ".local", ".internal"} {
		if strings.HasSuffix(h, suffix) {
			return true
		}
	}
	return isPrivateIP(net.ParseIP(h))
}

func isPrivateIP(ip net.IP) bool {
	if ip == nil {
		return false
	}
	if ip4 := ip.To4(); ip4 != nil && ip4[0] == 0 {
		return true
	}
	return ip.IsLoopback() || ip.IsUnspecified() || ip.IsLinkLocalUnicast() || ip.IsPrivate()
}

func splitBypassEntries(raw string) []string {
	return strings.FieldsFunc(raw, func(r rune) bool { return strings.ContainsRune(",; \t\r\n", r) })
}

func matchesBypassList(u *url.URL, rules []string) bool {
	host := normalizeHost(u.Hostname())
	if host == "" {
		return false
	}
	port := portOf(u)
	ip := net.ParseIP(host)
	for _, group := range rules {
		for _, rule := range splitBypassEntries(group) {
			if matchesBypassRule(rule, u.Scheme, host, port, ip) {
				return true
			}
		}
	}
	return false
}

func portOf(u *url.URL) string {
	if p := u.Port(); p != "" {
		return p
	}
	if u.Scheme == "https" {
		return "443"
	}
	return "80"
}

func matchesBypassRule(rule, scheme, host, port string, ip net.IP) bool {
	entry := strings.ToLower(rule)
	switch entry {
	case "*":
		return true
	case "<local>":
		return ip == nil && !strings.Contains(host, ".")
	}
	if s, rest, ok := strings.Cut(entry, "://"); ok {
		if s != scheme {
			return false
		}
		entry = rest
	}
	if addr, bits, ok := strings.Cut(entry, "/"); ok {
		if !strings.Contains(addr, ":") {
			for strings.Count(addr, ".") < 3 { // "10/8" and "192.168/16"
				addr += ".0"
			}
		}
		if _, network, err := net.ParseCIDR(addr + "/" + bits); err == nil {
			return ip != nil && network.Contains(ip)
		}
		entry, _, _ = strings.Cut(entry, "/") // a URL path
	}
	if h, p, err := net.SplitHostPort(entry); err == nil {
		if p != port {
			return false
		}
		entry = h
	}
	entry = normalizeHost(entry)
	if entryIP := net.ParseIP(entry); entryIP != nil {
		return ip != nil && ip.Equal(entryIP)
	}
	base := strings.TrimPrefix(strings.TrimPrefix(entry, "*"), ".")
	if base == "" {
		return false
	}
	if strings.ContainsAny(base, "*?") {
		ok, err := path.Match(entry, host)
		return err == nil && ok
	}
	return host == base || strings.HasSuffix(host, "."+base)
}

// lanDirectTTL is how long a LAN address skips a local proxy that dropped its connection.
const lanDirectTTL = 10 * time.Minute

// proxyTransport routes requests by ProxyConfig. Local proxies such as Clash and Surge accept
// a CONNECT before dialing, so a LAN server they cannot reach looks connected and then closes
// without a byte; such a request is sent once more directly, and the address stays direct for
// lanDirectTTL.
type proxyTransport struct {
	base   *http.Transport
	now    func() time.Time
	lookup func(ctx context.Context, host string) ([]net.IPAddr, error)

	mu     sync.Mutex
	direct map[string]time.Time // "proxy address" -> direct until
}

type directContextKey struct{}

func newProxyTransport() *proxyTransport {
	t := &proxyTransport{
		now:    time.Now,
		lookup: net.DefaultResolver.LookupIPAddr,
		direct: make(map[string]time.Time),
	}
	t.base = &http.Transport{
		Proxy: func(req *http.Request) (*url.URL, error) {
			if req.Context().Value(directContextKey{}) != nil {
				return nil, nil
			}
			return proxySettingsFor(req.Context()).proxyFor(req.URL)
		},
		DialContext: (&net.Dialer{
			Timeout:   15 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          100,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   15 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ResponseHeaderTimeout: 90 * time.Second,
	}
	return t
}

func (t *proxyTransport) CloseIdleConnections() { t.base.CloseIdleConnections() }

func (t *proxyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	proxy, err := proxySettingsFor(req.Context()).proxyFor(req.URL)
	if err != nil || proxy == nil || !IsPrivateOrLocalHost(proxy.Hostname()) {
		return t.base.RoundTrip(req) // reports err itself
	}
	addr := net.JoinHostPort(normalizeHost(req.URL.Hostname()), portOf(req.URL))
	memory := proxy.Host + " " + addr
	if t.isDirect(memory) {
		return t.base.RoundTrip(directRequest(req, req.Body))
	}

	hasBody := req.Body != nil && req.Body != http.NoBody
	if hasBody && req.GetBody == nil {
		b, err := io.ReadAll(req.Body)
		req.Body.Close()
		if err != nil {
			return nil, err
		}
		req = req.Clone(req.Context())
		req.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(b)), nil }
		req.Body, _ = req.GetBody()
	}
	res, err := t.base.RoundTrip(req)
	if err == nil || !closedUnanswered(err) || req.Context().Err() != nil || !t.onLAN(req.Context(), req.URL.Hostname()) {
		return res, err
	}
	body := req.Body
	if hasBody {
		var berr error
		if body, berr = req.GetBody(); berr != nil {
			return nil, err
		}
	}
	res, derr := t.base.RoundTrip(directRequest(req, body))
	if derr != nil {
		return nil, err // the direct route is no better; report the original failure
	}
	t.mu.Lock()
	t.direct[memory] = t.now().Add(lanDirectTTL)
	t.mu.Unlock()
	return res, nil
}

func directRequest(req *http.Request, body io.ReadCloser) *http.Request {
	out := req.Clone(context.WithValue(req.Context(), directContextKey{}, true))
	out.Body = body
	return out
}

func (t *proxyTransport) isDirect(memory string) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	until, ok := t.direct[memory]
	if ok && !t.now().Before(until) {
		delete(t.direct, memory)
		return false
	}
	return ok
}

// onLAN reports whether host is on the local network, resolving names such as "nas" or
// "gateway.lan" that do not say so themselves.
func (t *proxyTransport) onLAN(ctx context.Context, host string) bool {
	if IsPrivateOrLocalHost(host) {
		return true
	}
	if net.ParseIP(normalizeHost(host)) != nil {
		return false
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	ips, err := t.lookup(ctx, host)
	if err != nil || len(ips) == 0 {
		return false
	}
	for _, ip := range ips {
		// 198.18.0.0/15 "fake IPs" handed out by local proxies are not private, so they
		// never qualify.
		if !isPrivateIP(ip.IP) {
			return false
		}
	}
	return true
}

// closedUnanswered reports whether err is the connection closing before any response.
func closedUnanswered(err error) bool {
	var errno syscall.Errno
	if errors.As(err, &errno) {
		return errno == syscall.ECONNRESET || errno == syscall.EPIPE ||
			errno == 10053 || errno == 10054 // WSAECONNABORTED, WSAECONNRESET
	}
	return errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) ||
		strings.Contains(err.Error(), "server closed idle connection")
}

var sharedTransport = sync.OnceValue(newProxyTransport)

// NewHTTPClient returns the client provider drivers use by default. Clients share one
// connection pool, honour ProxyConfig, and never forward API keys to another host on redirect.
func NewHTTPClient() *http.Client {
	return &http.Client{Transport: sharedTransport(), CheckRedirect: checkRedirect}
}

func checkRedirect(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return errors.New("stopped after 10 redirects")
	}
	if first := via[0].URL; first.Host != req.URL.Host || first.Scheme != req.URL.Scheme {
		// net/http strips Authorization itself, but only when the domain changes.
		for _, name := range multiKeyHeaders {
			req.Header.Del(name)
		}
	}
	return nil
}

// parseRetryAfterHeaders reads retry-after-ms or Retry-After, returning 0 when absent.
func parseRetryAfterHeaders(h http.Header) time.Duration {
	if ms, err := strconv.ParseFloat(strings.TrimSpace(h.Get("Retry-After-Ms")), 64); err == nil && ms > 0 {
		return time.Duration(ms * float64(time.Millisecond))
	}
	v := strings.TrimSpace(h.Get("Retry-After"))
	if secs, err := strconv.ParseFloat(v, 64); err == nil && secs > 0 {
		return time.Duration(secs * float64(time.Second))
	}
	if at, err := http.ParseTime(v); err == nil {
		return max(0, time.Until(at))
	}
	return 0
}

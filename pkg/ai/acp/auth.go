package acp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"
)

const (
	MaxLoginOutputBytes = 64 * 1024
	maxLoginURLBytes    = 4096
)

// Allowed official Google / Antigravity login domains (matching DS-Bot engines.js authHosts).
var allowedAntigravityAuthHosts = []string{
	"accounts.google.com",
	"antigravity.google",
}

// Query/fragment parameter keys that carry OAuth secrets or single-use authorization codes
// and must NEVER be echoed or surfaced in login challenge URLs.
var credentialParamNames = map[string]bool{
	"code":          true,
	"access_token":  true,
	"refresh_token": true,
	"id_token":      true,
	"token":         true,
	"api_key":       true,
	"apikey":        true,
	"client_secret": true,
}

var (
	ansiEscapeRe = regexp.MustCompile(`\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)`)
	urlFinderRe  = regexp.MustCompile(`https?://[^\s<>"'` + "`" + `\x00-\x1f]+`)
)

// StripANSI removes ANSI CSI and OSC escape sequences from terminal output.
func StripANSI(s string) string {
	return ansiEscapeRe.ReplaceAllString(s, "")
}

// DiscoverBinary locates the official Antigravity CLI (`agy`) binary.
// Order: explicitPath -> env["PI_AGY_BINARY"] / $PI_AGY_BINARY -> PATH ("agy") -> standard OS install locations.
func DiscoverBinary(explicitPath string, env map[string]string) (string, error) {
	candidates := make([]string, 0, 8)
	if s := strings.TrimSpace(explicitPath); s != "" {
		candidates = append(candidates, s)
	}
	if env != nil {
		if s := strings.TrimSpace(env["PI_AGY_BINARY"]); s != "" {
			candidates = append(candidates, s)
		}
	}
	if s := strings.TrimSpace(os.Getenv("PI_AGY_BINARY")); s != "" {
		candidates = append(candidates, s)
	}
	for _, cand := range candidates {
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			return cand, nil
		}
		if lp, err := exec.LookPath(cand); err == nil {
			return lp, nil
		}
	}
	if lp, err := exec.LookPath("agy"); err == nil {
		return lp, nil
	}

	home, _ := os.UserHomeDir()
	var fallbacks []string
	switch runtime.GOOS {
	case "darwin":
		fallbacks = []string{
			"/Applications/Antigravity.app/Contents/Resources/app/bin/agy",
			filepath.Join(home, "Applications/Antigravity.app/Contents/Resources/app/bin/agy"),
			filepath.Join(home, ".antigravity/antigravity/bin/agy"),
			"/opt/homebrew/bin/agy",
			"/usr/local/bin/agy",
		}
	case "windows":
		localApp := os.Getenv("LOCALAPPDATA")
		fallbacks = []string{
			filepath.Join(localApp, "Programs", "Antigravity", "bin", "agy.cmd"),
			filepath.Join(localApp, "Programs", "Antigravity", "bin", "agy.exe"),
		}
	default:
		fallbacks = []string{
			"/usr/local/bin/agy",
			"/usr/bin/agy",
			filepath.Join(home, ".local/bin/agy"),
		}
	}
	for _, p := range fallbacks {
		if p == "" {
			continue
		}
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			return p, nil
		}
	}
	return "", errors.New("Antigravity CLI (`agy`) not found on PATH; install Antigravity or set PI_AGY_BINARY")
}

var droppedExactEnvKeys = map[string]bool{
	"ACP_BACKEND":          true,
	"ELECTRON_RUN_AS_NODE": true,
	"OPENAI_API_KEY":       true,
	"ANTHROPIC_API_KEY":    true,
	"ANTHROPIC_AUTH_TOKEN": true,
	"GEMINI_API_KEY":       true,
	"GOOGLE_API_KEY":       true,
	"DEEPSEEK_API_KEY":     true,
}

var droppedEnvPrefixes = []string{
	"AGY_",
	"ANTIGRAVITY_",
	"OPENAI_",
	"ANTHROPIC_",
}

var loopbackNoProxyEntries = []string{
	"127.0.0.1",
	"localhost",
	"::1",
	"[::1]",
}

// CleanChildEnv builds a sanitized environment for the `agy` child process:
//   - Drops ambient third-party API keys and internal AGY_*/ANTIGRAVITY_* overrides
//     so `agy acp` uses exclusively its own official signed-in Google account.
//   - Appends loopback addresses (`127.0.0.1,localhost,::1,[::1]`) to NO_PROXY/no_proxy
//     so system HTTP proxies never intercept local loopback MCP requests.
//   - Sets AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 only when isolated file-backed profileDir is active.
func CleanChildEnv(baseEnv []string, isolatedProfile bool) []string {
	if baseEnv == nil {
		baseEnv = os.Environ()
	}
	out := make([]string, 0, len(baseEnv)+4)
	var upperNoProxy, lowerNoProxy string
	hasUpperNoProxy := false
	hasLowerNoProxy := false

	for _, kv := range baseEnv {
		eq := strings.IndexByte(kv, '=')
		if eq <= 0 {
			continue
		}
		key := kv[:eq]
		val := kv[eq+1:]
		upperKey := strings.ToUpper(key)

		if upperKey == "NO_PROXY" {
			if key == "NO_PROXY" {
				hasUpperNoProxy = true
				upperNoProxy = val
			} else {
				hasLowerNoProxy = true
				lowerNoProxy = val
			}
			continue
		}
		if droppedExactEnvKeys[upperKey] {
			continue
		}
		skip := false
		for _, pfx := range droppedEnvPrefixes {
			if strings.HasPrefix(upperKey, pfx) {
				skip = true
				break
			}
		}
		if skip {
			continue
		}
		out = append(out, kv)
	}

	mergedUpper := mergeNoProxyList(firstNonEmptyStr(upperNoProxy, lowerNoProxy))
	out = append(out, "NO_PROXY="+mergedUpper)
	if hasLowerNoProxy || !hasUpperNoProxy {
		out = append(out, "no_proxy="+mergeNoProxyList(firstNonEmptyStr(lowerNoProxy, upperNoProxy)))
	}
	if isolatedProfile {
		out = append(out, "AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1")
	}
	return out
}

func firstNonEmptyStr(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}

func mergeNoProxyList(existing string) string {
	var parts []string
	seen := make(map[string]bool)
	for _, item := range strings.Split(existing, ",") {
		t := strings.TrimSpace(item)
		if t == "" {
			continue
		}
		low := strings.ToLower(t)
		if !seen[low] {
			seen[low] = true
			parts = append(parts, t)
		}
	}
	if seen["*"] {
		return strings.Join(parts, ",")
	}
	for _, lb := range loopbackNoProxyEntries {
		low := strings.ToLower(lb)
		if !seen[low] {
			seen[low] = true
			parts = append(parts, lb)
		}
	}
	return strings.Join(parts, ",")
}

// BuildProfileArgs returns CLI flags isolating an Antigravity ACP profile inside profileDir
// when profileDir is non-empty (matching DS-Bot engines.js profileArgs).
func BuildProfileArgs(profileDir string) []string {
	dir := strings.TrimSpace(profileDir)
	if dir == "" {
		return nil
	}
	return []string{"--gemini-dir", dir, "--app-data-dir", "antigravity-acp"}
}

func isStrictLoopbackHost(hostname string) bool {
	h := strings.ToLower(strings.TrimSpace(hostname))
	h = strings.TrimPrefix(strings.TrimSuffix(h, "]"), "[")
	if h == "localhost" || h == "127.0.0.1" || h == "::1" {
		return true
	}
	ip := net.ParseIP(h)
	// Reject 0.0.0.0, 169.254.*, RFC1918 LAN IPs; allow strictly 127.0.0.0/8 or ::1 loopback.
	return ip != nil && ip.IsLoopback()
}

func matchesAllowedAuthHost(hostname string) bool {
	h := strings.ToLower(strings.TrimSuffix(strings.TrimSpace(hostname), "."))
	if h == "" {
		return false
	}
	for _, allowed := range allowedAntigravityAuthHosts {
		if h == allowed || strings.HasSuffix(h, "."+allowed) {
			return true
		}
	}
	return false
}

func hasCredentialParams(values url.Values) bool {
	for k := range values {
		if credentialParamNames[strings.ToLower(strings.TrimSpace(k))] {
			return true
		}
	}
	return false
}

// SanitizeLoginURL validates a URL printed by `agy acp --login`, enforcing:
//  1. Max length 4096 bytes, no embedded username/password
//  2. Only `https://` on `accounts.google.com` / `antigravity.google` (or `http://` strictly on loopback)
//  3. Zero leaked OAuth credentials/codes in query or fragment (`code`, `access_token`, `refresh_token`, `id_token`, `token`, etc.)
func SanitizeLoginURL(raw string) (string, bool) {
	cleaned := strings.TrimRight(strings.TrimSpace(raw), ".,;:!?)>]}'\"")
	if cleaned == "" || len(cleaned) > maxLoginURLBytes {
		return "", false
	}
	u, err := url.Parse(cleaned)
	if err != nil || u.Host == "" || u.User != nil {
		return "", false
	}
	scheme := strings.ToLower(u.Scheme)
	hostname := u.Hostname()

	switch scheme {
	case "https":
		if !matchesAllowedAuthHost(hostname) && !isStrictLoopbackHost(hostname) {
			return "", false
		}
	case "http":
		if !isStrictLoopbackHost(hostname) {
			return "", false
		}
	default:
		return "", false
	}

	if hasCredentialParams(u.Query()) {
		return "", false
	}
	if frag := strings.TrimPrefix(u.Fragment, "#"); frag != "" {
		if fq, err := url.ParseQuery(frag); err == nil && hasCredentialParams(fq) {
			return "", false
		}
		for param := range credentialParamNames {
			if strings.Contains(strings.ToLower(frag), param+"=") {
				return "", false
			}
		}
	}
	u.Fragment = ""
	return u.String(), true
}

// ExtractSanitizedLoginURLs extracts and deduplicates safe Google/Antigravity sign-in URLs from CLI output.
func ExtractSanitizedLoginURLs(output string) []string {
	plain := StripANSI(output)
	matches := urlFinderRe.FindAllString(plain, -1)
	var out []string
	for _, m := range matches {
		if safe, ok := SanitizeLoginURL(m); ok && !slices.Contains(out, safe) {
			out = append(out, safe)
		}
	}
	return out
}

// AuthOptions configures official `agy acp --login`, `agy logout`, and non-secret `ProbeSignIn` calls.
type AuthOptions struct {
	BinaryPath string
	ProfileDir string
	Env        map[string]string
	OnAuthURL  func(url string)
	OnOutput   func(line string)
}

// SignInStatus reports non-secret sign-in status for the official Antigravity CLI.
// Raw tokens are NEVER read into or exposed by SignInStatus.
type SignInStatus struct {
	BinaryFound bool   `json:"binaryFound"`
	BinaryPath  string `json:"binaryPath,omitempty"`
	SignedIn    bool   `json:"signedIn"`
	Source      string `json:"source,omitempty"` // "keychain", "file", "profile_file", or ""
	AccountHint string `json:"accountHint,omitempty"`
}

// ProbeSignIn checks whether the official Antigravity CLI is installed and has an active
// Google sign-in without ever reading, exporting, or transmitting OAuth tokens.
func ProbeSignIn(opts AuthOptions) SignInStatus {
	var status SignInStatus
	bin, err := DiscoverBinary(opts.BinaryPath, opts.Env)
	if err == nil {
		status.BinaryFound = true
		status.BinaryPath = bin
	}

	if profileDir := strings.TrimSpace(opts.ProfileDir); profileDir != "" {
		ok, hint := checkTokenFilesNonSecret([]string{
			filepath.Join(profileDir, "antigravity-acp", "antigravity-oauth-token"),
			filepath.Join(profileDir, "antigravity-acp", "acp_token.json"),
			filepath.Join(profileDir, "antigravity-acp", "oauth_creds.json"),
		})
		if ok {
			status.SignedIn = true
			status.Source = "profile_file"
			status.AccountHint = hint
		}
		return status
	}

	// 1. Check macOS Keychain metadata WITHOUT `-w` (never reads the secret payload).
	if runtime.GOOS == "darwin" {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		cmd := exec.CommandContext(ctx, "security", "find-generic-password", "-s", "gemini", "-a", "antigravity")
		err := cmd.Run()
		cancel()
		if err == nil {
			status.SignedIn = true
			status.Source = "keychain"
		}
	}

	// 2. Check standard Antigravity CLI token file presence (reading only non-secret email hint if JSON).
	home, _ := os.UserHomeDir()
	if home != "" {
		ok, hint := checkTokenFilesNonSecret([]string{
			filepath.Join(home, ".gemini", "antigravity-acp", "antigravity-oauth-token"),
			filepath.Join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token"),
			filepath.Join(home, ".gemini", "antigravity", "acp_token.json"),
			filepath.Join(home, ".gemini", "oauth_creds.json"),
		})
		if ok {
			status.SignedIn = true
			if status.Source == "" {
				status.Source = "file"
			}
			if hint != "" {
				status.AccountHint = hint
			}
		}
	}
	return status
}

func checkTokenFilesNonSecret(paths []string) (signedIn bool, emailHint string) {
	for _, p := range paths {
		info, err := os.Stat(p)
		if err != nil || info.IsDir() || info.Size() < 8 {
			continue
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("{}")) || bytes.Equal(trimmed, []byte("null")) {
			continue
		}
		if trimmed[0] == '{' {
			var meta struct {
				RefreshToken string `json:"refresh_token"`
				AccessToken  string `json:"access_token"`
				Email        string `json:"id_token_email"`
			}
			if json.Unmarshal(trimmed, &meta) == nil {
				if strings.TrimSpace(meta.RefreshToken) != "" || strings.TrimSpace(meta.AccessToken) != "" {
					return true, sanitizeEmailHint(meta.Email)
				}
			}
			continue
		}
		// Non-JSON opaque token blob stored by Antigravity CLI
		return true, ""
	}
	return false, ""
}

func sanitizeEmailHint(s string) string {
	t := strings.TrimSpace(s)
	if len(t) > 128 || !strings.Contains(t, "@") || strings.ContainsAny(t, " \t\r\n<>\"'") {
		return ""
	}
	return t
}

// Login delegates Google authentication strictly to the official `agy acp --login` command,
// streaming only sanitized allowlisted authorization URLs (`accounts.google.com`, `antigravity.google`)
// to opts.OnAuthURL with a 64KB output flood guard.
func Login(ctx context.Context, opts AuthOptions) error {
	bin, err := DiscoverBinary(opts.BinaryPath, opts.Env)
	if err != nil {
		return err
	}
	isolated := strings.TrimSpace(opts.ProfileDir) != ""
	if isolated {
		if err := os.MkdirAll(opts.ProfileDir, 0o700); err != nil {
			return fmt.Errorf("creating isolated Antigravity profile dir: %w", err)
		}
	}

	args := append([]string{"acp"}, BuildProfileArgs(opts.ProfileDir)...)
	args = append(args, "--login")

	outR, outW, err := os.Pipe()
	if err != nil {
		return err
	}
	cmd := exec.Command(bin, args...)
	cmd.Env = CleanChildEnv(os.Environ(), isolated)
	cmd.Stdout = outW
	cmd.Stderr = outW
	configureProcessGroup(cmd)

	if err := cmd.Start(); err != nil {
		_ = outR.Close()
		_ = outW.Close()
		return fmt.Errorf("starting `agy acp --login`: %w", err)
	}
	_ = outW.Close()

	exited := make(chan struct{})
	var waitErr error
	go func() {
		waitErr = cmd.Wait()
		close(exited)
		time.AfterFunc(200*time.Millisecond, func() { _ = outR.Close() })
	}()

	stopWatch := make(chan struct{})
	defer close(stopWatch)
	go func() {
		select {
		case <-ctx.Done():
			terminateProcessGroup(cmd, exited, 1500*time.Millisecond)
			_ = outR.Close()
		case <-stopWatch:
		}
	}()

	var mu sync.Mutex
	var captured bytes.Buffer
	seenURLs := make(map[string]bool)

	buf := make([]byte, 2048)
	for {
		n, rErr := outR.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			mu.Lock()
			rem := MaxLoginOutputBytes - captured.Len()
			if rem > 0 {
				if len(chunk) > rem {
					captured.Write(chunk[:rem])
				} else {
					captured.Write(chunk)
				}
			}
			snapshot := captured.String()
			mu.Unlock()

			for _, u := range ExtractSanitizedLoginURLs(snapshot) {
				if !seenURLs[u] {
					seenURLs[u] = true
					if opts.OnAuthURL != nil {
						opts.OnAuthURL(u)
					}
				}
			}
			if opts.OnOutput != nil {
				line := strings.TrimSpace(StripANSI(string(chunk)))
				if line != "" && len(ExtractSanitizedLoginURLs(line)) == 0 && !strings.Contains(line, "http://") && !strings.Contains(line, "https://") {
					opts.OnOutput(line)
				}
			}
		}
		if rErr != nil {
			break
		}
	}

	<-exited
	if ctx.Err() != nil {
		return errors.New("Antigravity login cancelled")
	}
	if waitErr != nil {
		return fmt.Errorf("`agy acp --login` failed: %w", waitErr)
	}
	return nil
}

// Logout signs out of the official Antigravity CLI via `agy logout` (or removes the isolated profile directory).
func Logout(ctx context.Context, opts AuthOptions) error {
	if profileDir := strings.TrimSpace(opts.ProfileDir); profileDir != "" {
		// Also try `agy logout` against the isolated profile first if `agy` is installed.
		if bin, err := DiscoverBinary(opts.BinaryPath, opts.Env); err == nil {
			args := append([]string{"logout"}, BuildProfileArgs(profileDir)...)
			cmd := exec.CommandContext(ctx, bin, args...)
			cmd.Env = CleanChildEnv(os.Environ(), true)
			_ = cmd.Run()
		}
		return os.RemoveAll(profileDir)
	}
	bin, err := DiscoverBinary(opts.BinaryPath, opts.Env)
	if err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, bin, "logout")
	cmd.Env = CleanChildEnv(os.Environ(), false)
	if out, err := cmd.CombinedOutput(); err != nil {
		msg := strings.TrimSpace(StripANSI(string(out)))
		if msg != "" {
			return fmt.Errorf("`agy logout` failed: %s", msg)
		}
		return fmt.Errorf("`agy logout` failed: %w", err)
	}
	return nil
}

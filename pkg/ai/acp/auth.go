package acp

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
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

// agyHost is what binary discovery reads from the machine (tests fake it).
//
// Binary discovery is adapted from Alma
// (server-go/internal/acpsession/launch.go: ResolveAgyCliPath,
// DefaultAgyBinaryPath, AgyWrapperTarget). Copyright (c) 2025-2026 yetone.
// Licensed under the MIT License.
type agyHost struct {
	goos   string
	home   string
	getenv func(string) string
	// fixedDirs are package-manager / app install dirs probed after the
	// official install and before PATH.
	fixedDirs []string
}

func defaultAgyHost(env map[string]string) agyHost {
	getenv := func(k string) string {
		if env != nil {
			if v, ok := env[k]; ok {
				return v
			}
		}
		return os.Getenv(k)
	}
	home := ""
	if env != nil {
		if runtime.GOOS == "windows" {
			home = strings.TrimSpace(env["USERPROFILE"])
		} else {
			home = strings.TrimSpace(env["HOME"])
		}
	}
	if home == "" {
		home, _ = os.UserHomeDir()
	}
	h := agyHost{goos: runtime.GOOS, home: home, getenv: getenv}
	switch runtime.GOOS {
	case "darwin":
		h.fixedDirs = []string{
			"/opt/homebrew/bin",
			"/usr/local/bin",
			"/Applications/Antigravity.app/Contents/Resources/app/bin",
		}
		if home != "" {
			h.fixedDirs = append(h.fixedDirs,
				filepath.Join(home, "Applications", "Antigravity.app", "Contents", "Resources", "app", "bin"),
				filepath.Join(home, ".antigravity", "antigravity", "bin"),
			)
		}
	case "windows":
	default:
		h.fixedDirs = []string{"/home/linuxbrew/.linuxbrew/bin", "/usr/local/bin", "/usr/bin"}
	}
	return h
}

func (h agyHost) win() bool { return h.goos == "windows" }

func (h agyHost) env(k string) string {
	if h.getenv == nil {
		return ""
	}
	return h.getenv(k)
}

// officialPath is where the Antigravity CLI installer puts agy.
func (h agyHost) officialPath() string {
	if h.win() {
		local := h.env("LOCALAPPDATA")
		if local == "" {
			if h.home == "" {
				return ""
			}
			local = filepath.Join(h.home, "AppData", "Local")
		}
		return filepath.Join(local, "agy", "bin", "agy.exe")
	}
	if h.home == "" {
		return ""
	}
	return filepath.Join(h.home, ".local", "bin", "agy")
}

func (h agyHost) binaryNames() []string {
	if h.win() {
		return []string{"agy.exe", "agy"}
	}
	return []string{"agy"}
}

func regularFileExists(p string) bool {
	if p == "" {
		return false
	}
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

func readFileHead(file string, size int) []byte {
	f, err := os.Open(file)
	if err != nil {
		return nil
	}
	defer f.Close()
	b := make([]byte, size)
	n, _ := io.ReadFull(f, b)
	return b[:n]
}

func isShebangScript(file string) bool {
	return bytes.HasPrefix(readFileHead(file, 2), []byte("#!"))
}

// isNativeExecutable: Mach-O (thin or fat), ELF or PE, which is what the agy CLI is.
func isNativeExecutable(file string) bool {
	b := readFileHead(file, 4)
	if len(b) >= 2 && b[0] == 'M' && b[1] == 'Z' {
		return true
	}
	if len(b) < 4 {
		return false
	}
	switch binary.BigEndian.Uint32(b) {
	case 0xcffaedfe, 0xcefaedfe, 0xfeedfacf, 0xfeedface, 0xcafebabe, 0x7f454c46:
		return true
	}
	return false
}

var (
	agyIDEMarkerRE = regexp.MustCompile(`ELECTRON_RUN_AS_NODE|\bcli\.js\b`)
	agyExecRE      = regexp.MustCompile(`(?m)^\s*exec\s+(?:"([^"]+)"|'([^']+)'|([^\s"';&|]+))`)
)

// agyWrapperTarget returns the native CLI a `#!` script named agy execs
// (Homebrew's antigravity-cli cask), or "": the Antigravity IDE's VS Code
// style launcher (ELECTRON_RUN_AS_NODE ... cli.js) never execs a native agy.
func agyWrapperTarget(file string) string {
	head := readFileHead(file, 64*1024)
	if !bytes.HasPrefix(head, []byte("#!")) || agyIDEMarkerRE.Match(head) {
		return ""
	}
	for _, m := range agyExecRE.FindAllSubmatch(head, -1) {
		t := string(m[1]) + string(m[2]) + string(m[3])
		if filepath.IsAbs(t) && isNativeExecutable(t) {
			return t
		}
	}
	return ""
}

// isUsableAgyCLI reports whether file is the Antigravity CLI rather than the
// Antigravity IDE / VS Code wrapper shim of the same name.
func isUsableAgyCLI(file string) bool {
	if !regularFileExists(file) {
		return false
	}
	return !isShebangScript(file) || agyWrapperTarget(file) != ""
}

func (h agyHost) pathDirs() []string {
	p := h.env("PATH")
	if p == "" && h.win() {
		p = h.env("Path")
	}
	sep := ":"
	if h.win() {
		sep = ";"
	}
	var out []string
	for _, d := range strings.Split(p, sep) {
		if d != "" {
			out = append(out, d)
		}
	}
	return out
}

// resolve finds the Antigravity CLI: an explicit path, PI_AGY_BINARY,
// AGY_BIN, the official install, package-manager / app dirs, then PATH.
// Everything but an explicitly named binary is checked against the IDE shim.
func (h agyHost) resolve(explicit string) (string, error) {
	var named []string
	if s := strings.TrimSpace(explicit); s != "" {
		named = append(named, s)
	}
	if s := strings.TrimSpace(h.env("PI_AGY_BINARY")); s != "" {
		named = append(named, s)
	}
	for _, cand := range named {
		if regularFileExists(cand) {
			return cand, nil
		}
		if !strings.ContainsAny(cand, `/\`) {
			if lp, err := exec.LookPath(cand); err == nil {
				return lp, nil
			}
		}
	}
	if b := strings.TrimSpace(h.env("AGY_BIN")); regularFileExists(b) {
		return b, nil
	}
	if official := h.officialPath(); regularFileExists(official) {
		return official, nil
	}
	dirs := append(append([]string(nil), h.fixedDirs...), h.pathDirs()...)
	for _, dir := range dirs {
		for _, name := range h.binaryNames() {
			if f := filepath.Join(dir, name); isUsableAgyCLI(f) {
				return f, nil
			}
		}
	}
	return "", errors.New("Antigravity CLI (`agy`) not found; install it (https://antigravity.google/cli) or set AGY_BIN / PI_AGY_BINARY")
}

// DiscoverBinary locates the official Antigravity CLI (`agy`) binary.
//
// Order: explicitPath -> PI_AGY_BINARY -> AGY_BIN -> the official install
// (~/.local/bin/agy on macOS/Linux, %LOCALAPPDATA%\agy\bin\agy.exe on
// Windows) -> Homebrew / app install dirs -> PATH. The Antigravity IDE and
// VS Code ship a launcher script that is also called `agy`; it is not the
// CLI and is skipped wherever it is found. env overrides the process
// environment key by key (a key present in env wins, even when empty).
func DiscoverBinary(explicitPath string, env map[string]string) (string, error) {
	return defaultAgyHost(env).resolve(explicitPath)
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

// agyNoUpdateEnv keeps a short-lived CLI helper (`agy usage`, `agy logout`,
// `agy acp --login`) from starting agy's background updater, which opens a
// console window of its own on Windows. Chat sessions (`agy acp`) still
// update. (From Alma's acproutes.go, MIT, Copyright (c) 2025-2026 yetone.)
const agyNoUpdateEnv = "AGY_CLI_DISABLE_AUTO_UPDATE"

func envKeyEqual(a, b string) bool {
	if runtime.GOOS == "windows" {
		return strings.EqualFold(a, b)
	}
	return a == b
}

func hasEnvKey(env []string, key string) bool {
	for _, kv := range env {
		if k, _, ok := strings.Cut(kv, "="); ok && envKeyEqual(k, key) {
			return true
		}
	}
	return false
}

// setEnvKV replaces key's entry in env (dropping duplicates) or appends it.
func setEnvKV(env []string, key, val string) []string {
	out := make([]string, 0, len(env)+1)
	placed := false
	for _, kv := range env {
		k, _, ok := strings.Cut(kv, "=")
		if ok && envKeyEqual(k, key) {
			if !placed {
				out = append(out, key+"="+val)
				placed = true
			}
			continue
		}
		out = append(out, kv)
	}
	if !placed {
		out = append(out, key+"="+val)
	}
	return out
}

// BuildChildEnv is the environment an `agy` process runs under: baseEnv
// cleaned by CleanChildEnv, then extraEnv applied on top. An AGY_* or
// ANTIGRAVITY_* entry the host passes explicitly in extraEnv is preserved
// (only the ambient ones are scrubbed); third-party API keys are dropped from
// both. cliHelper marks a short-lived CLI helper invocation, which runs with
// AGY_CLI_DISABLE_AUTO_UPDATE=true unless extraEnv sets it.
func BuildChildEnv(baseEnv, extraEnv []string, isolatedProfile, cliHelper bool) []string {
	out := CleanChildEnv(baseEnv, isolatedProfile)
	for _, kv := range extraEnv {
		key, val, ok := strings.Cut(kv, "=")
		if !ok || key == "" {
			continue
		}
		upper := strings.ToUpper(key)
		if droppedExactEnvKeys[upper] || strings.HasPrefix(upper, "OPENAI_") || strings.HasPrefix(upper, "ANTHROPIC_") {
			continue
		}
		if upper == "NO_PROXY" {
			val = mergeNoProxyList(val)
		}
		out = setEnvKV(out, key, val)
	}
	if cliHelper && !hasEnvKey(out, agyNoUpdateEnv) {
		out = append(out, agyNoUpdateEnv+"=true")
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

// AuthOptions configures official `agy acp --login`, `agy logout`, `agy usage`, and non-secret `ProbeSignIn` calls.
type AuthOptions struct {
	BinaryPath string
	ProfileDir string
	// Env overrides process environment lookups used for binary discovery
	// (PI_AGY_BINARY, AGY_BIN, PATH, HOME).
	Env map[string]string
	// ExtraEnv entries ("KEY=value") are passed to the CLI explicitly; AGY_*
	// entries given here are preserved.
	ExtraEnv []string
	// HomeDir overrides the home directory ProbeSignIn inspects. When set,
	// the OS keychain (which belongs to the real user) is not consulted.
	HomeDir   string
	OnAuthURL func(url string)
	OnOutput  func(line string)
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

// profileAuthSubdirs are the app-data dirs the Antigravity CLI keeps its own
// auth state in, relative to a gemini dir; profileAuthFiles are the token
// files inside them.
var (
	profileAuthSubdirs = []string{"antigravity-acp", "antigravity-cli", "antigravity"}
	profileAuthFiles   = []string{"antigravity-oauth-token", "acp_token.json", "oauth_creds.json"}
)

func antigravityTokenFiles(geminiDir string, subdirs []string) []string {
	var out []string
	for _, sub := range subdirs {
		for _, name := range profileAuthFiles {
			out = append(out, filepath.Join(geminiDir, sub, name))
		}
	}
	return out
}

// ProbeSignIn checks whether the official Antigravity CLI is installed and has an active
// Google sign-in without ever reading, exporting, or transmitting OAuth tokens.
//
// Only Antigravity's own auth state counts. ~/.gemini/oauth_creds.json
// belongs to the Gemini CLI: a machine signed in to Gemini CLI alone is not
// signed in to Antigravity, so that file is never taken as evidence.
func ProbeSignIn(opts AuthOptions) SignInStatus {
	var status SignInStatus
	bin, err := DiscoverBinary(opts.BinaryPath, opts.Env)
	if err == nil {
		status.BinaryFound = true
		status.BinaryPath = bin
	}

	if profileDir := strings.TrimSpace(opts.ProfileDir); profileDir != "" {
		ok, hint := checkTokenFilesNonSecret(antigravityTokenFiles(profileDir, []string{"antigravity-acp"}))
		if ok {
			status.SignedIn = true
			status.Source = "profile_file"
			status.AccountHint = hint
		}
		return status
	}

	homeOverride := strings.TrimSpace(opts.HomeDir)
	home := homeOverride
	if home == "" {
		home, _ = os.UserHomeDir()
	}

	// 1. Check macOS Keychain metadata WITHOUT `-w` (never reads the secret payload).
	// The entry (service "gemini", account "antigravity") is Antigravity's own.
	if runtime.GOOS == "darwin" && homeOverride == "" {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		cmd := exec.CommandContext(ctx, "security", "find-generic-password", "-s", "gemini", "-a", "antigravity")
		err := cmd.Run()
		cancel()
		if err == nil {
			status.SignedIn = true
			status.Source = "keychain"
		}
	}

	// 2. Check Antigravity's own token files (reading only a non-secret email hint if JSON).
	if home != "" {
		ok, hint := checkTokenFilesNonSecret(antigravityTokenFiles(filepath.Join(home, ".gemini"), profileAuthSubdirs))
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

const (
	// loginIdleFlush is how long login output may stay silent before a
	// trailing partial line is treated as complete (a prompt agy prints
	// without a newline while it waits for the browser).
	loginIdleFlush = 750 * time.Millisecond
	loginTailLines = 5
	loginTailBytes = 800
)

// loginOutputScanner assembles `agy acp --login` output before anything is
// extracted from it. URLs are only extracted from text that has been closed
// by a whitespace delimiter (or by end of output / an idle flush), so a URL
// that arrives split across two reads is never surfaced truncated.
type loginOutputScanner struct {
	urlPending  []byte // bytes since the last whitespace delimiter
	skipRun     bool   // discarding an over-long unbroken run
	linePending []byte // bytes since the last line break
	total       int
	seen        map[string]bool
	tail        []string
	onURL       func(string)
	onLine      func(string)
}

func newLoginOutputScanner(onURL, onLine func(string)) *loginOutputScanner {
	return &loginOutputScanner{seen: make(map[string]bool), onURL: onURL, onLine: onLine}
}

func (s *loginOutputScanner) emitURLs(text string) {
	for _, u := range ExtractSanitizedLoginURLs(text) {
		if !s.seen[u] {
			s.seen[u] = true
			if s.onURL != nil {
				s.onURL(u)
			}
		}
	}
}

// scrubLoginLine makes one output line safe to show: ANSI stripped, secrets
// redacted, and every URL either sanitized or removed.
func scrubLoginLine(line string) string {
	line = strings.TrimSpace(StripANSI(line))
	line = urlFinderRe.ReplaceAllStringFunc(line, func(u string) string {
		if safe, ok := SanitizeLoginURL(u); ok {
			return safe
		}
		return "[url redacted]"
	})
	return RedactSecrets(line)
}

func (s *loginOutputScanner) emitLine(raw []byte) {
	if len(raw) > maxLoginURLBytes {
		raw = raw[:maxLoginURLBytes]
	}
	plain := strings.TrimSpace(StripANSI(string(raw)))
	if plain == "" {
		return
	}
	s.tail = append(s.tail, scrubLoginLine(plain))
	if len(s.tail) > loginTailLines {
		s.tail = s.tail[len(s.tail)-loginTailLines:]
	}
	if s.onLine != nil && !strings.Contains(plain, "http://") && !strings.Contains(plain, "https://") {
		s.onLine(RedactSecrets(plain))
	}
}

// feed adds one read's worth of output.
func (s *loginOutputScanner) feed(chunk []byte) {
	if rem := MaxLoginOutputBytes - s.total; rem <= 0 {
		return // flood guard
	} else if len(chunk) > rem {
		chunk = chunk[:rem]
	}
	s.total += len(chunk)

	// Line stream (OnOutput, failure tail).
	s.linePending = append(s.linePending, chunk...)
	for {
		i := bytes.IndexAny(s.linePending, "\r\n")
		if i < 0 {
			break
		}
		s.emitLine(s.linePending[:i])
		s.linePending = s.linePending[i+1:]
	}
	if len(s.linePending) > 2*maxLoginURLBytes {
		s.emitLine(s.linePending)
		s.linePending = nil
	}

	// URL stream: only text closed by a whitespace delimiter is scanned.
	urlChunk := chunk
	if s.skipRun {
		j := bytes.IndexAny(urlChunk, " \t\r\n")
		if j < 0 {
			return
		}
		urlChunk = urlChunk[j:]
		s.skipRun = false
	}
	s.urlPending = append(s.urlPending, urlChunk...)
	if i := bytes.LastIndexAny(s.urlPending, " \t\r\n"); i >= 0 {
		s.emitURLs(string(s.urlPending[:i+1]))
		s.urlPending = append([]byte(nil), s.urlPending[i+1:]...)
	}
	if len(s.urlPending) > 2*maxLoginURLBytes {
		// Longer than any URL that would be accepted: drop the run.
		s.urlPending = nil
		s.skipRun = true
	}
}

// idleFlush treats the pending partial text as complete after a quiet spell.
// The text is kept: if it grows later, the longer URL is surfaced as well.
func (s *loginOutputScanner) idleFlush() {
	if len(s.urlPending) > 0 {
		s.emitURLs(string(s.urlPending))
	}
}

// flush is end of output.
func (s *loginOutputScanner) flush() {
	if len(s.urlPending) > 0 {
		s.emitURLs(string(s.urlPending))
		s.urlPending = nil
	}
	if len(s.linePending) > 0 {
		s.emitLine(s.linePending)
		s.linePending = nil
	}
}

// failureTail is the last few output lines, safe to put in an error.
func (s *loginOutputScanner) failureTail() string {
	return tailLines(strings.Join(s.tail, "\n"), loginTailLines, loginTailBytes)
}

// Login delegates Google authentication strictly to the official `agy acp --login` command,
// streaming only sanitized allowlisted authorization URLs (`accounts.google.com`, `antigravity.google`)
// to opts.OnAuthURL with a 64KB output flood guard. Output is buffered until a whitespace
// delimiter before URLs are extracted, and a failed login reports a trimmed, secret-redacted
// tail of what the CLI printed.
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
	cmd.Env = BuildChildEnv(os.Environ(), opts.ExtraEnv, isolated, true)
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

	chunks := make(chan []byte, 16)
	go func() {
		defer close(chunks)
		buf := make([]byte, 2048)
		for {
			n, rErr := outR.Read(buf)
			if n > 0 {
				c := make([]byte, n)
				copy(c, buf[:n])
				chunks <- c
			}
			if rErr != nil {
				return
			}
		}
	}()

	scanner := newLoginOutputScanner(opts.OnAuthURL, opts.OnOutput)
	idle := time.NewTimer(loginIdleFlush)
	defer idle.Stop()
readLoop:
	for {
		select {
		case c, ok := <-chunks:
			if !ok {
				break readLoop
			}
			scanner.feed(c)
			if !idle.Stop() {
				select {
				case <-idle.C:
				default:
				}
			}
			idle.Reset(loginIdleFlush)
		case <-idle.C:
			scanner.idleFlush()
		}
	}
	scanner.flush()

	<-exited
	if ctx.Err() != nil {
		return errors.New("Antigravity login cancelled")
	}
	if waitErr != nil {
		if tail := scanner.failureTail(); tail != "" {
			return fmt.Errorf("`agy acp --login` failed: %w: %s", waitErr, tail)
		}
		return fmt.Errorf("`agy acp --login` failed: %w", waitErr)
	}
	return nil
}

// ValidateProfileDir checks that dir is safe to treat as an isolated
// Antigravity profile directory and returns its cleaned absolute path. It
// rejects an empty or relative-to-nothing path, a filesystem or volume root,
// a top-level directory, the user's home directory or any ancestor of it,
// a symlink, and a path that exists but is not a directory.
func ValidateProfileDir(dir string) (string, error) {
	trimmed := strings.TrimSpace(dir)
	if trimmed == "" {
		return "", errors.New("Antigravity profile dir is empty")
	}
	abs, err := filepath.Abs(trimmed)
	if err != nil {
		return "", fmt.Errorf("resolving Antigravity profile dir: %w", err)
	}
	abs = filepath.Clean(abs)
	vol := filepath.VolumeName(abs)
	rest := strings.Trim(abs[len(vol):], `/\`)
	if rest == "" {
		return "", fmt.Errorf("refusing to use filesystem root %q as an Antigravity profile dir", abs)
	}
	if !strings.ContainsAny(rest, `/\`) {
		return "", fmt.Errorf("refusing to use top-level directory %q as an Antigravity profile dir", abs)
	}
	if home, hErr := os.UserHomeDir(); hErr == nil && home != "" {
		if homeAbs, aErr := filepath.Abs(home); aErr == nil {
			homeAbs = filepath.Clean(homeAbs)
			if pathEqual(abs, homeAbs) || pathHasPrefix(homeAbs, abs) {
				return "", fmt.Errorf("refusing to use %q (the home directory or one of its parents) as an Antigravity profile dir", abs)
			}
		}
	}
	st, err := os.Lstat(abs)
	if err != nil {
		if os.IsNotExist(err) {
			return abs, nil
		}
		return "", fmt.Errorf("inspecting Antigravity profile dir: %w", err)
	}
	if st.Mode()&os.ModeSymlink != 0 {
		return "", fmt.Errorf("refusing to use symlink %q as an Antigravity profile dir", abs)
	}
	if !st.IsDir() {
		return "", fmt.Errorf("Antigravity profile dir %q is not a directory", abs)
	}
	return abs, nil
}

func pathEqual(a, b string) bool {
	if runtime.GOOS == "windows" || runtime.GOOS == "darwin" {
		return strings.EqualFold(a, b)
	}
	return a == b
}

// pathHasPrefix reports whether p lies strictly inside dir.
func pathHasPrefix(p, dir string) bool {
	sep := string(filepath.Separator)
	if !strings.HasSuffix(dir, sep) {
		dir += sep
	}
	if len(p) <= len(dir) {
		return false
	}
	return pathEqual(p[:len(dir)], dir)
}

// removeProfileAuthFiles deletes only the known Antigravity auth/token files
// inside an isolated profile dir. It never removes a directory, never
// follows a symlinked app-data dir out of the profile, and leaves every
// other file (settings, history, anything the user put there) in place.
func removeProfileAuthFiles(profileDir string) ([]string, error) {
	var removed []string
	var firstErr error
	for _, sub := range profileAuthSubdirs {
		subDir := filepath.Join(profileDir, sub)
		st, err := os.Lstat(subDir)
		if err != nil || !st.IsDir() {
			continue // missing, or a symlink / file: not ours to walk
		}
		for _, name := range profileAuthFiles {
			file := filepath.Join(subDir, name)
			fst, err := os.Lstat(file)
			if err != nil || fst.IsDir() {
				continue
			}
			if err := os.Remove(file); err != nil {
				if !os.IsNotExist(err) && firstErr == nil {
					firstErr = fmt.Errorf("removing Antigravity auth file %q: %w", file, err)
				}
				continue
			}
			removed = append(removed, file)
		}
	}
	return removed, firstErr
}

// Logout signs out of the official Antigravity CLI via `agy logout`.
//
// With an isolated ProfileDir the directory itself is NEVER removed: it is
// validated first, `agy logout` is asked to sign out of it, and then only the
// known Antigravity auth/token files inside it are deleted.
func Logout(ctx context.Context, opts AuthOptions) error {
	if profileDir := strings.TrimSpace(opts.ProfileDir); profileDir != "" {
		dir, err := ValidateProfileDir(profileDir)
		if err != nil {
			return err
		}
		// Ask `agy logout` to sign out of the isolated profile first if `agy` is installed.
		if bin, bErr := DiscoverBinary(opts.BinaryPath, opts.Env); bErr == nil {
			args := append([]string{"logout"}, BuildProfileArgs(dir)...)
			cmd := exec.CommandContext(ctx, bin, args...)
			cmd.Env = BuildChildEnv(os.Environ(), opts.ExtraEnv, true, true)
			hideChildWindow(cmd)
			_ = cmd.Run()
		}
		_, err = removeProfileAuthFiles(dir)
		return err
	}
	bin, err := DiscoverBinary(opts.BinaryPath, opts.Env)
	if err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, bin, "logout")
	cmd.Env = BuildChildEnv(os.Environ(), opts.ExtraEnv, false, true)
	hideChildWindow(cmd)
	if out, err := cmd.CombinedOutput(); err != nil {
		if msg := redactedTail(string(out), loginTailLines, loginTailBytes); msg != "" {
			return fmt.Errorf("`agy logout` failed: %s", msg)
		}
		return fmt.Errorf("`agy logout` failed: %w", err)
	}
	return nil
}

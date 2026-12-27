package acp

import (
	"regexp"
	"strings"
)

type secretPattern struct {
	re   *regexp.Regexp
	repl string
}

// secretPatterns match credential material that must never be surfaced in an
// error message, a log line or a login transcript.
var secretPatterns = []secretPattern{
	{regexp.MustCompile(`(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}`), "$1 [REDACTED]"},
	{regexp.MustCompile(`ya29\.[A-Za-z0-9._-]+`), "[REDACTED]"},
	{regexp.MustCompile(`1//[A-Za-z0-9_-]{16,}`), "[REDACTED]"},
	{regexp.MustCompile(`AIza[A-Za-z0-9_-]{20,}`), "[REDACTED]"},
	{regexp.MustCompile(`\bsk-[A-Za-z0-9_-]{12,}`), "[REDACTED]"},
	{regexp.MustCompile(`\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}`), "[REDACTED]"},
	{regexp.MustCompile(`(?i)\b((?:access|refresh|id)_?token|client_secret|api_?key|authorization|password|passwd|secret)("?\s*[:=]\s*"?)[^\s"'&,;}]+`), "$1$2[REDACTED]"},
	{regexp.MustCompile(`(?i)([?&#](?:code|token)=)[^&\s"'#]+`), "$1[REDACTED]"},
}

// RedactSecrets replaces OAuth tokens, API keys, bearer credentials and
// single-use authorization codes in s with "[REDACTED]".
func RedactSecrets(s string) string {
	if s == "" {
		return s
	}
	for _, p := range secretPatterns {
		s = p.re.ReplaceAllString(s, p.repl)
	}
	return s
}

// tailLines returns the last maxLines non-empty lines of s, joined by
// newlines and limited to its final maxBytes bytes (cut at a line or rune
// boundary).
func tailLines(s string, maxLines, maxBytes int) string {
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	var kept []string
	for _, line := range strings.Split(s, "\n") {
		if t := strings.TrimSpace(line); t != "" {
			kept = append(kept, t)
		}
	}
	if maxLines > 0 && len(kept) > maxLines {
		kept = kept[len(kept)-maxLines:]
	}
	out := strings.Join(kept, "\n")
	if maxBytes > 0 && len(out) > maxBytes {
		out = out[len(out)-maxBytes:]
		// Never start in the middle of a UTF-8 sequence.
		for len(out) > 0 && out[0]&0xC0 == 0x80 {
			out = out[1:]
		}
		out = "…" + out
	}
	return out
}

// redactedTail is tailLines over ANSI-stripped, secret-redacted text.
func redactedTail(raw string, maxLines, maxBytes int) string {
	return tailLines(RedactSecrets(StripANSI(raw)), maxLines, maxBytes)
}

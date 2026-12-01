package ai

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"
)

func isHex4(s string) bool {
	if len(s) != 4 {
		return false
	}
	for i := 0; i < 4; i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func isValidEscape(b byte) bool {
	switch b {
	case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
		return true
	default:
		return false
	}
}

func escapeControl(r rune) string {
	switch r {
	case '\b':
		return `\b`
	case '\f':
		return `\f`
	case '\n':
		return `\n`
	case '\r':
		return `\r`
	case '\t':
		return `\t`
	default:
		return fmt.Sprintf(`\u%04x`, r)
	}
}

// RepairJSON escapes raw control characters inside JSON string literals and
// doubles backslashes before invalid escape sequences (matching pi-ai repairJson).
func RepairJSON(input string) string {
	var sb strings.Builder
	sb.Grow(len(input))
	inString := false
	for i := 0; i < len(input); {
		r, width := utf8.DecodeRuneInString(input[i:])
		if !inString {
			sb.WriteRune(r)
			if r == '"' {
				inString = true
			}
			i += width
			continue
		}
		if r == '"' {
			sb.WriteByte('"')
			inString = false
			i += width
			continue
		}
		if r == '\\' {
			if i+1 >= len(input) {
				sb.WriteString(`\\`)
				i += width
				continue
			}
			next := input[i+1]
			if next == 'u' && i+6 <= len(input) && isHex4(input[i+2:i+6]) {
				sb.WriteString(input[i : i+6])
				i += 6
				continue
			}
			if isValidEscape(next) {
				sb.WriteByte('\\')
				sb.WriteByte(next)
				i += 2
				continue
			}
			sb.WriteString(`\\`)
			i += width
			continue
		}
		if r >= 0 && r <= 0x1f {
			sb.WriteString(escapeControl(r))
		} else {
			sb.WriteRune(r)
		}
		i += width
	}
	return sb.String()
}

// ParseJSONWithRepair unmarshals JSON, retrying once with RepairJSON on syntax errors.
func ParseJSONWithRepair(raw string) (any, error) {
	var v any
	err := json.Unmarshal([]byte(raw), &v)
	if err == nil {
		return v, nil
	}
	repaired := RepairJSON(raw)
	if repaired != raw {
		if err2 := json.Unmarshal([]byte(repaired), &v); err2 == nil {
			return v, nil
		}
	}
	return nil, err
}

// ParseToolCallArguments parses the complete arguments JSON of a finished tool call.
// If malformed or non-object, returns an empty map and a descriptive argumentsError.
func ParseToolCallArguments(raw string) (map[string]any, string) {
	if strings.TrimSpace(raw) == "" {
		return map[string]any{}, ""
	}
	parsed, err := ParseJSONWithRepair(raw)
	if err != nil {
		return map[string]any{}, fmt.Sprintf("%s\n\nReceived arguments:\n%s", err.Error(), raw)
	}
	obj, ok := parsed.(map[string]any)
	if !ok || obj == nil {
		err = errors.New("Tool arguments must be a JSON object")
		return map[string]any{}, fmt.Sprintf("%s\n\nReceived arguments:\n%s", err.Error(), raw)
	}
	return obj, ""
}

// ParseStreamingJSON performs best-effort parsing of an incomplete JSON object
// during streaming deltas, closing unclosed strings, arrays, and objects.
func ParseStreamingJSON(partial string) map[string]any {
	s := strings.TrimSpace(partial)
	if s == "" {
		return map[string]any{}
	}
	if v, err := ParseJSONWithRepair(s); err == nil {
		if m, ok := v.(map[string]any); ok && m != nil {
			return m
		}
		return map[string]any{}
	}
	completed := completePartialJSON(RepairJSON(s))
	var m map[string]any
	if err := json.Unmarshal([]byte(completed), &m); err == nil && m != nil {
		return m
	}
	return map[string]any{}
}

// completePartialJSON closes truncated JSON prefixes so streaming UIs can inspect partial args.
func completePartialJSON(s string) string {
	var stack []byte
	inString := false
	escaped := false
	lastSignificant := byte(0)

	for i := 0; i < len(s); i++ {
		c := s[i]
		if inString {
			if escaped {
				escaped = false
				continue
			}
			if c == '\\' {
				escaped = true
				continue
			}
			if c == '"' {
				inString = false
				lastSignificant = '"'
			}
			continue
		}
		switch c {
		case ' ', '\t', '\n', '\r':
			continue
		case '"':
			inString = true
		case '{':
			stack = append(stack, '}')
			lastSignificant = c
		case '[':
			stack = append(stack, ']')
			lastSignificant = c
		case '}', ']':
			if len(stack) > 0 && stack[len(stack)-1] == c {
				stack = stack[:len(stack)-1]
			}
			lastSignificant = c
		default:
			lastSignificant = c
		}
	}

	out := s
	if inString {
		if escaped && strings.HasSuffix(out, `\`) {
			out = out[:len(out)-1]
		}
		out += `"`
		lastSignificant = '"'
	}

	// Trim trailing comma or incomplete key/colon/literal at end of object/array.
	out = strings.TrimRight(out, " \t\n\r")
	if strings.HasSuffix(out, ",") {
		out = strings.TrimRight(out[:len(out)-1], " \t\n\r")
	} else if strings.HasSuffix(out, ":") {
		out += "null"
	} else if len(stack) > 0 && stack[len(stack)-1] == '}' && lastSignificant == '"' {
		// Check if the trailing string is an unvalued object key (preceded by '{' or ',').
		if isDanglingObjectKey(out) {
			out += ":null"
		}
	} else {
		// Handle half-typed keywords like "tru", "fals", "nul", "-"
		out = patchTrailingLiteral(out)
	}

	var closers strings.Builder
	for i := len(stack) - 1; i >= 0; i-- {
		closers.WriteByte(stack[i])
	}
	return out + closers.String()
}

func isDanglingObjectKey(s string) bool {
	// Walk backwards before the closing quote of the last string literal.
	if !strings.HasSuffix(s, `"`) {
		return false
	}
	i := len(s) - 2
	for i >= 0 {
		if s[i] == '"' {
			bs := 0
			for j := i - 1; j >= 0 && s[j] == '\\'; j-- {
				bs++
			}
			if bs%2 == 0 {
				break
			}
		}
		i--
	}
	if i < 0 {
		return false
	}
	for k := i - 1; k >= 0; k-- {
		switch s[k] {
		case ' ', '\t', '\n', '\r':
			continue
		case '{', ',':
			return true
		default:
			return false
		}
	}
	return false
}

func patchTrailingLiteral(s string) string {
	idx := len(s)
	for idx > 0 {
		c := s[idx-1]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' {
			idx--
		} else {
			break
		}
	}
	if idx == len(s) {
		return s
	}
	tok := s[idx:]
	prefix := s[:idx]
	switch {
	case strings.HasPrefix("true", tok):
		return prefix + "true"
	case strings.HasPrefix("false", tok):
		return prefix + "false"
	case strings.HasPrefix("null", tok):
		return prefix + "null"
	case tok == "-" || strings.HasSuffix(tok, ".") || strings.HasSuffix(tok, "e") || strings.HasSuffix(tok, "E") || strings.HasSuffix(tok, "+"):
		return prefix + "0"
	default:
		return s
	}
}

// Package codemode implements Pi's QuickJS-WASI JavaScript tool-orchestration
// sandbox in pure Go (CGO_ENABLED=0) via wazero + embedded quickjs.wasm
// (matching @earendil-works/pi-codemode and extensions/codemode v1.9.0).
package codemode

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

//go:embed prelude.js
var preludeSource string

//go:embed quickjs.wasm
var quickjsWasmBytes []byte

const (
	OptionsPrefix           = "// @options:"
	MaxTimeoutMs            = 2_147_483_647
	// DefaultTimeoutMs is the safety wall-clock limit of a script that sets no `timeout_ms` option,
	// so a script stuck on a promise that never settles cannot hold the turn open forever.
	DefaultTimeoutMs        = 120_000
	DefaultMemoryLimitBytes = 256 * 1024 * 1024 // 256 MiB
	MaxQuickJSStackSize     = 512 * 1024        // 512 KiB
	DefaultMaxOutputTokens  = 10_000
	DefaultInlineBudget     = 0
	ToolName                = "codemode"
	StoreEntryType          = "codemode-store"
)

// SourceOptions holds parsed directives from an optional leading // @options: {...} line.
type SourceOptions struct {
	MaxOutputTokens *int
	TimeoutMs       *int64
}

// ParsedSource contains the stripped JS code and parsed SourceOptions.
type ParsedSource struct {
	Code    string
	Options SourceOptions
}

// SourceError indicates an invalid @options directive or empty source.
type SourceError struct {
	Msg string
}

func (e *SourceError) Error() string { return e.Msg }

// ParseSource parses an optional first-line `// @options: {...}` directive from raw JS code.
func ParseSource(input string) (ParsedSource, error) {
	if strings.TrimSpace(input) == "" {
		return ParsedSource{}, &SourceError{
			Msg: `Expected JavaScript source text (non-empty). Provide JS only, optionally with a first line ` + "`" + `// @options: {"max_output_tokens": 1000}` + "`" + `.`,
		}
	}
	lines := strings.Split(input, "\n")
	for i := 1; i < len(lines); i++ {
		if strings.HasPrefix(strings.TrimLeft(lines[i], " \t"), OptionsPrefix) {
			return ParsedSource{}, &SourceError{
				Msg: fmt.Sprintf("The %s line must be the first line of the input; found one on line %d", OptionsPrefix, i+1),
			}
		}
	}
	firstLine := strings.TrimSuffix(lines[0], "\r")
	trimmed := strings.TrimLeft(firstLine, " \t")
	if !strings.HasPrefix(trimmed, OptionsPrefix) {
		return ParsedSource{Code: input}, nil
	}
	nlIdx := strings.IndexByte(input, '\n')
	code := ""
	if nlIdx >= 0 {
		code = input[nlIdx:]
	}
	if strings.TrimSpace(code) == "" {
		return ParsedSource{}, &SourceError{
			Msg: "The @options line must be followed by JavaScript source on subsequent lines",
		}
	}
	directive := strings.TrimSpace(strings.TrimPrefix(trimmed, OptionsPrefix))
	opts, err := parseOptionsJSON(directive)
	if err != nil {
		return ParsedSource{}, err
	}
	return ParsedSource{Code: code, Options: opts}, nil
}

func parseOptionsJSON(directive string) (SourceOptions, error) {
	const supportedText = "`max_output_tokens` and `timeout_ms`"
	if directive == "" {
		return SourceOptions{}, &SourceError{
			Msg: "@options must be a JSON object with supported fields " + supportedText,
		}
	}
	var raw any
	if err := json.Unmarshal([]byte(directive), &raw); err != nil {
		return SourceOptions{}, &SourceError{
			Msg: fmt.Sprintf("@options must be valid JSON with supported fields %s: %v", supportedText, err),
		}
	}
	fields, ok := raw.(map[string]any)
	if !ok || fields == nil {
		return SourceOptions{}, &SourceError{
			Msg: "@options must be a JSON object with supported fields " + supportedText,
		}
	}
	for k := range fields {
		if k != "max_output_tokens" && k != "timeout_ms" {
			return SourceOptions{}, &SourceError{
				Msg: fmt.Sprintf("@options only supports %s; got `%s`", supportedText, k),
			}
		}
	}
	var out SourceOptions
	if v, exists := fields["max_output_tokens"]; exists {
		f, ok := v.(float64)
		if !ok || f < 0 || f != math.Trunc(f) || f > 1e9 {
			return SourceOptions{}, &SourceError{
				Msg: "@options field `max_output_tokens` must be a non-negative safe integer",
			}
		}
		iv := int(f)
		out.MaxOutputTokens = &iv
	}
	if v, exists := fields["timeout_ms"]; exists {
		f, ok := v.(float64)
		if !ok || f <= 0 || f != math.Trunc(f) || f > MaxTimeoutMs {
			return SourceOptions{}, &SourceError{
				Msg: fmt.Sprintf("@options field `timeout_ms` must be a positive integer up to %d", MaxTimeoutMs),
			}
		}
		iv := int64(f)
		out.TimeoutMs = &iv
	}
	return out, nil
}

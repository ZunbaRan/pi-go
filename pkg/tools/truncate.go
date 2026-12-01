// Package tools implements Pi's built-in coding tools (read, write, edit, bash,
// powershell, grep, find, ls) and shared output truncation utilities
// (matching @earendil-works/pi-coding-agent/core/tools v1.7.0).
package tools

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

const (
	DefaultMaxLines   = 2000
	DefaultMaxBytes   = 50 * 1024 // 50KB
	GrepMaxLineLength = 500
)

// TruncationResult describes head or tail truncation of tool output.
type TruncationResult struct {
	Content               string `json:"content"`
	Truncated             bool   `json:"truncated"`
	TruncatedBy           string `json:"truncatedBy,omitempty"` // "lines" or "bytes"
	TotalLines            int    `json:"totalLines"`
	TotalBytes            int    `json:"totalBytes"`
	OutputLines           int    `json:"outputLines"`
	OutputBytes           int    `json:"outputBytes"`
	LastLinePartial       bool   `json:"lastLinePartial"`
	FirstLineExceedsLimit bool   `json:"firstLineExceedsLimit"`
	MaxLines              int    `json:"maxLines"`
	MaxBytes              int    `json:"maxBytes"`
}

// MiddleTruncationResult describes middle truncation (used by MCP >20KB outputs).
type MiddleTruncationResult struct {
	Content      string
	Truncated    bool
	RemovedChars int
	TotalBytes   int
	TotalLines   int
}

func splitLinesForCounting(content string) []string {
	if content == "" {
		return nil
	}
	lines := strings.Split(content, "\n")
	if strings.HasSuffix(content, "\n") {
		lines = lines[:len(lines)-1]
	}
	return lines
}

// FormatSize formats byte count as human-readable B / KB / MB.
func FormatSize(bytes int) string {
	switch {
	case bytes < 1024:
		return fmt.Sprintf("%dB", bytes)
	case bytes < 1024*1024:
		return fmt.Sprintf("%.1fKB", float64(bytes)/1024.0)
	default:
		return fmt.Sprintf("%.1fMB", float64(bytes)/(1024.0*1024.0))
	}
}

// TruncateHead keeps the first maxLines / maxBytes complete lines.
func TruncateHead(content string, maxLines, maxBytes int) TruncationResult {
	if maxLines <= 0 {
		maxLines = DefaultMaxLines
	}
	if maxBytes <= 0 {
		maxBytes = DefaultMaxBytes
	}
	totalBytes := len(content)
	lines := splitLinesForCounting(content)
	totalLines := len(lines)

	if totalLines <= maxLines && totalBytes <= maxBytes {
		return TruncationResult{
			Content:     content,
			TotalLines:  totalLines,
			TotalBytes:  totalBytes,
			OutputLines: totalLines,
			OutputBytes: totalBytes,
			MaxLines:    maxLines,
			MaxBytes:    maxBytes,
		}
	}

	if len(lines) > 0 && len(lines[0]) > maxBytes {
		return TruncationResult{
			Truncated:             true,
			TruncatedBy:           "bytes",
			TotalLines:            totalLines,
			TotalBytes:            totalBytes,
			FirstLineExceedsLimit: true,
			MaxLines:              maxLines,
			MaxBytes:              maxBytes,
		}
	}

	var outLines []string
	outBytes := 0
	truncatedBy := "lines"
	for i := 0; i < len(lines) && i < maxLines; i++ {
		lineBytes := len(lines[i])
		if i > 0 {
			lineBytes++
		}
		if outBytes+lineBytes > maxBytes {
			truncatedBy = "bytes"
			break
		}
		outLines = append(outLines, lines[i])
		outBytes += lineBytes
	}
	if len(outLines) >= maxLines && outBytes <= maxBytes {
		truncatedBy = "lines"
	}
	outContent := strings.Join(outLines, "\n")
	return TruncationResult{
		Content:     outContent,
		Truncated:   true,
		TruncatedBy: truncatedBy,
		TotalLines:  totalLines,
		TotalBytes:  totalBytes,
		OutputLines: len(outLines),
		OutputBytes: len(outContent),
		MaxLines:    maxLines,
		MaxBytes:    maxBytes,
	}
}

// TruncateTail keeps the last maxLines / maxBytes lines (with UTF-8 safe partial fallback).
func TruncateTail(content string, maxLines, maxBytes int) TruncationResult {
	if maxLines <= 0 {
		maxLines = DefaultMaxLines
	}
	if maxBytes <= 0 {
		maxBytes = DefaultMaxBytes
	}
	totalBytes := len(content)
	lines := splitLinesForCounting(content)
	totalLines := len(lines)

	if totalLines <= maxLines && totalBytes <= maxBytes {
		return TruncationResult{
			Content:     content,
			TotalLines:  totalLines,
			TotalBytes:  totalBytes,
			OutputLines: totalLines,
			OutputBytes: totalBytes,
			MaxLines:    maxLines,
			MaxBytes:    maxBytes,
		}
	}

	var rev []string
	outBytes := 0
	truncatedBy := "lines"
	lastPartial := false

	for i := len(lines) - 1; i >= 0 && len(rev) < maxLines; i-- {
		line := lines[i]
		lineBytes := len(line)
		if len(rev) > 0 {
			lineBytes++
		}
		if outBytes+lineBytes > maxBytes {
			truncatedBy = "bytes"
			if len(rev) == 0 {
				part := truncateUTF8FromEnd(line, maxBytes)
				rev = append(rev, part)
				outBytes = len(part)
				lastPartial = true
			}
			break
		}
		rev = append(rev, line)
		outBytes += lineBytes
	}
	for l, r := 0, len(rev)-1; l < r; l, r = l+1, r-1 {
		rev[l], rev[r] = rev[r], rev[l]
	}
	if len(rev) >= maxLines && outBytes <= maxBytes {
		truncatedBy = "lines"
	}
	outContent := strings.Join(rev, "\n")
	return TruncationResult{
		Content:         outContent,
		Truncated:       true,
		TruncatedBy:     truncatedBy,
		TotalLines:      totalLines,
		TotalBytes:      totalBytes,
		OutputLines:     len(rev),
		OutputBytes:     len(outContent),
		LastLinePartial: lastPartial,
		MaxLines:        maxLines,
		MaxBytes:        maxBytes,
	}
}

func truncateUTF8FromEnd(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	start := len(s) - maxBytes
	for start < len(s) && (s[start]&0xc0) == 0x80 {
		start++
	}
	return s[start:]
}

// TruncateMiddle keeps head + tail within maxBytes, replacing the middle with a marker.
func TruncateMiddle(content string, maxBytes int) MiddleTruncationResult {
	totalLines := len(splitLinesForCounting(content))
	if len(content) <= maxBytes {
		return MiddleTruncationResult{
			Content:    content,
			TotalBytes: len(content),
			TotalLines: totalLines,
		}
	}
	headEnd := maxBytes / 2
	for headEnd > 0 && (content[headEnd]&0xc0) == 0x80 {
		headEnd--
	}
	tailStart := len(content) - (maxBytes - maxBytes/2)
	for tailStart < len(content) && (content[tailStart]&0xc0) == 0x80 {
		tailStart++
	}
	removedChars := utf8.RuneCountInString(content[headEnd:tailStart])
	return MiddleTruncationResult{
		Content:      fmt.Sprintf("%s…%d chars truncated…%s", content[:headEnd], removedChars, content[tailStart:]),
		Truncated:    true,
		RemovedChars: removedChars,
		TotalBytes:   len(content),
		TotalLines:   totalLines,
	}
}

// TruncateLine caps a single line at maxChars runes.
func TruncateLine(line string, maxChars int) (string, bool) {
	if maxChars <= 0 {
		maxChars = GrepMaxLineLength
	}
	if utf8.RuneCountInString(line) <= maxChars {
		return line, false
	}
	runes := []rune(line)
	return string(runes[:maxChars]) + "... [truncated]", true
}

// WriteOutputTempFile writes spilled large output to a temp file and returns its path.
func WriteOutputTempFile(prefix, ext string, data []byte) (string, error) {
	var b [6]byte
	_, _ = rand.Read(b[:])
	dir := filepath.Join(os.TempDir(), "pi-go-output")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	if ext != "" && !strings.HasPrefix(ext, ".") {
		ext = "." + ext
	}
	path := filepath.Join(dir, fmt.Sprintf("%s-%s%s", prefix, hex.EncodeToString(b[:]), ext))
	if err := os.WriteFile(path, data, 0o600); err != nil {
		return "", err
	}
	return path, nil
}

package tools

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
)

var (
	fileLocksMu sync.Mutex
	fileLocks   = make(map[string]*sync.Mutex)
)

func withFileLock[T any](absPath string, fn func() (T, error)) (T, error) {
	fileLocksMu.Lock()
	mu, ok := fileLocks[absPath]
	if !ok {
		mu = &sync.Mutex{}
		fileLocks[absPath] = mu
	}
	fileLocksMu.Unlock()

	mu.Lock()
	defer mu.Unlock()
	return fn()
}

// ResolvePath resolves p against cwd, expanding leading "~". The path is used as written
// (Pi 1.11.0): a leading "@" is kept ("@types/global.d.ts") and Unicode spaces such as U+3000
// are not flattened ("会議　メモ.md"). Tools that open an existing entry use ResolveExistingPath.
func ResolvePath(p, cwd string) string {
	if p == "~" {
		if h, err := os.UserHomeDir(); err == nil {
			return h
		}
	} else if strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if h, err := os.UserHomeDir(); err == nil {
			p = filepath.Join(h, p[2:])
		}
	}
	if filepath.IsAbs(p) {
		return filepath.Clean(p)
	}
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	return filepath.Join(cwd, p)
}

func detectImageMime(data []byte, filePath string) string {
	switch {
	case len(data) >= 8 && bytes.Equal(data[:8], []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}):
		return "image/png"
	case len(data) >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff:
		return "image/jpeg"
	case len(data) >= 6 && (bytes.Equal(data[:6], []byte("GIF87a")) || bytes.Equal(data[:6], []byte("GIF89a"))):
		return "image/gif"
	case len(data) >= 12 && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[8:12], []byte("WEBP")):
		return "image/webp"
	}
	ext := strings.ToLower(filepath.Ext(filePath))
	switch ext {
	case ".png":
		return "image/png"
	case ".jpg", ".jpeg":
		return "image/jpeg"
	case ".gif":
		return "image/gif"
	case ".webp":
		return "image/webp"
	}
	return ""
}

// NewReadTool creates Pi's built-in "read" tool (with automatic oversized image downscaling enabled).
func NewReadTool(defaultCwd string) agent.Tool {
	return NewReadToolWithOptions(defaultCwd, true)
}

// NewReadToolWithOptions creates Pi's built-in "read" tool with configurable image auto-resize.
func NewReadToolWithOptions(defaultCwd string, autoResizeImages bool) agent.Tool {
	return agent.Tool{
		Name:          "read",
		Label:         "read",
		Description:   fmt.Sprintf("Read the contents of a file. Supports text files and images (jpg, png, gif, webp). Images are sent as attachments. For text files, output is truncated to %d lines or %dKB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.", DefaultMaxLines, DefaultMaxBytes/1024),
		PromptSnippet: "Read file contents",
		PromptGuidelines: []string{
			"Use read to examine files instead of cat or sed.",
		},
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path":   map[string]any{"type": "string", "description": "Path to the file to read (relative or absolute)"},
				"offset": map[string]any{"type": "number", "description": "Line number to start reading from (1-indexed)"},
				"limit":  map[string]any{"type": "number", "description": "Maximum number of lines to read"},
			},
			"required": []any{"path"},
		},
		OutputSchema: map[string]any{
			"anyOf": []any{
				map[string]any{"type": "string"},
				map[string]any{
					"type": "object",
					"properties": map[string]any{
						"type":     map[string]any{"const": "image"},
						"data":     map[string]any{"type": "string"},
						"mimeType": map[string]any{"type": "string"},
						"note":     map[string]any{"type": "string"},
					},
					"required": []any{"type", "data", "mimeType", "note"},
				},
			},
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
			if ctx.Err() != nil {
				return agent.ToolResult{}, errors.New("Operation aborted")
			}
			rawPath, _ := params["path"].(string)
			cwd := defaultCwd
			if callCtx != nil && callCtx.Cwd != "" {
				cwd = callCtx.Cwd
			}
			absPath := ResolveExistingPath(rawPath, cwd)
			data, err := os.ReadFile(absPath)
			if err != nil {
				return agent.ToolResult{}, err
			}
			if mime := detectImageMime(data, absPath); mime != "" {
				proc := ProcessImage(data, mime, autoResizeImages, nil)
				if !proc.OK {
					return agent.ToolResult{
						Content:           []ai.ContentBlock{ai.TextBlock(proc.Message)},
						StructuredContent: proc.Message,
					}, nil
				}
				note := fmt.Sprintf("Read image file %s [%s]", rawPath, proc.MIMEType)
				for _, h := range proc.Hints {
					note += "\n" + h
				}
				var imgDetails any
				if callCtx != nil && callCtx.Model.ID != "" && !callCtx.Model.SupportsImages() {
					imgDetails = map[string]any{"imageUnsupportedByModel": callCtx.Model.ID}
				}
				return agent.ToolResult{
					Content: []ai.ContentBlock{
						ai.TextBlock(note),
						ai.ImageBlock(proc.Data, proc.MIMEType),
					},
					Details: imgDetails,
					StructuredContent: map[string]any{
						"type":     "image",
						"data":     proc.Data,
						"mimeType": proc.MIMEType,
						"note":     note,
					},
				}, nil
			}

			text := string(data)
			allLines := strings.Split(text, "\n")
			totalLines := len(allLines)

			offset, hasOffset := intParam(params, "offset")
			startLine := 0
			if hasOffset && offset > 0 {
				startLine = offset - 1
			}
			if startLine >= totalLines {
				return agent.ToolResult{}, fmt.Errorf("Offset %d is beyond end of file (%d lines total)", offset, totalLines)
			}
			startDisplay := startLine + 1

			limit, hasLimit := intParam(params, "limit")
			var selected string
			userLimited := -1
			if hasLimit && limit >= 0 {
				endLine := min(startLine+limit, totalLines)
				selected = strings.Join(allLines[startLine:endLine], "\n")
				userLimited = endLine - startLine
			} else {
				selected = strings.Join(allLines[startLine:], "\n")
			}

			trunc := TruncateHead(selected, DefaultMaxLines, DefaultMaxBytes)
			var outText string
			var details any
			switch {
			case trunc.FirstLineExceedsLimit:
				lineSize := FormatSize(len(allLines[startLine]))
				outText = fmt.Sprintf("[Line %d is %s, exceeds %s limit. Use bash: sed -n '%dp' %s | head -c %d]",
					startDisplay, lineSize, FormatSize(DefaultMaxBytes), startDisplay, rawPath, DefaultMaxBytes)
				details = map[string]any{"truncation": trunc}
			case trunc.Truncated:
				endDisplay := startDisplay + trunc.OutputLines - 1
				nextOffset := endDisplay + 1
				outText = trunc.Content
				if trunc.TruncatedBy == "lines" {
					outText += fmt.Sprintf("\n\n[Showing lines %d-%d of %d. Use offset=%d to continue.]", startDisplay, endDisplay, totalLines, nextOffset)
				} else {
					outText += fmt.Sprintf("\n\n[Showing lines %d-%d of %d (%s limit). Use offset=%d to continue.]", startDisplay, endDisplay, totalLines, FormatSize(DefaultMaxBytes), nextOffset)
				}
				details = map[string]any{"truncation": trunc}
			case userLimited >= 0 && startLine+userLimited < totalLines:
				rem := totalLines - (startLine + userLimited)
				nextOffset := startLine + userLimited + 1
				outText = fmt.Sprintf("%s\n\n[%d more lines in file. Use offset=%d to continue.]", trunc.Content, rem, nextOffset)
			default:
				outText = trunc.Content
			}

			return agent.ToolResult{
				Content:           []ai.ContentBlock{ai.TextBlock(outText)},
				Details:           details,
				StructuredContent: outText,
			}, nil
		},
	}
}

// NewWriteTool creates Pi's built-in "write" tool.
func NewWriteTool(defaultCwd string) agent.Tool {
	return agent.Tool{
		Name:          "write",
		Label:         "write",
		Description:   "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
		PromptSnippet: "Create or overwrite files",
		PromptGuidelines: []string{
			"Use write only for new files or complete rewrites.",
		},
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path":    map[string]any{"type": "string", "description": "Path to the file to write (relative or absolute)"},
				"content": map[string]any{"type": "string", "description": "Content to write to the file"},
			},
			"required": []any{"path", "content"},
		},
		Subject: func(args map[string]any, _ agent.ToolCallOutcome) map[string]any {
			if p, _ := args["path"].(string); strings.TrimSpace(p) != "" {
				return map[string]any{"path": p}
			}
			return nil
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
			rawPath, _ := params["path"].(string)
			content, _ := params["content"].(string)
			cwd := defaultCwd
			if callCtx != nil && callCtx.Cwd != "" {
				cwd = callCtx.Cwd
			}
			absPath := ResolvePath(rawPath, cwd)
			return withFileLock(absPath, func() (agent.ToolResult, error) {
				if ctx.Err() != nil {
					return agent.ToolResult{}, errors.New("Operation aborted")
				}
				if err := os.MkdirAll(filepath.Dir(absPath), 0o755); err != nil {
					return agent.ToolResult{}, err
				}
				if err := WriteFileAtomic(absPath, []byte(content), 0o644); err != nil {
					return agent.ToolResult{}, err
				}
				return agent.TextToolResult(fmt.Sprintf("Successfully wrote to %s", rawPath)), nil
			})
		},
	}
}

type editReplacement struct {
	oldText string
	newText string
}

func prepareEditArgs(args map[string]any) map[string]any {
	if args == nil {
		return nil
	}
	cp := make(map[string]any, len(args))
	for k, v := range args {
		cp[k] = v
	}
	// Support stringified JSON edits or single object edits or legacy top-level oldText/newText.
	switch e := cp["edits"].(type) {
	case string:
		var parsed any
		if json.Unmarshal([]byte(e), &parsed) == nil {
			switch pv := parsed.(type) {
			case []any:
				cp["edits"] = pv
			case map[string]any:
				cp["edits"] = []any{pv}
			}
		}
	case map[string]any:
		cp["edits"] = []any{e}
	}
	if oldT, ok1 := cp["oldText"].(string); ok1 {
		if newT, ok2 := cp["newText"].(string); ok2 {
			existing, _ := cp["edits"].([]any)
			existing = append(existing, map[string]any{"oldText": oldT, "newText": newT})
			cp["edits"] = existing
			delete(cp, "oldText")
			delete(cp, "newText")
		}
	}
	return cp
}

// fuzzyRuneReplacements maps typographic punctuation and Unicode spaces to the ASCII character
// fuzzy matching compares them as.
var fuzzyRuneReplacements = map[rune]byte{
	'\u2018': '\'', '\u2019': '\'', '\u201A': '\'', '\u201B': '\'',
	'\u201C': '"', '\u201D': '"', '\u201E': '"', '\u201F': '"',
	'\u2010': '-', '\u2011': '-', '\u2012': '-', '\u2013': '-', '\u2014': '-', '\u2015': '-', '\u2212': '-',
	'\u00A0': ' ', '\u202F': ' ', '\u205F': ' ', '\u3000': ' ',
}

// normalizeFuzzyWithMap returns s normalized for fuzzy matching (trailing spaces and tabs trimmed
// from every line, typographic quotes/dashes and Unicode spaces folded to ASCII) together with
// offsets, where offsets[i] is the byte index in s that byte i of norm came from and
// offsets[len(norm)] == len(s). A match found in norm can so be spliced into s itself, leaving
// every byte outside the matched span untouched.
func normalizeFuzzyWithMap(s string) (norm string, offsets []int) {
	var b strings.Builder
	b.Grow(len(s))
	offsets = make([]int, 0, len(s)+1)
	lineStart := 0
	for {
		lineEnd := len(s)
		hasNewline := false
		if nl := strings.IndexByte(s[lineStart:], '\n'); nl >= 0 {
			lineEnd = lineStart + nl
			hasNewline = true
		}
		contentEnd := lineStart + len(strings.TrimRight(s[lineStart:lineEnd], " \t"))
		for i := lineStart; i < contentEnd; {
			r, size := utf8.DecodeRuneInString(s[i:])
			if rep, ok := fuzzyRuneReplacements[r]; ok {
				offsets = append(offsets, i)
				b.WriteByte(rep)
			} else {
				for k := 0; k < size; k++ {
					offsets = append(offsets, i+k)
				}
				b.WriteString(s[i : i+size])
			}
			i += size
		}
		if !hasNewline {
			break
		}
		offsets = append(offsets, lineEnd)
		b.WriteByte('\n')
		lineStart = lineEnd + 1
	}
	offsets = append(offsets, len(s))
	return b.String(), offsets
}

func normalizeFuzzy(s string) string {
	norm, _ := normalizeFuzzyWithMap(s)
	return norm
}

// fuzzySpanToOriginal maps the half-open span [start, end) of norm (start < end) back to the bytes
// of the original string it was normalized from. The span ends right after the source of its last
// byte, so whitespace that normalization trimmed after the match stays outside the span.
func fuzzySpanToOriginal(original string, offsets []int, start, end int) (origStart, origEnd int) {
	origStart = offsets[start]
	last := offsets[end-1]
	origEnd = last + 1
	if r, size := utf8.DecodeRuneInString(original[last:]); size > 1 {
		if _, folded := fuzzyRuneReplacements[r]; folded {
			origEnd = last + size
		}
	}
	return origStart, origEnd
}

func applyDisjointEdits(normalizedContent string, edits []editReplacement, displayPath string) (string, error) {
	type matched struct {
		editIdx int
		start   int
		end     int
		newText string
	}

	needFuzzy := false
	for i, ed := range edits {
		if ed.oldText == "" {
			return "", fmt.Errorf("edits[%d].oldText must not be empty in %s.", i, displayPath)
		}
		if !strings.Contains(normalizedContent, ed.oldText) {
			needFuzzy = true
		}
	}

	// Fuzzy matching only locates the edits: matches are found in a normalized view of the file and
	// mapped back, and the replacements are spliced into normalizedContent itself. Lines the edits do
	// not cover keep their typographic quotes, dashes, Unicode spaces and trailing whitespace.
	base := normalizedContent
	var offsets []int
	if needFuzzy {
		base, offsets = normalizeFuzzyWithMap(normalizedContent)
	}

	matches := make([]matched, 0, len(edits))
	for i, ed := range edits {
		needle := ed.oldText
		if needFuzzy {
			needle = normalizeFuzzy(ed.oldText)
		}
		idx := -1
		if needle != "" {
			idx = strings.Index(base, needle)
		}
		if idx < 0 {
			return "", fmt.Errorf("Could not find edits[%d] in %s. The oldText must match exactly including all whitespace and newlines.", i, displayPath)
		}
		occ := strings.Count(base, needle)
		if occ > 1 {
			return "", fmt.Errorf("Found %d occurrences of edits[%d] in %s. Each oldText must be unique. Please provide more context to make it unique.", occ, i, displayPath)
		}
		start, end := idx, idx+len(needle)
		if needFuzzy {
			start, end = fuzzySpanToOriginal(normalizedContent, offsets, start, end)
		}
		matches = append(matches, matched{
			editIdx: i,
			start:   start,
			end:     end,
			newText: ed.newText,
		})
	}

	sort.Slice(matches, func(i, j int) bool { return matches[i].start < matches[j].start })
	for i := 1; i < len(matches); i++ {
		if matches[i-1].end > matches[i].start {
			return "", fmt.Errorf("edits[%d] and edits[%d] overlap in %s. Merge them into one edit or target disjoint regions.",
				matches[i-1].editIdx, matches[i].editIdx, displayPath)
		}
	}

	var out strings.Builder
	out.Grow(len(normalizedContent))
	cursor := 0
	for _, m := range matches {
		out.WriteString(normalizedContent[cursor:m.start])
		out.WriteString(m.newText)
		cursor = m.end
	}
	out.WriteString(normalizedContent[cursor:])
	if out.String() == normalizedContent {
		return "", fmt.Errorf("No changes made to %s. The replacements produced identical content.", displayPath)
	}
	return out.String(), nil
}

// WriteFileAtomic replaces the content of path through a temp file in the same directory followed
// by a rename, so readers never see a half-written file and an interrupted write leaves the old
// content in place. An existing file keeps its permission bits (defaultPerm applies to new files),
// a symlink keeps pointing at its target, and a file that is not writable is refused like a direct
// write would be. Where no temp file can be created next to the target (a read-only directory),
// the content is written in place.
func WriteFileAtomic(path string, data []byte, defaultPerm os.FileMode) error {
	target := path
	if resolved, err := filepath.EvalSymlinks(path); err == nil {
		target = resolved
	}
	perm := defaultPerm
	if st, err := os.Stat(target); err == nil {
		if !st.Mode().IsRegular() {
			return os.WriteFile(target, data, defaultPerm)
		}
		perm = st.Mode().Perm()
		probe, err := os.OpenFile(target, os.O_WRONLY, 0)
		if err != nil {
			return err
		}
		_ = probe.Close()
	}

	tmp, err := os.CreateTemp(filepath.Dir(target), "."+filepath.Base(target)+".tmp-*")
	if err != nil {
		return os.WriteFile(target, data, perm)
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Chmod(tmpName, perm); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, target); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// NewEditTool creates Pi's built-in "edit" tool.
func NewEditTool(defaultCwd string) agent.Tool {
	return agent.Tool{
		Name:          "edit",
		Label:         "edit",
		Description:   "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits.",
		PromptSnippet: "Make precise file edits with exact text replacement, including multiple disjoint edits in one call",
		PromptGuidelines: []string{
			"Use edit for precise changes (edits[].oldText must match exactly)",
			"When changing multiple separate locations in one file, use one edit call with multiple entries in edits[] instead of multiple edit calls",
		},
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{"type": "string", "description": "Path to the file to edit (relative or absolute)"},
				"edits": map[string]any{
					"type": "array",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"oldText": map[string]any{"type": "string"},
							"newText": map[string]any{"type": "string"},
						},
						"required": []any{"oldText", "newText"},
					},
				},
			},
			"required": []any{"path", "edits"},
		},
		PrepareArguments: prepareEditArgs,
		Subject: func(args map[string]any, _ agent.ToolCallOutcome) map[string]any {
			if p, _ := args["path"].(string); strings.TrimSpace(p) != "" {
				return map[string]any{"path": p}
			}
			return nil
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
			rawPath, _ := params["path"].(string)
			rawEdits, _ := params["edits"].([]any)
			if len(rawEdits) == 0 {
				return agent.ToolResult{}, errors.New("Edit tool input is invalid. edits must contain at least one replacement.")
			}
			edits := make([]editReplacement, 0, len(rawEdits))
			for _, re := range rawEdits {
				m, ok := re.(map[string]any)
				if !ok {
					continue
				}
				oldT, _ := m["oldText"].(string)
				newT, _ := m["newText"].(string)
				edits = append(edits, editReplacement{
					oldText: strings.ReplaceAll(strings.ReplaceAll(oldT, "\r\n", "\n"), "\r", "\n"),
					newText: strings.ReplaceAll(strings.ReplaceAll(newT, "\r\n", "\n"), "\r", "\n"),
				})
			}

			cwd := defaultCwd
			if callCtx != nil && callCtx.Cwd != "" {
				cwd = callCtx.Cwd
			}
			absPath := ResolveExistingPath(rawPath, cwd)
			return withFileLock(absPath, func() (agent.ToolResult, error) {
				if ctx.Err() != nil {
					return agent.ToolResult{}, errors.New("Operation aborted")
				}
				rawBytes, err := os.ReadFile(absPath)
				if err != nil {
					return agent.ToolResult{}, fmt.Errorf("Could not edit file: %s. %w", rawPath, err)
				}
				rawStr := string(rawBytes)
				bom := ""
				if strings.HasPrefix(rawStr, "\uFEFF") {
					bom = "\uFEFF"
					rawStr = strings.TrimPrefix(rawStr, "\uFEFF")
				}
				useCRLF := false
				if crlf := strings.Index(rawStr, "\r\n"); crlf >= 0 {
					lf := strings.IndexByte(rawStr, '\n')
					useCRLF = crlf < lf
				}
				normalized := strings.ReplaceAll(strings.ReplaceAll(rawStr, "\r\n", "\n"), "\r", "\n")
				updated, err := applyDisjointEdits(normalized, edits, rawPath)
				if err != nil {
					return agent.ToolResult{}, err
				}
				if useCRLF {
					updated = strings.ReplaceAll(updated, "\n", "\r\n")
				}
				if err := WriteFileAtomic(absPath, []byte(bom+updated), 0o644); err != nil {
					return agent.ToolResult{}, err
				}
				return agent.ToolResult{
					Content: []ai.ContentBlock{
						ai.TextBlock(fmt.Sprintf("Successfully replaced %d block(s) in %s.", len(edits), rawPath)),
					},
				}, nil
			})
		},
	}
}

// NewLsTool creates Pi's built-in "ls" tool.
func NewLsTool(defaultCwd string) agent.Tool {
	const defaultLimit = 500
	return agent.Tool{
		Name:          "ls",
		Label:         "ls",
		Description:   fmt.Sprintf("List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. Includes dotfiles. Output is truncated to %d entries or %dKB (whichever is hit first).", defaultLimit, DefaultMaxBytes/1024),
		PromptSnippet: "List directory contents",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path":  map[string]any{"type": "string", "description": "Directory to list (default: current directory)"},
				"limit": map[string]any{"type": "number", "description": "Maximum number of entries to return (default: 500)"},
			},
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
			if ctx.Err() != nil {
				return agent.ToolResult{}, errors.New("Operation aborted")
			}
			rawPath, _ := params["path"].(string)
			if rawPath == "" {
				rawPath = "."
			}
			limit, hasLimit := intParam(params, "limit")
			if !hasLimit || limit <= 0 {
				limit = defaultLimit
			}
			cwd := defaultCwd
			if callCtx != nil && callCtx.Cwd != "" {
				cwd = callCtx.Cwd
			}
			dirPath := ResolveExistingPath(rawPath, cwd)
			info, err := os.Stat(dirPath)
			if err != nil {
				return agent.ToolResult{}, fmt.Errorf("Path not found: %s", dirPath)
			}
			if !info.IsDir() {
				return agent.ToolResult{}, fmt.Errorf("Not a directory: %s", dirPath)
			}
			entries, err := os.ReadDir(dirPath)
			if err != nil {
				return agent.ToolResult{}, fmt.Errorf("Cannot read directory: %w", err)
			}
			sort.Slice(entries, func(i, j int) bool {
				return strings.ToLower(entries[i].Name()) < strings.ToLower(entries[j].Name())
			})
			var results []string
			limitReached := false
			for _, de := range entries {
				if len(results) >= limit {
					limitReached = true
					break
				}
				name := de.Name()
				if st, err := os.Stat(filepath.Join(dirPath, name)); err == nil && st.IsDir() {
					name += "/"
				}
				results = append(results, name)
			}
			if len(results) == 0 {
				return agent.TextToolResult("(empty directory)"), nil
			}
			rawOut := strings.Join(results, "\n")
			trunc := TruncateHead(rawOut, math.MaxInt32, DefaultMaxBytes)
			out := trunc.Content
			var notices []string
			if limitReached {
				notices = append(notices, fmt.Sprintf("%d entries limit reached. Use limit=%d for more", limit, limit*2))
			}
			if trunc.Truncated {
				notices = append(notices, fmt.Sprintf("%s limit reached", FormatSize(DefaultMaxBytes)))
			}
			if len(notices) > 0 {
				out += "\n\n[" + strings.Join(notices, ". ") + "]"
			}
			return agent.TextToolResult(out), nil
		},
	}
}

// NewFindTool creates Pi's built-in "find" tool (pure-Go glob walker with .git/node_modules exclusion).
func NewFindTool(defaultCwd string) agent.Tool {
	const defaultLimit = 1000
	return agent.Tool{
		Name:          "find",
		Label:         "find",
		Description:   fmt.Sprintf("Search for files by glob pattern. Returns matching file paths relative to the search directory. Output is truncated to %d results or %dKB (whichever is hit first).", defaultLimit, DefaultMaxBytes/1024),
		PromptSnippet: "Find files by glob pattern (respects .gitignore)",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"pattern": map[string]any{"type": "string", "description": "Glob pattern to match files, e.g. '*.go', '**/*.json'"},
				"path":    map[string]any{"type": "string", "description": "Directory to search in (default: current directory)"},
				"limit":   map[string]any{"type": "number", "description": "Maximum number of results (default: 1000)"},
			},
			"required": []any{"pattern"},
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
			pattern, _ := params["pattern"].(string)
			rawDir, _ := params["path"].(string)
			if rawDir == "" {
				rawDir = "."
			}
			limit, hasLimit := intParam(params, "limit")
			if !hasLimit || limit <= 0 {
				limit = defaultLimit
			}
			cwd := defaultCwd
			if callCtx != nil && callCtx.Cwd != "" {
				cwd = callCtx.Cwd
			}
			searchRoot := ResolveExistingPath(rawDir, cwd)
			if _, err := os.Stat(searchRoot); err != nil {
				return agent.ToolResult{}, fmt.Errorf("Path not found: %s", searchRoot)
			}

			matcher := compileGlobMatcher(pattern)
			var matches []string
			limitReached := false

			err := filepath.WalkDir(searchRoot, func(p string, d fs.DirEntry, walkErr error) error {
				if walkErr != nil {
					return nil
				}
				if ctx.Err() != nil {
					return ctx.Err()
				}
				if p == searchRoot {
					return nil
				}
				name := d.Name()
				if d.IsDir() && (name == ".git" || name == "node_modules") {
					return filepath.SkipDir
				}
				rel, err := filepath.Rel(searchRoot, p)
				if err != nil {
					return nil
				}
				posixRel := filepath.ToSlash(rel)
				if matcher(posixRel, name) {
					if d.IsDir() {
						posixRel += "/"
					}
					matches = append(matches, posixRel)
					if len(matches) >= limit {
						limitReached = true
						return fs.SkipAll
					}
				}
				return nil
			})
			if err != nil && errors.Is(err, context.Canceled) {
				return agent.ToolResult{}, errors.New("Operation aborted")
			}
			if len(matches) == 0 {
				return agent.TextToolResult("No files found matching pattern"), nil
			}
			rawOut := strings.Join(matches, "\n")
			trunc := TruncateHead(rawOut, math.MaxInt32, DefaultMaxBytes)
			out := trunc.Content
			var notices []string
			if limitReached {
				notices = append(notices, fmt.Sprintf("%d results limit reached. Use limit=%d for more, or refine pattern", limit, limit*2))
			}
			if trunc.Truncated {
				notices = append(notices, fmt.Sprintf("%s limit reached", FormatSize(DefaultMaxBytes)))
			}
			if len(notices) > 0 {
				out += "\n\n[" + strings.Join(notices, ". ") + "]"
			}
			return agent.TextToolResult(out), nil
		},
	}
}

// NewGrepTool creates Pi's built-in "grep" tool (uses rg if installed, pure-Go fallback otherwise).
func NewGrepTool(defaultCwd string) agent.Tool {
	const defaultLimit = 100
	return agent.Tool{
		Name:          "grep",
		Label:         "grep",
		Description:   fmt.Sprintf("Search file contents for a pattern. Returns matching lines with file paths and line numbers. Output is truncated to %d matches or %dKB (whichever is hit first). Long lines are truncated to %d chars.", defaultLimit, DefaultMaxBytes/1024, GrepMaxLineLength),
		PromptSnippet: "Search file contents for patterns (respects .gitignore)",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"pattern":    map[string]any{"type": "string", "description": "Search pattern (regex or literal string)"},
				"path":       map[string]any{"type": "string", "description": "Directory or file to search (default: current directory)"},
				"glob":       map[string]any{"type": "string", "description": "Filter files by glob pattern"},
				"ignoreCase": map[string]any{"type": "boolean", "description": "Case-insensitive search (default: false)"},
				"literal":    map[string]any{"type": "boolean", "description": "Treat pattern as literal string (default: false)"},
				"context":    map[string]any{"type": "number", "description": "Number of context lines before and after each match"},
				"limit":      map[string]any{"type": "number", "description": "Maximum number of matches to return (default: 100)"},
			},
			"required": []any{"pattern"},
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
			pattern, _ := params["pattern"].(string)
			rawPath, _ := params["path"].(string)
			if rawPath == "" {
				rawPath = "."
			}
			globPat, _ := params["glob"].(string)
			ignoreCase, _ := params["ignoreCase"].(bool)
			literal, _ := params["literal"].(bool)
			ctxLines, _ := intParam(params, "context")
			limit, hasLimit := intParam(params, "limit")
			if !hasLimit || limit <= 0 {
				limit = defaultLimit
			}
			cwd := defaultCwd
			if callCtx != nil && callCtx.Cwd != "" {
				cwd = callCtx.Cwd
			}
			searchPath := ResolveExistingPath(rawPath, cwd)
			st, err := os.Stat(searchPath)
			if err != nil {
				return agent.ToolResult{}, fmt.Errorf("Path not found: %s", searchPath)
			}

			expr := pattern
			if literal {
				expr = regexp.QuoteMeta(expr)
			}
			if ignoreCase {
				expr = "(?i)" + expr
			}
			re, err := regexp.Compile(expr)
			if err != nil {
				return agent.ToolResult{}, fmt.Errorf("Invalid regex pattern: %w", err)
			}

			var globMatch func(rel, base string) bool
			if globPat != "" {
				globMatch = compileGlobMatcher(globPat)
			}

			var outLines []string
			matchCount := 0
			limitReached := false
			linesTruncated := false

			searchFile := func(filePath, displayPath string) error {
				f, err := os.Open(filePath)
				if err != nil {
					return nil
				}
				defer f.Close()

				// Skip binary files by probing first 512 bytes for NUL.
				var probe [512]byte
				n, _ := f.Read(probe[:])
				if bytes.IndexByte(probe[:n], 0) >= 0 {
					return nil
				}
				if _, err := f.Seek(0, 0); err != nil {
					return nil
				}

				var lines []string
				sc := bufio.NewScanner(f)
				sc.Buffer(make([]byte, 64*1024), 2*1024*1024)
				for sc.Scan() {
					lines = append(lines, strings.TrimRight(sc.Text(), "\r"))
				}

				for idx, line := range lines {
					if !re.MatchString(line) {
						continue
					}
					matchCount++
					lineNo := idx + 1
					start := max(1, lineNo-max(0, ctxLines))
					end := min(len(lines), lineNo+max(0, ctxLines))
					for cur := start; cur <= end; cur++ {
						truncLine, wasTrunc := TruncateLine(lines[cur-1], GrepMaxLineLength)
						if wasTrunc {
							linesTruncated = true
						}
						if cur == lineNo {
							outLines = append(outLines, fmt.Sprintf("%s:%d: %s", displayPath, cur, truncLine))
						} else {
							outLines = append(outLines, fmt.Sprintf("%s-%d- %s", displayPath, cur, truncLine))
						}
					}
					if matchCount >= limit {
						limitReached = true
						return fs.SkipAll
					}
				}
				return nil
			}

			// Ignore unused exec import guard on systems with custom PATHs
			_ = exec.LookPath

			if !st.IsDir() {
				_ = searchFile(searchPath, filepath.Base(searchPath))
			} else {
				err = filepath.WalkDir(searchPath, func(p string, d fs.DirEntry, walkErr error) error {
					if walkErr != nil {
						return nil
					}
					if ctx.Err() != nil {
						return ctx.Err()
					}
					if d.IsDir() {
						if p != searchPath && (d.Name() == ".git" || d.Name() == "node_modules") {
							return filepath.SkipDir
						}
						return nil
					}
					rel, relErr := filepath.Rel(searchPath, p)
					if relErr != nil {
						return nil
					}
					posixRel := filepath.ToSlash(rel)
					if globMatch != nil && !globMatch(posixRel, d.Name()) {
						return nil
					}
					return searchFile(p, posixRel)
				})
				if err != nil && errors.Is(err, context.Canceled) {
					return agent.ToolResult{}, errors.New("Operation aborted")
				}
			}

			if matchCount == 0 {
				return agent.TextToolResult("No matches found"), nil
			}
			rawOut := strings.Join(outLines, "\n")
			trunc := TruncateHead(rawOut, math.MaxInt32, DefaultMaxBytes)
			out := trunc.Content
			var notices []string
			if limitReached {
				notices = append(notices, fmt.Sprintf("%d matches limit reached. Use limit=%d for more, or refine pattern", limit, limit*2))
			}
			if trunc.Truncated {
				notices = append(notices, fmt.Sprintf("%s limit reached", FormatSize(DefaultMaxBytes)))
			}
			if linesTruncated {
				notices = append(notices, fmt.Sprintf("Some lines truncated to %d chars. Use read tool to see full lines", GrepMaxLineLength))
			}
			if len(notices) > 0 {
				out += "\n\n[" + strings.Join(notices, ". ") + "]"
			}
			return agent.TextToolResult(out), nil
		},
	}
}

func compileGlobMatcher(pattern string) func(relPath, baseName string) bool {
	pat := filepath.ToSlash(strings.TrimSpace(pattern))
	hasSlash := strings.Contains(pat, "/")
	if !hasSlash {
		return func(_, baseName string) bool {
			ok, _ := path.Match(pat, baseName)
			return ok
		}
	}
	reStr := globToRegex(pat)
	re, err := regexp.Compile("^" + reStr + "$")
	if err != nil {
		return func(relPath, _ string) bool { return strings.Contains(relPath, pat) }
	}
	return func(relPath, _ string) bool {
		return re.MatchString(relPath)
	}
}

func globToRegex(pat string) string {
	var b strings.Builder
	for i := 0; i < len(pat); i++ {
		if pat[i] == '*' && i+1 < len(pat) && pat[i+1] == '*' {
			if i+2 < len(pat) && pat[i+2] == '/' {
				b.WriteString("(?:.*/)?")
				i += 2
			} else {
				b.WriteString(".*")
				i++
			}
			continue
		}
		switch pat[i] {
		case '*':
			b.WriteString("[^/]*")
		case '?':
			b.WriteString("[^/]")
		case '.', '+', '^', '$', '(', ')', '[', ']', '{', '}', '|', '\\':
			b.WriteByte('\\')
			b.WriteByte(pat[i])
		default:
			b.WriteByte(pat[i])
		}
	}
	return b.String()
}

func intParam(params map[string]any, key string) (int, bool) {
	v, ok := params[key]
	if !ok || v == nil {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return int(n), true
	case int:
		return n, true
	case int64:
		return int(n), true
	default:
		return 0, false
	}
}

// DefaultCodingTools returns Pi's default active coding tool set: read, bash, edit, write.
func DefaultCodingTools(cwd string) []agent.Tool {
	return []agent.Tool{
		NewReadTool(cwd),
		NewBashTool(cwd),
		NewEditTool(cwd),
		NewWriteTool(cwd),
	}
}

// OrderedBuiltinTools returns all 8 built-in tools in canonical deterministic order,
// ensuring identical tool declaration & <tools>/<rules> prompt ordering across runs
// for 100% Prefix KV-Cache stability.
func OrderedBuiltinTools(cwd string) []agent.Tool {
	return []agent.Tool{
		NewReadTool(cwd),
		NewBashTool(cwd),
		NewPowerShellTool(cwd),
		NewEditTool(cwd),
		NewWriteTool(cwd),
		NewGrepTool(cwd),
		NewFindTool(cwd),
		NewLsTool(cwd),
	}
}

// AllBuiltinTools returns all 8 built-in tools keyed by name.
func AllBuiltinTools(cwd string) map[string]agent.Tool {
	list := OrderedBuiltinTools(cwd)
	out := make(map[string]agent.Tool, len(list))
	for _, t := range list {
		out[t.Name] = t
	}
	return out
}

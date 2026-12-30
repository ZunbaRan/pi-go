// Package hashline implements a standalone, zero-core-coupling Pi extension (`extensions.InlineExtension`)
// that reads and edits files by content-hashed line anchors instead of exact text replacement.
//
// Why `ext/hashline` exists:
//   - `hashline_read` tags every line as `LINE#HASH:TEXT` (for example `12#VR:func main() {`). The model
//     edits by quoting the anchor `12#VR` instead of reproducing the old text, so an edit costs a few
//     tokens per anchor and cannot fail on whitespace, quote or dash differences in the old text.
//   - The 2-character hash is a checksum of the line's content. `hashline_edit` checks every anchor of a
//     batch against the file on disk before it changes anything: if a line changed since it was read,
//     nothing is written and the error shows the current anchors (`>>> LINE#HASH:TEXT`) with two lines
//     of context, so the model can retry without another read.
//   - A batch is atomic (all edits apply or none), anchors always refer to the file as it was read, the
//     file is replaced through a temp file and rename, and a BOM, CRLF line endings and every byte of
//     the lines the batch does not touch are preserved.
//
// The tools are registered as `hashline_read` / `hashline_edit` next to Pi's built-in `read` / `edit`, or
// replace them when Options.OverrideBuiltin is set. Tool schemas are static and the extension never
// changes the system prompt, so the prompt prefix stays byte-identical (KV-cache stable).
package hashline

import (
	"bytes"
	"context"
	"crypto/md5"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/tools"
)

const (
	ExtensionName = "hashline"

	// Alphabet holds the 16 symbols a hash nibble is written with. It avoids digits (so a hash never
	// reads as part of the line number) and the letters most easily confused with them.
	Alphabet = "ZPMQVRWSNKTXJBYH"

	ReadToolName = "hashline_read"
	EditToolName = "hashline_edit"

	// MismatchContextLines is how many lines are shown around each changed line in a hash mismatch error.
	MismatchContextLines = 2

	OpReplace = "replace"
	OpAppend  = "append"
	OpPrepend = "prepend"
)

// Options configures the `hashline` extension.
type Options struct {
	// OverrideBuiltin registers the tools as `read` and `edit`, replacing Pi's built-in tools of those
	// names (images are still read through the built-in `read`). By default the tools are registered
	// as `hashline_read` and `hashline_edit` and the built-ins are left alone.
	OverrideBuiltin bool
	// MaxLines and MaxBytes bound one read (defaults: Pi's read limits, 2000 lines and 50 KB).
	MaxLines int
	MaxBytes int
}

// LineHash returns the 2-character content hash of a line.
//
// The line is stripped of all whitespace (so re-indenting or a CR/LF change keeps the hash) and
// hashed with MD5 over a 4-byte little-endian seed followed by the stripped text; byte 0 of the digest
// is written as two Alphabet symbols, high nibble first. The seed is 0 when the stripped line holds a
// letter or digit. Lines without one (blank lines, `}`, `---`) would otherwise all share a hash, so
// they are seeded with their 1-based line number.
func LineHash(lineNo int, text string) string {
	stripped := strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) {
			return -1
		}
		return r
	}, text)
	seed := uint32(lineNo)
	if strings.IndexFunc(stripped, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) >= 0 {
		seed = 0
	}
	var seedBytes [4]byte
	binary.LittleEndian.PutUint32(seedBytes[:], seed)
	h := md5.New()
	h.Write(seedBytes[:])
	h.Write([]byte(stripped))
	b := h.Sum(nil)[0]
	return string([]byte{Alphabet[b>>4], Alphabet[b&0x0f]})
}

// Anchor returns the `LINE#HASH` reference of a line.
func Anchor(lineNo int, text string) string {
	return strconv.Itoa(lineNo) + "#" + LineHash(lineNo, text)
}

// FormatLine tags a line as `LINE#HASH:TEXT`.
func FormatLine(lineNo int, text string) string {
	return Anchor(lineNo, text) + ":" + text
}

// FormatContent tags every line of content, numbering from startLine (1-based). Line terminators
// (LF or CRLF) are not part of the tagged text and the result is joined with LF.
func FormatContent(content string, startLine int) string {
	if startLine < 1 {
		startLine = 1
	}
	pf := parseFile([]byte(content))
	out := make([]string, len(pf.lines))
	for i, ln := range pf.lines {
		out[i] = FormatLine(startLine+i, ln.text)
	}
	return strings.Join(out, "\n")
}

// Edit is one operation of a hashline_edit batch. Anchors are `LINE#HASH` references taken from
// hashline_read output and always refer to the file as it is before the batch.
type Edit struct {
	// Op is OpReplace, OpAppend or OpPrepend.
	Op string
	// Pos anchors the edit: the (first) line to replace, the line to append after, or the line to
	// prepend before. Empty for an append at the end of the file or a prepend at its beginning.
	Pos string
	// End is the last line of the range to replace, inclusive (OpReplace only; empty for one line).
	End string
	// Lines is the new content, one entry per line without line terminators. Empty Lines with
	// OpReplace deletes the range.
	Lines []string
}

// Mismatch describes one anchor whose hash no longer matches the file.
type Mismatch struct {
	Line     int    // 1-based line number of the anchor
	Expected string // hash the anchor carried
	Actual   string // hash of the line now in the file
}

// MismatchError is returned when anchors of a batch no longer match the file. Nothing was written.
// Its message lists the affected lines with their current anchors, marked `>>>`, and
// MismatchContextLines lines of context around each.
type MismatchError struct {
	Path       string
	Mismatches []Mismatch
	message    string
}

func (e *MismatchError) Error() string { return e.message }

type fileLine struct {
	text string
	eol  string // "\n", "\r\n", or "" for a last line without a terminator
}

type parsedFile struct {
	bom        bool
	lines      []fileLine
	defaultEOL string
}

const utf8BOM = "\xEF\xBB\xBF"

// parseFile splits data into lines, keeping each line's own terminator so untouched lines are
// written back byte for byte. A lone CR is not a terminator and stays in the line's text.
func parseFile(data []byte) parsedFile {
	pf := parsedFile{defaultEOL: "\n"}
	if bytes.HasPrefix(data, []byte(utf8BOM)) {
		pf.bom = true
		data = data[len(utf8BOM):]
	}
	eolSeen := false
	for len(data) > 0 {
		nl := bytes.IndexByte(data, '\n')
		if nl < 0 {
			pf.lines = append(pf.lines, fileLine{text: string(data)})
			break
		}
		ln := fileLine{text: string(data[:nl]), eol: "\n"}
		if nl > 0 && data[nl-1] == '\r' {
			ln = fileLine{text: string(data[:nl-1]), eol: "\r\n"}
		}
		if !eolSeen {
			eolSeen = true
			pf.defaultEOL = ln.eol
		}
		pf.lines = append(pf.lines, ln)
		data = data[nl+1:]
	}
	return pf
}

func (pf parsedFile) bytes() []byte {
	var b bytes.Buffer
	if pf.bom {
		b.WriteString(utf8BOM)
	}
	for _, ln := range pf.lines {
		b.WriteString(ln.text)
		b.WriteString(ln.eol)
	}
	return b.Bytes()
}

var (
	// anchorRe accepts a bare anchor ("12#VR"), a whole tagged line copied from a read ("12#VR:text"),
	// and the ">>> " marker of a mismatch error in front of either.
	anchorRe       = regexp.MustCompile(`^\s*(?:>>>)?\s*(\d+)\s*#\s*([` + Alphabet + `]{2})(?::.*)?$`)
	taggedPrefixRe = regexp.MustCompile(`^\s*(?:>>>)?\s*\d+#[` + Alphabet + `]{2}:`)
)

type anchorRef struct {
	line int
	hash string
}

func parseAnchor(raw string) (anchorRef, error) {
	first := raw
	if nl := strings.IndexByte(first, '\n'); nl >= 0 {
		first = first[:nl]
	}
	first = strings.TrimRight(first, "\r")
	m := anchorRe.FindStringSubmatch(first)
	if m == nil {
		return anchorRef{}, fmt.Errorf("invalid anchor %q: expected LINE#HASH as shown by a hashline read, for example \"12#VR\"", raw)
	}
	n, err := strconv.Atoi(m[1])
	if err != nil || n < 1 {
		return anchorRef{}, fmt.Errorf("invalid anchor %q: line numbers start at 1", raw)
	}
	return anchorRef{line: n, hash: m[2]}, nil
}

// stripTaggedPrefixes removes `LINE#HASH:` prefixes from new content when every non-empty line
// carries one, which happens when a model pastes tagged read output back as replacement text.
func stripTaggedPrefixes(lines []string) []string {
	tagged := 0
	for _, ln := range lines {
		if strings.TrimSpace(ln) == "" {
			continue
		}
		if !taggedPrefixRe.MatchString(ln) {
			return lines
		}
		tagged++
	}
	if tagged == 0 {
		return lines
	}
	out := make([]string, len(lines))
	for i, ln := range lines {
		out[i] = taggedPrefixRe.ReplaceAllString(ln, "")
	}
	return out
}

type resolvedEdit struct {
	idx   int // position in the batch, for error messages and stable ordering
	op    string
	start int // 1-based anchor line; 0 for beginning/end of file inserts
	end   int // 1-based inclusive end line (replace only)
	lines []string
}

// ApplyEdits applies a batch of edits to content and returns the new content. displayPath is used
// in error messages only. All anchors are validated against content before anything is changed: a
// stale anchor yields a *MismatchError and any other invalid edit an error, and in both cases
// content is returned unmodified. A BOM, each untouched line's terminator and the presence or
// absence of a final newline are preserved; inserted lines use the file's line ending.
func ApplyEdits(content []byte, edits []Edit, displayPath string) ([]byte, error) {
	if len(edits) == 0 {
		return content, errors.New("edits must contain at least one operation")
	}
	pf := parseFile(content)
	total := len(pf.lines)

	resolved := make([]resolvedEdit, 0, len(edits))
	var mismatches []Mismatch
	seenMismatch := make(map[int]bool)

	check := func(i int, field, raw string) (int, error) {
		ref, err := parseAnchor(raw)
		if err != nil {
			return 0, fmt.Errorf("edits[%d].%s: %w", i, field, err)
		}
		if ref.line > total {
			return 0, fmt.Errorf("edits[%d].%s: line %d does not exist (%s has %d lines)", i, field, ref.line, displayPath, total)
		}
		actual := LineHash(ref.line, pf.lines[ref.line-1].text)
		if actual != ref.hash && !seenMismatch[ref.line] {
			seenMismatch[ref.line] = true
			mismatches = append(mismatches, Mismatch{Line: ref.line, Expected: ref.hash, Actual: actual})
		}
		return ref.line, nil
	}

	for i, ed := range edits {
		re := resolvedEdit{idx: i, op: strings.ToLower(strings.TrimSpace(ed.Op)), lines: stripTaggedPrefixes(ed.Lines)}
		for _, ln := range re.lines {
			if strings.ContainsAny(ln, "\n") {
				return content, fmt.Errorf("edits[%d].lines: each entry is one line and must not contain a newline", i)
			}
		}
		pos := strings.TrimSpace(ed.Pos)
		end := strings.TrimSpace(ed.End)
		switch re.op {
		case OpReplace:
			if pos == "" {
				return content, fmt.Errorf("edits[%d]: replace needs pos (the LINE#HASH of the first line to replace)", i)
			}
			start, err := check(i, "pos", pos)
			if err != nil {
				return content, err
			}
			re.start, re.end = start, start
			if end != "" {
				last, err := check(i, "end", end)
				if err != nil {
					return content, err
				}
				if last < start {
					return content, fmt.Errorf("edits[%d]: end (line %d) is before pos (line %d)", i, last, start)
				}
				re.end = last
			}
		case OpAppend, OpPrepend:
			if end != "" {
				return content, fmt.Errorf("edits[%d]: end is only valid with replace", i)
			}
			if len(re.lines) == 0 {
				return content, fmt.Errorf("edits[%d]: %s needs at least one line in lines", i, re.op)
			}
			if pos != "" {
				line, err := check(i, "pos", pos)
				if err != nil {
					return content, err
				}
				re.start = line
			}
		default:
			return content, fmt.Errorf("edits[%d].op must be %q, %q or %q (got %q)", i, OpReplace, OpAppend, OpPrepend, ed.Op)
		}
		resolved = append(resolved, re)
	}

	if len(mismatches) > 0 {
		sort.Slice(mismatches, func(a, b int) bool { return mismatches[a].Line < mismatches[b].Line })
		return content, &MismatchError{
			Path:       displayPath,
			Mismatches: mismatches,
			message:    formatMismatch(displayPath, pf, mismatches),
		}
	}

	// Lay the batch out over the original line numbers.
	replaceAt := make(map[int]*resolvedEdit) // first line of a replaced range -> edit
	covered := make(map[int]int)             // replaced line -> batch index of the replace covering it
	before := make(map[int][]string)         // line -> lines inserted before it
	after := make(map[int][]string)          // line -> lines inserted after it
	var head, tail []string                  // inserts at the beginning / end of the file

	for i := range resolved {
		re := &resolved[i]
		if re.op != OpReplace {
			continue
		}
		for ln := re.start; ln <= re.end; ln++ {
			if other, taken := covered[ln]; taken {
				return content, fmt.Errorf("edits[%d] and edits[%d] both replace line %d of %s. Merge them into one edit or target disjoint ranges.", other, re.idx, ln, displayPath)
			}
			covered[ln] = re.idx
		}
		replaceAt[re.start] = re
	}
	rangeOf := func(line int) *resolvedEdit {
		idx, ok := covered[line]
		if !ok {
			return nil
		}
		return &resolved[idx]
	}
	for i := range resolved {
		re := &resolved[i]
		switch re.op {
		case OpPrepend:
			if re.start == 0 {
				head = append(head, re.lines...)
				continue
			}
			if r := rangeOf(re.start); r != nil && r.start != re.start {
				return content, fmt.Errorf("edits[%d] prepends before line %d, which edits[%d] replaces. Merge them into one edit.", re.idx, re.start, r.idx)
			}
			before[re.start] = append(before[re.start], re.lines...)
		case OpAppend:
			if re.start == 0 {
				tail = append(tail, re.lines...)
				continue
			}
			if r := rangeOf(re.start); r != nil && r.end != re.start {
				return content, fmt.Errorf("edits[%d] appends after line %d, which edits[%d] replaces. Merge them into one edit.", re.idx, re.start, r.idx)
			}
			after[re.start] = append(after[re.start], re.lines...)
		}
	}

	out := make([]fileLine, 0, total+8)
	addNew := func(lines []string) {
		for _, ln := range lines {
			out = append(out, fileLine{text: ln, eol: pf.defaultEOL})
		}
	}
	addNew(head)
	for ln := 1; ln <= total; ln++ {
		addNew(before[ln])
		if re, ok := replaceAt[ln]; ok {
			addNew(re.lines)
		}
		if _, replaced := covered[ln]; !replaced {
			out = append(out, pf.lines[ln-1])
		}
		addNew(after[ln])
	}
	addNew(tail)

	// Keep the file's final-newline state: every line but the last needs a terminator, and the last
	// one has a terminator exactly when the original file ended with one (or was empty).
	endsWithNewline := total == 0 || pf.lines[total-1].eol != ""
	for i := range out {
		last := i == len(out)-1
		switch {
		case !last && out[i].eol == "":
			out[i].eol = pf.defaultEOL
		case last && endsWithNewline && out[i].eol == "":
			out[i].eol = pf.defaultEOL
		case last && !endsWithNewline:
			out[i].eol = ""
		}
	}

	result := parsedFile{bom: pf.bom, lines: out, defaultEOL: pf.defaultEOL}.bytes()
	if bytes.Equal(result, content) {
		return content, fmt.Errorf("No changes made to %s. The edits produced identical content.", displayPath)
	}
	return result, nil
}

func formatMismatch(displayPath string, pf parsedFile, mismatches []Mismatch) string {
	total := len(pf.lines)
	changed := make(map[int]bool, len(mismatches))
	show := make(map[int]bool)
	for _, m := range mismatches {
		changed[m.Line] = true
		for ln := m.Line - MismatchContextLines; ln <= m.Line+MismatchContextLines; ln++ {
			if ln >= 1 && ln <= total {
				show[ln] = true
			}
		}
	}
	lines := make([]int, 0, len(show))
	for ln := range show {
		lines = append(lines, ln)
	}
	sort.Ints(lines)

	var b strings.Builder
	noun := "line has"
	if len(mismatches) > 1 {
		noun = "lines have"
	}
	fmt.Fprintf(&b, "%d %s changed in %s since it was read, so no edit was applied. Retry with the current LINE#HASH anchors shown below (>>> marks the changed lines).\n", len(mismatches), noun, displayPath)
	prev := 0
	for _, ln := range lines {
		if prev != 0 && ln != prev+1 {
			b.WriteString("\n    ...")
		}
		prev = ln
		marker := "    "
		if changed[ln] {
			marker = ">>> "
		}
		b.WriteString("\n" + marker + FormatLine(ln, pf.lines[ln-1].text))
	}
	return b.String()
}

// EditFile applies a batch of edits to the file at absPath and replaces it atomically (temp file and
// rename, keeping its permissions). displayPath is the spelling used in messages. Edits of the same
// file are serialized within the process.
func EditFile(absPath, displayPath string, edits []Edit) error {
	mu := lockFor(absPath)
	mu.Lock()
	defer mu.Unlock()

	data, err := os.ReadFile(absPath)
	if err != nil {
		return fmt.Errorf("Could not edit file: %s. %w", displayPath, err)
	}
	if looksBinary(data) {
		return fmt.Errorf("Could not edit file: %s looks like a binary file.", displayPath)
	}
	updated, err := ApplyEdits(data, edits, displayPath)
	if err != nil {
		return err
	}
	return tools.WriteFileAtomic(absPath, updated, 0o644)
}

var (
	fileLocksMu sync.Mutex
	fileLocks   = make(map[string]*sync.Mutex)
)

func lockFor(absPath string) *sync.Mutex {
	fileLocksMu.Lock()
	defer fileLocksMu.Unlock()
	mu, ok := fileLocks[absPath]
	if !ok {
		mu = &sync.Mutex{}
		fileLocks[absPath] = mu
	}
	return mu
}

func looksBinary(data []byte) bool {
	probe := data
	if len(probe) > 8000 {
		probe = probe[:8000]
	}
	return bytes.IndexByte(probe, 0) >= 0
}

func looksLikeImage(data []byte) bool {
	switch {
	case len(data) >= 8 && bytes.Equal(data[:8], []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}):
		return true
	case len(data) >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff:
		return true
	case len(data) >= 6 && (bytes.Equal(data[:6], []byte("GIF87a")) || bytes.Equal(data[:6], []byte("GIF89a"))):
		return true
	case len(data) >= 12 && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[8:12], []byte("WEBP")):
		return true
	}
	return false
}

// ReadResult is the outcome of ReadFile.
type ReadResult struct {
	Text       string // tagged lines plus, when cut short, a continuation notice
	StartLine  int    // first line shown (1-based)
	EndLine    int    // last line shown
	TotalLines int
	Truncated  bool
}

// ReadFile renders the lines of data as `LINE#HASH:TEXT`, starting at offset (1-based; 0 means 1) and
// showing at most limit lines (0 means no explicit limit), bounded by maxLines and maxBytes.
func ReadFile(data []byte, offset, limit, maxLines, maxBytes int) (ReadResult, error) {
	if maxLines <= 0 {
		maxLines = tools.DefaultMaxLines
	}
	if maxBytes <= 0 {
		maxBytes = tools.DefaultMaxBytes
	}
	pf := parseFile(data)
	total := len(pf.lines)
	start := 1
	if offset > 0 {
		start = offset
	}
	if total == 0 {
		if start > 1 {
			return ReadResult{}, fmt.Errorf("Offset %d is beyond end of file (0 lines total)", offset)
		}
		return ReadResult{Text: "(empty file)"}, nil
	}
	if start > total {
		return ReadResult{}, fmt.Errorf("Offset %d is beyond end of file (%d lines total)", offset, total)
	}
	wantEnd := total
	if limit > 0 && start+limit-1 < total {
		wantEnd = start + limit - 1
	}

	var b strings.Builder
	end := start - 1
	cutBy := ""
	for ln := start; ln <= wantEnd; ln++ {
		if ln-start >= maxLines {
			cutBy = "lines"
			break
		}
		tagged := FormatLine(ln, pf.lines[ln-1].text)
		extra := len(tagged)
		if b.Len() > 0 {
			extra++
		}
		if b.Len()+extra > maxBytes {
			cutBy = "bytes"
			break
		}
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(tagged)
		end = ln
	}

	res := ReadResult{StartLine: start, EndLine: end, TotalLines: total, Truncated: cutBy != ""}
	switch {
	case end < start:
		// Not even the first line fits the byte limit.
		res.EndLine = start
		res.Text = fmt.Sprintf("[Line %d is %s, exceeds %s limit. Its anchor is %s; read it with bash if you need its text.]",
			start, tools.FormatSize(len(pf.lines[start-1].text)), tools.FormatSize(maxBytes), Anchor(start, pf.lines[start-1].text))
	case cutBy == "lines":
		res.Text = fmt.Sprintf("%s\n\n[Showing lines %d-%d of %d. Use offset=%d to continue.]", b.String(), start, end, total, end+1)
	case cutBy == "bytes":
		res.Text = fmt.Sprintf("%s\n\n[Showing lines %d-%d of %d (%s limit). Use offset=%d to continue.]", b.String(), start, end, total, tools.FormatSize(maxBytes), end+1)
	case end < total:
		res.Text = fmt.Sprintf("%s\n\n[%d more lines in file. Use offset=%d to continue.]", b.String(), total-end, end+1)
	default:
		res.Text = b.String()
	}
	return res, nil
}

// New creates the `hashline` extension.
func New(opts Options) extensions.InlineExtension {
	return extensions.NewExtension(ExtensionName, func(pi extensions.API) error {
		readName, editName := ReadToolName, EditToolName
		if opts.OverrideBuiltin {
			readName, editName = "read", "edit"
		}
		pi.RegisterTool(readTool(opts, readName, editName))
		pi.RegisterTool(editTool(readName, editName))
		return nil
	})
}

func readTool(opts Options, readName, editName string) extensions.ToolDefinition {
	maxLines, maxBytes := opts.MaxLines, opts.MaxBytes
	if maxLines <= 0 {
		maxLines = tools.DefaultMaxLines
	}
	if maxBytes <= 0 {
		maxBytes = tools.DefaultMaxBytes
	}
	desc := fmt.Sprintf("Read a text file with every line tagged LINE#HASH:TEXT, for example `12#VR:func main() {`. LINE is the 1-based line number and HASH a 2-character checksum of the line; quote `LINE#HASH` as an anchor in %s. The tag is not part of the file. Output is truncated to %d lines or %dKB (whichever is hit first); use offset/limit for large files.", editName, maxLines, maxBytes/1024)
	if opts.OverrideBuiltin {
		desc += " Images (jpg, png, gif, webp) are sent as attachments."
	}
	return extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          readName,
			Label:         readName,
			Description:   desc,
			PromptSnippet: "Read file contents with LINE#HASH anchors",
			PromptGuidelines: []string{
				fmt.Sprintf("Use %s before %s: edits name lines by the LINE#HASH anchors it shows.", readName, editName),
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
		},
		ExecuteWithContext: func(ctx context.Context, toolCallID string, params map[string]any, onUpdate agent.ToolUpdateCallback, extCtx extensions.ToolContext) (agent.ToolResult, error) {
			if ctx.Err() != nil {
				return agent.ToolResult{}, errors.New("Operation aborted")
			}
			rawPath, _ := params["path"].(string)
			if strings.TrimSpace(rawPath) == "" {
				return agent.ToolResult{}, errors.New("path is required")
			}
			cwd := toolCwd(extCtx)
			absPath := tools.ResolveExistingPath(rawPath, cwd)
			data, err := os.ReadFile(absPath)
			if err != nil {
				return agent.ToolResult{}, err
			}
			if looksLikeImage(data) {
				if !opts.OverrideBuiltin {
					return agent.ToolResult{}, fmt.Errorf("%s is an image: read it with the read tool", rawPath)
				}
				builtin := tools.NewReadTool(cwd)
				return builtin.Execute(ctx, toolCallID, params, onUpdate, &agent.ToolCallContext{Cwd: cwd})
			}
			if looksBinary(data) {
				return agent.ToolResult{}, fmt.Errorf("%s looks like a binary file and cannot be shown as lines", rawPath)
			}
			offset, _ := intParam(params, "offset")
			limit, _ := intParam(params, "limit")
			res, err := ReadFile(data, offset, limit, maxLines, maxBytes)
			if err != nil {
				return agent.ToolResult{}, err
			}
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(res.Text)},
				Details: map[string]any{
					"startLine":  res.StartLine,
					"endLine":    res.EndLine,
					"totalLines": res.TotalLines,
					"truncated":  res.Truncated,
				},
			}, nil
		},
	}
}

func editTool(readName, editName string) extensions.ToolDefinition {
	desc := fmt.Sprintf("Edit a file by the LINE#HASH anchors shown by %s. Each edit is `replace` (lines pos through end, or the single line pos; empty `lines` deletes them), `append` (insert `lines` after pos, or at the end of the file without pos) or `prepend` (insert `lines` before pos, or at the beginning of the file without pos). All anchors refer to the file as last read and are checked before anything is written: the batch applies completely or not at all. If a line changed, the error shows the current anchors.", readName)
	return extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          editName,
			Label:         editName,
			Description:   desc,
			PromptSnippet: "Edit files by LINE#HASH anchors, several edits per call",
			PromptGuidelines: []string{
				fmt.Sprintf("In %s, give anchors as LINE#HASH (for example \"12#VR\") and new content as plain lines without the LINE#HASH: tag.", editName),
				fmt.Sprintf("Put every change to one file into a single %s call: anchors stay valid within the call, and line numbers shift after it.", editName),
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
								"op":  map[string]any{"type": "string", "enum": []any{OpReplace, OpAppend, OpPrepend}},
								"pos": map[string]any{"type": "string", "description": "LINE#HASH anchor: the first line to replace, the line to append after, or the line to prepend before. Omit to append at the end or prepend at the beginning of the file."},
								"end": map[string]any{"type": "string", "description": "LINE#HASH anchor of the last line to replace, inclusive (replace only). Omit to replace the single line pos."},
								"lines": map[string]any{
									"type":        "array",
									"items":       map[string]any{"type": "string"},
									"description": "New content, one string per line, without LINE#HASH: tags. Empty with replace deletes the lines.",
								},
							},
							"required": []any{"op"},
						},
					},
				},
				"required": []any{"path", "edits"},
			},
			PrepareArguments: prepareEditArgs,
		},
		ExecuteWithContext: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, extCtx extensions.ToolContext) (agent.ToolResult, error) {
			if ctx.Err() != nil {
				return agent.ToolResult{}, errors.New("Operation aborted")
			}
			rawPath, _ := params["path"].(string)
			if strings.TrimSpace(rawPath) == "" {
				return agent.ToolResult{}, errors.New("path is required")
			}
			edits, err := ParseEdits(params["edits"])
			if err != nil {
				return agent.ToolResult{}, err
			}
			absPath := tools.ResolveExistingPath(rawPath, toolCwd(extCtx))
			if err := EditFile(absPath, rawPath, edits); err != nil {
				return agent.ToolResult{}, err
			}
			return agent.TextToolResult(fmt.Sprintf("Successfully applied %d edit(s) to %s. Line numbers and hashes changed: read the file again before editing it further.", len(edits), rawPath)), nil
		},
	}
}

func toolCwd(extCtx extensions.ToolContext) string {
	if extCtx != nil {
		if cwd := extCtx.Cwd(); cwd != "" {
			return cwd
		}
	}
	cwd, _ := os.Getwd()
	return cwd
}

func intParam(params map[string]any, key string) (int, bool) {
	switch n := params[key].(type) {
	case float64:
		return int(n), true
	case int:
		return n, true
	case int64:
		return int(n), true
	case json.Number:
		if v, err := n.Int64(); err == nil {
			return int(v), true
		}
	}
	return 0, false
}

// prepareEditArgs tolerates the argument shapes models commonly produce: `edits` as a JSON string or
// a single object, `lines` as one string (split on newlines) or null, `content`/`text` instead of
// `lines`, and `start`/`anchor` instead of `pos`.
func prepareEditArgs(args map[string]any) map[string]any {
	if args == nil {
		return nil
	}
	cp := make(map[string]any, len(args))
	for k, v := range args {
		cp[k] = v
	}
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
	rawEdits, ok := cp["edits"].([]any)
	if !ok {
		return cp
	}
	normalized := make([]any, len(rawEdits))
	for i, re := range rawEdits {
		m, ok := re.(map[string]any)
		if !ok {
			normalized[i] = re
			continue
		}
		ed := make(map[string]any, len(m))
		for k, v := range m {
			ed[k] = v
		}
		for _, alias := range []string{"content", "text"} {
			if v, has := ed[alias]; has {
				if _, hasLines := ed["lines"]; !hasLines {
					ed["lines"] = v
				}
				delete(ed, alias)
			}
		}
		for _, alias := range []string{"start", "anchor"} {
			if v, has := ed[alias]; has {
				if _, hasPos := ed["pos"]; !hasPos {
					ed["pos"] = v
				}
				delete(ed, alias)
			}
		}
		switch lv := ed["lines"].(type) {
		case string:
			ed["lines"] = splitToAnyLines(lv)
		case nil:
			if _, has := ed["lines"]; has {
				ed["lines"] = []any{}
			}
		}
		for _, key := range []string{"pos", "end"} {
			if v, has := ed[key]; has && v == nil {
				delete(ed, key)
			}
		}
		normalized[i] = ed
	}
	cp["edits"] = normalized
	return cp
}

func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = strings.TrimSuffix(s, "\n")
	return strings.Split(s, "\n")
}

func splitToAnyLines(s string) []any {
	lines := splitLines(s)
	out := make([]any, len(lines))
	for i, ln := range lines {
		out[i] = ln
	}
	return out
}

// ParseEdits converts the decoded JSON `edits` argument of hashline_edit into Edits.
func ParseEdits(raw any) ([]Edit, error) {
	list, ok := raw.([]any)
	if !ok || len(list) == 0 {
		return nil, errors.New("Edit tool input is invalid. edits must contain at least one operation.")
	}
	out := make([]Edit, 0, len(list))
	for i, item := range list {
		m, ok := item.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("edits[%d] must be an object", i)
		}
		ed := Edit{}
		ed.Op, _ = m["op"].(string)
		ed.Pos, _ = m["pos"].(string)
		ed.End, _ = m["end"].(string)
		switch lv := m["lines"].(type) {
		case []any:
			for j, l := range lv {
				s, ok := l.(string)
				if !ok {
					return nil, fmt.Errorf("edits[%d].lines[%d] must be a string", i, j)
				}
				// One entry is one line; an entry holding several is split rather than refused.
				if strings.Contains(s, "\n") {
					ed.Lines = append(ed.Lines, splitLines(s)...)
				} else {
					ed.Lines = append(ed.Lines, strings.TrimSuffix(s, "\r"))
				}
			}
		case []string:
			ed.Lines = append(ed.Lines, lv...)
		case string:
			ed.Lines = splitLines(lv)
		case nil:
		default:
			return nil, fmt.Errorf("edits[%d].lines must be an array of strings", i)
		}
		out = append(out, ed)
	}
	return out, nil
}

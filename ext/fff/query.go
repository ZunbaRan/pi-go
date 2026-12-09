package fff

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// ParsedQuery holds structured file/directory constraints alongside fuzzy/text search tokens
// (port of packages/pi-fff/src/query.ts and crates/fff-query-parser).
type ParsedQuery struct {
	FuzzyParts []string
	Includes   []PathFilter
	Excludes   []PathFilter
	GitFilter  string // e.g. "modified" when query includes `status:modified`
}

// PathFilter represents a single positive or negative path constraint.
type PathFilter struct {
	Raw        string
	Kind       string // "prefix", "segment", "ext", "glob", "exact_or_suffix"
	Value      string
	CompiledRe *regexp.Regexp
}

// NormalizePathConstraint normalizes a caller-supplied `path` constraint relative to cwd.
// Supports literal directory/file paths containing square brackets (e.g. Next.js `src/app/users/[id]`)!
func NormalizePathConstraint(raw string, cwd string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", nil
	}

	cleanCwd := canonicalPathOrClean(cwd)
	if filepath.IsAbs(trimmed) {
		cleanTarget := canonicalPathOrClean(trimmed)
		rel, err := filepath.Rel(cleanCwd, cleanTarget)
		if err != nil {
			return "", fmt.Errorf("Path constraint must be relative to the workspace: %s", raw)
		}
		rel = filepath.ToSlash(rel)
		if rel == "." || rel == "" {
			return "", nil
		}
		if rel == ".." || strings.HasPrefix(rel, "../") {
			return "", fmt.Errorf("Path constraint must be relative to the workspace: %s", raw)
		}
		trimmed = rel
	} else {
		trimmed = filepath.ToSlash(trimmed)
	}

	if trimmed == "." || trimmed == "./" {
		return "", nil
	}
	trimmed = strings.TrimPrefix(trimmed, "./")
	if trimmed == "**" || trimmed == "**/" || trimmed == "**/*" || trimmed == "*" {
		return "", nil
	}

	// If the literal path exists on disk inside cwd (e.g. Next.js `src/app/users/[id]`), treat it as a literal dir/file!
	if cwd != "" {
		diskCand := filepath.Join(cwd, filepath.FromSlash(strings.TrimSuffix(trimmed, "/")))
		if st, err := os.Stat(diskCand); err == nil {
			clean := strings.TrimSuffix(trimmed, "/")
			if st.IsDir() {
				return clean + "/", nil
			}
			return clean, nil
		}
	}

	// Collapse simple trailing recursive directory globs `dir/**` or `dir/**/*` to `dir/`
	for _, suf := range []string{"/**/*", "/**"} {
		if strings.HasSuffix(trimmed, suf) {
			dir := strings.TrimSuffix(trimmed, suf)
			if dir != "" && !hasWildcardGlobMeta(dir) {
				return dir + "/", nil
			}
		}
	}

	if strings.HasPrefix(trimmed, "/") || strings.HasSuffix(trimmed, "/") {
		return trimmed, nil
	}
	if hasGlobMeta(trimmed) {
		return trimmed, nil
	}
	lastSeg := trimmed
	if slash := strings.LastIndexByte(trimmed, '/'); slash >= 0 {
		lastSeg = trimmed[slash+1:]
	}
	if hasFileExtension(lastSeg) {
		return trimmed, nil
	}
	return trimmed + "/", nil
}

// NormalizeExcludes normalizes string or []string exclude specs (stripping optional leading `!`
// so `test/` and `!test/` behave identically without double-negating).
func NormalizeExcludes(raw any, cwd string) []string {
	if raw == nil {
		return nil
	}
	var items []string
	switch v := raw.(type) {
	case string:
		items = splitCommaOrSpace(v)
	case []string:
		for _, s := range v {
			items = append(items, splitCommaOrSpace(s)...)
		}
	case []any:
		for _, elem := range v {
			if s, ok := elem.(string); ok {
				items = append(items, splitCommaOrSpace(s)...)
			}
		}
	}
	var out []string
	for _, item := range items {
		stripped := strings.TrimPrefix(strings.TrimSpace(item), "!")
		if stripped == "" {
			continue
		}
		if norm, err := NormalizePathConstraint(stripped, cwd); err == nil && norm != "" {
			out = append(out, norm)
		} else {
			out = append(out, filepath.ToSlash(stripped))
		}
	}
	return out
}

// RouteExternalPath detects when `pathParam` points outside `cwd` (`~/...`, `/abs/...`, `../...`)
// using canonical symlink-resolved paths so macOS `/var` vs `/private/var` stays inside workspace!
func RouteExternalPath(pathParam, cwd string) (string, string, bool) {
	cand := strings.TrimSpace(pathParam)
	if cand == "" {
		return "", "", false
	}
	if cand == "~" || strings.HasPrefix(cand, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			cand = filepath.Join(home, cand[1:])
		}
	}
	if !filepath.IsAbs(cand) {
		posix := filepath.ToSlash(cand)
		if posix != ".." && !strings.HasPrefix(posix, "../") {
			return "", "", false
		}
		cand = filepath.Join(cwd, cand)
	}
	cand = filepath.Clean(cand)
	canonCwd := canonicalPathOrClean(cwd)
	canonCand := canonicalNearestAncestor(cand)

	rel, err := filepath.Rel(canonCwd, canonCand)
	if err == nil {
		posixRel := filepath.ToSlash(rel)
		if posixRel != ".." && !strings.HasPrefix(posixRel, "../") && !filepath.IsAbs(rel) {
			return "", "", false
		}
	}
	root, suffix := resolveNearestExistingRoot(cand)
	if root == "" {
		return "", "", false
	}
	return root, suffix, true
}

func canonicalPathOrClean(p string) string {
	if p == "" {
		return ""
	}
	cleaned := filepath.Clean(p)
	if eval, err := filepath.EvalSymlinks(cleaned); err == nil {
		return filepath.Clean(eval)
	}
	return cleaned
}

func canonicalNearestAncestor(absPath string) string {
	cur := filepath.Clean(absPath)
	var tail []string
	for {
		if eval, err := filepath.EvalSymlinks(cur); err == nil {
			for i := len(tail) - 1; i >= 0; i-- {
				eval = filepath.Join(eval, tail[i])
			}
			return filepath.Clean(eval)
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return filepath.Clean(absPath)
		}
		tail = append(tail, filepath.Base(cur))
		cur = parent
	}
}

func resolveNearestExistingRoot(absPath string) (string, string) {
	cleaned := filepath.Clean(absPath)
	posix := filepath.ToSlash(cleaned)
	parts := strings.Split(posix, "/")

	boundary := len(parts)
	for i, p := range parts {
		if hasWildcardGlobMeta(p) {
			boundary = i
			break
		}
	}

	for i := boundary; i > 0; i-- {
		cand := strings.Join(parts[:i], "/")
		if cand == "" {
			cand = "/"
		}
		candOS := filepath.FromSlash(cand)
		st, err := os.Stat(candOS)
		if err != nil {
			continue
		}
		if !st.IsDir() {
			parent := filepath.Dir(candOS)
			rem := append([]string{filepath.Base(candOS)}, parts[i:]...)
			return parent, strings.Join(rem, "/")
		}
		return candOS, strings.Join(parts[i:], "/")
	}
	return "", ""
}

// ParseFindQuery combines `path`, `exclude`, and `pattern` into a structured ParsedQuery.
func ParseFindQuery(pathParam, pattern string, excludeRaw any, cwd string) (ParsedQuery, error) {
	var pq ParsedQuery
	if strings.TrimSpace(pathParam) != "" {
		norm, err := NormalizePathConstraint(pathParam, cwd)
		if err != nil {
			return pq, err
		}
		if norm != "" {
			pq.Includes = append(pq.Includes, compilePathFilterWithDiskCheck(norm, cwd))
		}
	}
	for _, ex := range NormalizeExcludes(excludeRaw, cwd) {
		pq.Excludes = append(pq.Excludes, compilePathFilterWithDiskCheck(ex, cwd))
	}

	for _, tok := range strings.Fields(strings.TrimSpace(pattern)) {
		if tok == "" {
			continue
		}
		if strings.HasPrefix(tok, "status:") {
			pq.GitFilter = strings.ToLower(strings.TrimPrefix(tok, "status:"))
			continue
		}
		if strings.HasPrefix(tok, "!") && len(tok) > 1 {
			inner := tok[1:]
			if norm, err := NormalizePathConstraint(inner, cwd); err == nil && norm != "" {
				pq.Excludes = append(pq.Excludes, compilePathFilterWithDiskCheck(norm, cwd))
			} else {
				pq.Excludes = append(pq.Excludes, compilePathFilter(inner))
			}
			continue
		}
		if hasGlobMeta(tok) || (strings.HasPrefix(tok, "/") && strings.HasSuffix(tok, "/") && len(tok) > 2) {
			pq.Includes = append(pq.Includes, compilePathFilterWithDiskCheck(tok, cwd))
			continue
		}
		pq.FuzzyParts = append(pq.FuzzyParts, tok)
	}
	return pq, nil
}

// BuildFileMatcher builds inclusion/exclusion filters for `grep` from `path`, optional `glob`, and `exclude`
// (intersecting `path` AND `glob` when both are supplied!).
func BuildFileMatcher(pathParam, globParam string, excludeRaw any, cwd string) ([]PathFilter, []PathFilter, error) {
	var inc, exc []PathFilter
	if strings.TrimSpace(pathParam) != "" {
		norm, err := NormalizePathConstraint(pathParam, cwd)
		if err != nil {
			return nil, nil, err
		}
		if norm != "" {
			inc = append(inc, compilePathFilterWithDiskCheck(norm, cwd))
		}
	}
	if strings.TrimSpace(globParam) != "" {
		normGlob, err := NormalizePathConstraint(globParam, cwd)
		if err != nil {
			inc = append(inc, compilePathFilter(globParam))
		} else if normGlob != "" {
			inc = append(inc, compilePathFilter(normGlob))
		}
	}
	for _, ex := range NormalizeExcludes(excludeRaw, cwd) {
		exc = append(exc, compilePathFilterWithDiskCheck(ex, cwd))
	}
	return inc, exc, nil
}

// MatchesFilters reports whether a POSIX repo-relative file path satisfies all includes and no excludes.
func MatchesFilters(relPath string, includes, excludes []PathFilter) bool {
	for _, ex := range excludes {
		if ex.Match(relPath) {
			return false
		}
	}
	for _, in := range includes {
		if !in.Match(relPath) {
			return false
		}
	}
	return true
}

func compilePathFilterWithDiskCheck(spec, cwd string) PathFilter {
	spec = filepath.ToSlash(strings.TrimSpace(spec))
	if cwd != "" && strings.Contains(spec, "[") && !hasWildcardGlobMeta(spec) {
		clean := strings.TrimSuffix(spec, "/")
		if st, err := os.Stat(filepath.Join(cwd, filepath.FromSlash(clean))); err == nil {
			if st.IsDir() || strings.HasSuffix(spec, "/") {
				return PathFilter{Raw: spec, Kind: "prefix", Value: clean + "/"}
			}
			return PathFilter{Raw: spec, Kind: "exact_file", Value: strings.ToLower(clean)}
		}
	}
	return compilePathFilter(spec)
}

func compilePathFilter(spec string) PathFilter {
	spec = filepath.ToSlash(strings.TrimSpace(spec))
	if strings.HasPrefix(spec, "/") && strings.HasSuffix(spec, "/") && len(spec) > 2 && !hasGlobMeta(spec) {
		return PathFilter{Raw: spec, Kind: "segment", Value: strings.Trim(spec, "/")}
	}
	if strings.HasPrefix(spec, "*.") && !hasGlobMeta(spec[2:]) && !strings.Contains(spec, "/") {
		return PathFilter{Raw: spec, Kind: "ext", Value: strings.ToLower(spec[1:])}
	}
	// Directory prefix `dir/` takes precedence even if `dir` contains literal `[id]` brackets (no `*`, `?`, `{`)!
	if strings.HasSuffix(spec, "/") && !hasWildcardGlobMeta(spec) {
		clean := strings.TrimPrefix(spec, "/")
		return PathFilter{Raw: spec, Kind: "prefix", Value: clean}
	}
	if hasGlobMeta(spec) {
		return PathFilter{Raw: spec, Kind: "glob", Value: spec, CompiledRe: globToRegexp(spec)}
	}
	if strings.HasSuffix(spec, "/") {
		clean := strings.TrimPrefix(spec, "/")
		return PathFilter{Raw: spec, Kind: "prefix", Value: clean}
	}
	return PathFilter{Raw: spec, Kind: "exact_or_suffix", Value: strings.ToLower(spec)}
}

// Match tests whether relPath (POSIX relative path, e.g. "pkg/ai/registry.go") matches f.
func (f PathFilter) Match(relPath string) bool {
	switch f.Kind {
	case "prefix":
		if strings.HasPrefix(relPath, f.Value) {
			return true
		}
		return strings.Contains(relPath, "/"+f.Value)
	case "exact_file":
		return strings.ToLower(relPath) == f.Value
	case "segment":
		return strings.HasPrefix(relPath, f.Value+"/") || strings.Contains(relPath, "/"+f.Value+"/")
	case "ext":
		return strings.HasSuffix(strings.ToLower(relPath), f.Value)
	case "glob":
		if f.CompiledRe == nil {
			return false
		}
		if f.CompiledRe.MatchString(relPath) {
			return true
		}
		if !strings.Contains(f.Value, "/") {
			base := relPath
			if slash := strings.LastIndexByte(relPath, '/'); slash >= 0 {
				base = relPath[slash+1:]
			}
			return f.CompiledRe.MatchString(base)
		}
		return false
	case "exact_or_suffix":
		low := strings.ToLower(relPath)
		return low == f.Value || strings.HasSuffix(low, "/"+f.Value) || strings.HasPrefix(low, f.Value+"/")
	default:
		return true
	}
}

func globToRegexp(glob string) *regexp.Regexp {
	var sb strings.Builder
	sb.WriteString("(?i)^")
	i := 0
	for i < len(glob) {
		switch glob[i] {
		case '*':
			if i+1 < len(glob) && glob[i+1] == '*' {
				if i+2 < len(glob) && glob[i+2] == '/' {
					sb.WriteString("(?:.*/)?")
					i += 3
					continue
				}
				sb.WriteString(".*")
				i += 2
				continue
			}
			sb.WriteString("[^/]*")
		case '?':
			sb.WriteString("[^/]")
		case '[':
			if end := strings.IndexByte(glob[i+1:], ']'); end >= 0 {
				inner := glob[i+1 : i+1+end]
				if strings.HasPrefix(inner, "!") {
					inner = "^" + inner[1:]
				}
				sb.WriteByte('[')
				sb.WriteString(inner)
				sb.WriteByte(']')
				i += end + 2
				continue
			}
			sb.WriteString(`\[`)
		case '{':
			if end := strings.IndexByte(glob[i:], '}'); end > 1 {
				alts := strings.Split(glob[i+1:i+end], ",")
				var escaped []string
				for _, a := range alts {
					escaped = append(escaped, regexp.QuoteMeta(strings.TrimSpace(a)))
				}
				sb.WriteString("(?:" + strings.Join(escaped, "|") + ")")
				i += end + 1
				continue
			}
			sb.WriteString(`\{`)
		case '.', '+', '^', '$', '(', ')', '|', '\\', ']':
			sb.WriteByte('\\')
			sb.WriteByte(glob[i])
		default:
			sb.WriteByte(glob[i])
		}
		i++
	}
	sb.WriteString("$")
	re, err := regexp.Compile(sb.String())
	if err != nil {
		re, _ = regexp.Compile("(?i)^" + regexp.QuoteMeta(glob) + "$")
	}
	return re
}

func hasGlobMeta(s string) bool {
	return strings.ContainsAny(s, "*?[{")
}

func hasWildcardGlobMeta(s string) bool {
	return strings.ContainsAny(s, "*?{")
}

func hasFileExtension(seg string) bool {
	dot := strings.LastIndexByte(seg, '.')
	if dot <= 0 || dot == len(seg)-1 {
		return false
	}
	ext := seg[dot+1:]
	if len(ext) > 10 {
		return false
	}
	for i := 0; i < len(ext); i++ {
		c := ext[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
			return false
		}
	}
	return true
}

func splitCommaOrSpace(s string) []string {
	var out []string
	for _, chunk := range strings.FieldsFunc(s, func(r rune) bool {
		return r == ',' || r == ' ' || r == '\t' || r == '\n'
	}) {
		if t := strings.TrimSpace(chunk); t != "" {
			out = append(out, t)
		}
	}
	return out
}

// Package fff implements a pure-Go (`CGO_ENABLED=0`) port of FFF (Fast File Finder)
// and `@ff-labs/pi-fff` as a standalone pi-go extension (`ext/fff`), replacing or
// augmenting built-in `find` and `grep` with pre-indexed, git-aware, frecency-ranked,
// typo-tolerant fuzzy file discovery and definition-aware content search.
package fff

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	scoreMatch          = 12
	scoreCaseBonus      = 4
	scoreBoundaryBonus  = 8
	scoreFilenameBonus  = 6
	scoreExactSubBonus  = 24
	scoreExactNameBonus = 48
	scoreGapOpen        = 4
	scoreGapExtend      = 2
	scoreTypoPenalty    = 10
)

// FuzzyScore holds detailed scoring components for a single file or line match.
type FuzzyScore struct {
	BaseScore     int
	FrecencyBoost int
	GitBoost      int
	Total         int
	Exact         bool
}

// WeakScoreThreshold matches pi-fff's query-length-scaled noise threshold (`floor(len * 12 * 0.5)`).
func WeakScoreThreshold(pattern string) int {
	trimmed := strings.TrimSpace(pattern)
	n := utf8.RuneCountInString(trimmed)
	if n == 0 {
		return 0
	}
	return (n * 12 * 50) / 100
}

// MaxAllowedTypos scales allowed character typos/transpositions with needle length (capped at 2),
// matching crates/fff-core/src/grep/fuzzy_grep.rs: 1-2 chars -> 0, 3-5 -> 1, 6+ -> 2.
func MaxAllowedTypos(needleRunes int) int {
	if needleRunes < 3 {
		return 0
	}
	t := needleRunes / 3
	if t > 2 {
		return 2
	}
	return t
}

func hasUppercase(s string) bool {
	for _, r := range s {
		if unicode.IsUpper(r) {
			return true
		}
	}
	return false
}

func isBoundaryPrev(prev, cur rune) bool {
	if prev == '/' || prev == '\\' || prev == '_' || prev == '-' || prev == '.' || prev == ' ' || prev == ':' {
		return true
	}
	return unicode.IsLower(prev) && unicode.IsUpper(cur)
}

// ScorePathFuzzy scores a repository-relative POSIX path against one or more fuzzy query tokens (AND logic).
// Returns (baseScore, exact, matched). Supports 1-2 character typos/transpositions on tokens >= 3 chars.
func ScorePathFuzzy(relPath string, parts []string) (int, bool, bool) {
	if len(parts) == 0 {
		return 0, true, true
	}

	// Filter to non-empty parts; just like fff-core/score.rs, evaluate longer parts first to reject early.
	ordered := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p != "" {
			ordered = append(ordered, p)
		}
	}
	if len(ordered) == 0 {
		return 0, true, true
	}
	if len(ordered) == 2 && len(ordered[1]) > len(ordered[0]) {
		ordered[0], ordered[1] = ordered[1], ordered[0]
	}

	slashIdx := strings.LastIndexByte(relPath, '/')
	baseName := relPath
	if slashIdx >= 0 {
		baseName = relPath[slashIdx+1:]
	}

	totalScore := 0
	allExact := true
	for _, part := range ordered {
		smartCase := hasUppercase(part)
		sc, exact, ok := scoreSingleTokenOnPath(relPath, baseName, slashIdx, part, smartCase)
		if !ok {
			return 0, false, false
		}
		totalScore += sc
		if !exact {
			allExact = false
		}
	}
	return totalScore / len(ordered), allExact, true
}

func scoreSingleTokenOnPath(relPath, baseName string, slashIdx int, needle string, caseSensitive bool) (int, bool, bool) {
	var hayCmp, baseCmp, needleCmp string
	if caseSensitive {
		hayCmp = relPath
		baseCmp = baseName
		needleCmp = needle
	} else {
		hayCmp = strings.ToLower(relPath)
		baseCmp = strings.ToLower(baseName)
		needleCmp = strings.ToLower(needle)
	}

	nRunes := []rune(needle)
	nLen := len(nRunes)
	if nLen == 0 {
		return 0, true, true
	}

	// Fast path 1: Exact filename or exact substring match!
	if idx := strings.Index(baseCmp, needleCmp); idx >= 0 {
		score := nLen * (scoreMatch + scoreFilenameBonus)
		if caseSensitive || strings.Contains(baseName, needle) {
			score += nLen * scoreCaseBonus
		}
		score += scoreExactSubBonus
		if baseCmp == needleCmp || strings.TrimSuffix(baseCmp, extOf(baseCmp)) == needleCmp {
			score += scoreExactNameBonus
		} else if idx == 0 || isBoundaryByte(baseName, idx) {
			score += scoreBoundaryBonus * 2
		}
		// Prefer shorter/shallower paths on ties
		score -= min(12, len(relPath)/16)
		return max(1, score), true, true
	}

	if idx := strings.Index(hayCmp, needleCmp); idx >= 0 {
		score := nLen*scoreMatch + scoreExactSubBonus
		if caseSensitive || strings.Contains(relPath, needle) {
			score += nLen * scoreCaseBonus
		}
		if idx == 0 || isBoundaryByte(relPath, idx) {
			score += scoreBoundaryBonus
		}
		score -= min(12, len(relPath)/16)
		return max(1, score), true, true
	}

	// Fast path 2: Ordered fuzzy subsequence alignment with boundary/filename bonuses
	hRunes := []rune(relPath)
	fnStartRune := 0
	if slashIdx >= 0 {
		fnStartRune = utf8.RuneCountInString(relPath[:slashIdx+1])
	}
	if sc, ok := alignSubsequence(hRunes, nRunes, fnStartRune, caseSensitive); ok {
		return sc, false, true
	}

	// Fast path 3: Typo / transposition tolerant alignment (Damerau-Levenshtein window on filename & segments)
	maxTypos := MaxAllowedTypos(nLen)
	if maxTypos == 0 {
		return 0, false, false
	}
	if sc, ok := scoreTypoTolerantPath(relPath, baseName, needleCmp, nLen, maxTypos); ok {
		return sc, false, true
	}
	return 0, false, false
}

func isBoundaryByte(s string, byteIdx int) bool {
	if byteIdx <= 0 || byteIdx >= len(s) {
		return true
	}
	prev, _ := utf8.DecodeLastRuneInString(s[:byteIdx])
	cur, _ := utf8.DecodeRuneInString(s[byteIdx:])
	return isBoundaryPrev(prev, cur)
}

func extOf(name string) string {
	if dot := strings.LastIndexByte(name, '.'); dot > 0 {
		return name[dot:]
	}
	return ""
}

// alignSubsequence performs Smith-Waterman-style subsequence scoring across hRunes for nRunes.
func alignSubsequence(hRunes, nRunes []rune, fnStart int, caseSensitive bool) (int, bool) {
	hLen := len(hRunes)
	nLen := len(nRunes)
	if nLen > hLen {
		return 0, false
	}

	// Quick subsequence precheck
	ni := 0
	for hi := 0; hi < hLen && ni < nLen; hi++ {
		if runesMatch(hRunes[hi], nRunes[ni], caseSensitive) {
			ni++
		}
	}
	if ni < nLen {
		return 0, false
	}

	// Evaluate best alignment preferring filename matches and boundary starts
	best := -1 << 20
	for start := 0; start <= hLen-nLen; start++ {
		if !runesMatch(hRunes[start], nRunes[0], caseSensitive) {
			continue
		}
		sc, ok := scoreGreedyFrom(hRunes, nRunes, start, fnStart, caseSensitive)
		if ok && sc > best {
			best = sc
		}
	}
	if best <= 0 {
		return 0, false
	}
	return best, true
}

func scoreGreedyFrom(hRunes, nRunes []rune, start, fnStart int, caseSensitive bool) (int, bool) {
	score := 0
	lastHi := -1
	hi := start
	for ni, nr := range nRunes {
		found := -1
		// Prefer immediate contiguous match or boundary match when scanning forward
		firstMatch := -1
		boundaryMatch := -1
		for cur := hi; cur <= len(hRunes)-(len(nRunes)-ni); cur++ {
			if runesMatch(hRunes[cur], nr, caseSensitive) {
				if firstMatch < 0 {
					firstMatch = cur
				}
				if cur == lastHi+1 {
					found = cur
					break
				}
				if cur == 0 || isBoundaryPrev(hRunes[cur-1], hRunes[cur]) {
					boundaryMatch = cur
					break
				}
			}
		}
		if found < 0 {
			if boundaryMatch >= 0 && (boundaryMatch-firstMatch) <= 10 {
				found = boundaryMatch
			} else {
				found = firstMatch
			}
		}
		if found < 0 {
			return 0, false
		}

		charScore := scoreMatch
		if hRunes[found] == nr {
			charScore += scoreCaseBonus
		}
		if found >= fnStart {
			charScore += scoreFilenameBonus
		}
		if found == 0 || isBoundaryPrev(hRunes[found-1], hRunes[found]) {
			charScore += scoreBoundaryBonus
		}
		if lastHi >= 0 {
			gap := found - lastHi - 1
			if gap == 0 {
				charScore += 4 // contiguous run bonus
			} else {
				score -= scoreGapOpen + (gap-1)*scoreGapExtend
			}
		}
		score += charScore
		lastHi = found
		hi = found + 1
	}
	return score, score > 0
}

func runesMatch(a, b rune, caseSensitive bool) bool {
	if a == b {
		return true
	}
	if caseSensitive {
		return false
	}
	return unicode.ToLower(a) == unicode.ToLower(b)
}

// scoreTypoTolerantPath handles 1-2 character typos and adjacent transpositions (e.g. "shcema" -> "schema",
// "regsitry" -> "registry") against path segments and identifiers.
func scoreTypoTolerantPath(relPath, baseName, needleLower string, nLen, maxTypos int) (int, bool) {
	minScore := (nLen * 16 * 50) / 100
	best := 0

	// Check filename without extension and full filename first, then path segments
	candidates := []struct {
		text       string
		isFilename bool
	}{
		{strings.ToLower(strings.TrimSuffix(baseName, extOf(baseName))), true},
		{strings.ToLower(baseName), true},
	}
	for _, seg := range strings.Split(strings.ToLower(relPath), "/") {
		if seg != "" && seg != strings.ToLower(baseName) {
			candidates = append(candidates, struct {
				text       string
				isFilename bool
			}{seg, false})
		}
	}

	nRunes := []rune(needleLower)
	for _, cand := range candidates {
		cRunes := []rune(cand.text)
		if len(cRunes) == 0 {
			continue
		}
		dist := minSubstringDamerauDistance(nRunes, cRunes, maxTypos)
		if dist <= maxTypos {
			sc := nLen*scoreMatch - dist*scoreTypoPenalty
			if cand.isFilename {
				sc += nLen * scoreFilenameBonus
			}
			if sc >= minScore && sc > best {
				best = sc
			}
		}
	}
	return best, best > 0
}

// FuzzyMatchLine performs typo- and delimiter-tolerant fuzzy matching of needle inside a single source line
// (matching crates/fff-core/src/grep/fuzzy_grep.rs). Returns (score, matchStartByte, matchEndByte, matched).
func FuzzyMatchLine(line, needle string, caseSensitive bool) (int, int, int, bool) {
	nRunes := []rune(needle)
	nLen := len(nRunes)
	if nLen == 0 || len(line) == 0 {
		return 0, 0, 0, false
	}

	maxTypos := MaxAllowedTypos(nLen)
	minScore := (nLen * 16 * 55) / 100

	// Extract identifier/word tokens + sliding windows from the line for fast, low-noise fuzzy identifier matching
	bestScore := 0
	bestStart, bestEnd := 0, 0

	var needleCmp []rune
	if caseSensitive {
		needleCmp = nRunes
	} else {
		needleCmp = []rune(strings.ToLower(needle))
	}

	// Tokenize line into identifier words (preserving `_` splits AND joined compound identifiers)
	type span struct {
		start int
		end   int
		text  string
	}
	var spans []span
	inWord := false
	wStart := 0
	for idx, r := range line {
		isW := unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-'
		if isW && !inWord {
			inWord = true
			wStart = idx
		} else if !isW && inWord {
			inWord = false
			spans = append(spans, span{wStart, idx, line[wStart:idx]})
		}
	}
	if inWord {
		spans = append(spans, span{wStart, len(line), line[wStart:]})
	}

	for _, sp := range spans {
		cmpText := sp.text
		if !caseSensitive {
			cmpText = strings.ToLower(cmpText)
		}
		// Strip delimiters `_` and `-` as well so `flvencodepicture` matches `ff_flv_encode_picture`
		stripped := strings.NewReplacer("_", "", "-", "").Replace(cmpText)
		for _, target := range []string{cmpText, stripped} {
			tRunes := []rune(target)
			if len(tRunes) < max(1, nLen-maxTypos) {
				continue
			}
			// Limit window length so distant unrelated characters don't match
			if len(tRunes) > nLen*3+4 {
				continue
			}
			dist := minSubstringDamerauDistance(needleCmp, tRunes, maxTypos)
			if dist <= maxTypos {
				sc := nLen*16 - dist*scoreTypoPenalty
				if len(tRunes) == nLen && dist <= 1 {
					sc += 12
				}
				if sc >= minScore && sc > bestScore {
					bestScore = sc
					bestStart = sp.start
					bestEnd = sp.end
				}
			}
		}
	}

	return bestScore, bestStart, bestEnd, bestScore >= minScore
}

// minSubstringDamerauDistance computes the minimum optimal string alignment (OSA / Damerau-Levenshtein)
// distance between needle and ANY contiguous substring of haystack, early-exiting above maxDist.
// An adjacent transposition (e.g. "shcema" <-> "schema") costs 1 edit, matching fff-core!
func minSubstringDamerauDistance(needle, haystack []rune, maxDist int) int {
	m := len(needle)
	n := len(haystack)
	if m == 0 {
		return 0
	}
	if n == 0 {
		return m
	}

	// Standard Sellers / Myers semi-global OSA DP where starting anywhere in haystack has cost 0.
	prev2 := make([]int, n+1)
	prev1 := make([]int, n+1)
	curr := make([]int, n+1)

	for i := 1; i <= m; i++ {
		curr[0] = i
		rowMin := curr[0]
		for j := 1; j <= n; j++ {
			cost := 0
			if needle[i-1] != haystack[j-1] {
				cost = 1
			}
			del := prev1[j] + 1
			ins := curr[j-1] + 1
			sub := prev1[j-1] + cost
			val := min(del, min(ins, sub))
			if i > 1 && j > 1 && needle[i-1] == haystack[j-2] && needle[i-2] == haystack[j-1] {
				val = min(val, prev2[j-2]+1)
			}
			curr[j] = val
			if val < rowMin {
				rowMin = val
			}
		}
		if rowMin > maxDist {
			return maxDist + 1
		}
		copy(prev2, prev1)
		copy(prev1, curr)
	}

	best := m + 1
	for j := 1; j <= n; j++ {
		if prev1[j] < best {
			best = prev1[j]
		}
	}
	return best
}

// ---------------------------------------------------------------------------
// Code Definition & Import Line Classification (port of fff-core/grep/classify.rs + Go enhancements)
// ---------------------------------------------------------------------------

var defModifiers = []string{
	"pub", "export", "default", "async", "abstract",
	"unsafe", "static", "protected", "private", "public",
}

var defKeywords = []string{
	"struct", "fn", "enum", "trait", "impl", "class",
	"interface", "function", "def", "func", "type",
	"module", "object", "const", "var",
}

// IsDefinitionLine reports whether line looks like a code declaration/definition
// (e.g. `func`, `type`, `struct`, `class`, `interface`, `fn`, `def`, `export function`, etc.).
func IsDefinitionLine(line string) bool {
	s := strings.TrimLeft(line, " \t")
	if s == "" || strings.HasPrefix(s, "//") || strings.HasPrefix(s, "#") || strings.HasPrefix(s, "*") || strings.HasPrefix(s, "/*") {
		return false
	}
	s = skipDefModifiers(s)
	for _, kw := range defKeywords {
		if strings.HasPrefix(s, kw) {
			if len(s) == len(kw) || !isIdentByte(s[len(kw)]) {
				return true
			}
		}
	}
	return false
}

func skipDefModifiers(s string) string {
	for {
		if strings.HasPrefix(s, "pub(") {
			if end := strings.IndexByte(s, ')'); end >= 0 {
				s = strings.TrimLeft(s[end+1:], " \t")
				continue
			}
		}
		matched := false
		for _, mod := range defModifiers {
			if strings.HasPrefix(s, mod) && len(s) > len(mod) && (s[len(mod)] == ' ' || s[len(mod)] == '\t') {
				s = strings.TrimLeft(s[len(mod):], " \t")
				matched = true
				break
			}
		}
		if !matched {
			return s
		}
	}
}

// IsImportLine detects low-signal import/use/require/#include statements.
func IsImportLine(line string) bool {
	s := strings.TrimLeft(line, " \t")
	if strings.HasPrefix(s, "import ") || strings.HasPrefix(s, "import\t") || strings.HasPrefix(s, "import (") || strings.HasPrefix(s, "import \"") {
		return true
	}
	if strings.HasPrefix(s, "use ") || strings.HasPrefix(s, "use\t") {
		return true
	}
	if strings.HasPrefix(s, "from ") && (strings.Contains(s, " import ") || strings.Contains(s, "'") || strings.Contains(s, `"`)) {
		return true
	}
	if strings.HasPrefix(s, "require(") || strings.HasPrefix(s, "require (") {
		return true
	}
	if strings.HasPrefix(s, "#") {
		rest := strings.TrimLeft(s[1:], " \t")
		if strings.HasPrefix(rest, "include ") || strings.HasPrefix(rest, "include\t") || strings.HasPrefix(rest, "include<") || strings.HasPrefix(rest, "include\"") {
			return true
		}
	}
	return false
}

// DeclaresSymbolAt checks whether the match byte range [start, end) on a definition line is the
// declared identifier itself (rather than a parameter/return type), including Go method receivers
// `func (r *Receiver) MethodName(...)`!
func DeclaresSymbolAt(line string, start, end int) bool {
	if start < 0 || start >= end || end > len(line) {
		return false
	}
	if start > 0 && isIdentByte(line[start-1]) {
		return false
	}
	if end < len(line) && isIdentByte(line[end]) {
		return false
	}

	prefix := line[:start]
	trimmed := strings.TrimLeft(prefix, " \t")
	leadWS := len(prefix) - len(trimmed)

	// Special case for Go method receiver: `func (r *Type) MethodName`
	if strings.HasPrefix(trimmed, "func") && len(trimmed) > 4 && (trimmed[4] == ' ' || trimmed[4] == '\t' || trimmed[4] == '(') {
		afterFunc := strings.TrimLeft(trimmed[4:], " \t")
		if strings.HasPrefix(afterFunc, "(") {
			if closeIdx := strings.IndexByte(afterFunc, ')'); closeIdx >= 0 {
				// Find where afterFunc[closeIdx+1:] sits in line
				funcPos := leadWS
				afterFuncPos := len(line[:start]) - len(afterFunc)
				_ = funcPos
				receiverEndInLine := afterFuncPos + closeIdx + 1
				if start >= receiverEndInLine {
					between := line[receiverEndInLine:start]
					return strings.Trim(between, " \t") == ""
				}
			}
		}
	}

	for i := 0; i < start; i++ {
		b := line[i]
		if b == '(' || b == '<' || b == '=' {
			return false
		}
		if b == ':' {
			prevColon := i > 0 && line[i-1] == ':'
			nextColon := i+1 < len(line) && line[i+1] == ':'
			if !prevColon && !nextColon {
				return false
			}
		}
	}
	return true
}

func isIdentByte(b byte) bool {
	return b == '_' || (b >= '0' && b <= '9') || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

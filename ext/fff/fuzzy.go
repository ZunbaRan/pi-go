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

// WeakScoreThreshold matches pi-fff's query-length-scaled noise threshold (`floor(len * 12 * 0.5)`)
// for a single token, or the average per-token threshold for multi-word queries (matching ScorePathFuzzy's mean).
func WeakScoreThreshold(pattern string) int {
	parts := strings.Fields(strings.TrimSpace(pattern))
	if len(parts) == 0 {
		return 0
	}
	sum := 0
	for _, p := range parts {
		sum += (utf8.RuneCountInString(p) * 12 * 50) / 100
	}
	return sum / len(parts)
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

// findAllFoldRanges finds up to maxHits non-overlapping occurrences of needle in hay,
// returning exact byte index pairs [startByte, endByte] in the ORIGINAL hay string even when
// Unicode case folding changes UTF-8 byte lengths (e.g. 'İ' 2B -> 'i' 1B, 'ẞ' 3B -> 'ß' 2B).
func findAllFoldRanges(hay, needle string, caseSensitive bool, maxHits int) [][2]int {
	if needle == "" || hay == "" || maxHits <= 0 {
		return nil
	}
	if caseSensitive {
		var out [][2]int
		offset := 0
		for len(out) < maxHits {
			idx := strings.Index(hay[offset:], needle)
			if idx < 0 {
				break
			}
			s := offset + idx
			e := s + len(needle)
			out = append(out, [2]int{s, e})
			offset = e
		}
		return out
	}

	// Fast ASCII-only path when hay and needle are pure ASCII (byte offsets are 1:1 invariant!)
	if isPureASCII(hay) && isPureASCII(needle) {
		hayLow := strings.ToLower(hay)
		patLow := strings.ToLower(needle)
		var out [][2]int
		offset := 0
		for len(out) < maxHits {
			idx := strings.Index(hayLow[offset:], patLow)
			if idx < 0 {
				break
			}
			s := offset + idx
			e := s + len(patLow)
			out = append(out, [2]int{s, e})
			offset = e
		}
		return out
	}

	// Unicode rune-accurate folding preserving original hay byte offsets
	nRunes := []rune(needle)
	nLen := len(nRunes)
	type runePos struct {
		r     rune
		start int
		end   int
	}
	hRunes := make([]runePos, 0, len(hay))
	for i := 0; i < len(hay); {
		r, sz := utf8.DecodeRuneInString(hay[i:])
		hRunes = append(hRunes, runePos{r: r, start: i, end: i + sz})
		i += sz
	}

	var out [][2]int
	for i := 0; i <= len(hRunes)-nLen && len(out) < maxHits; {
		matched := true
		for j := 0; j < nLen; j++ {
			if !runesEqualFold(hRunes[i+j].r, nRunes[j]) {
				matched = false
				break
			}
		}
		if matched {
			out = append(out, [2]int{hRunes[i].start, hRunes[i+nLen-1].end})
			i += nLen
		} else {
			i++
		}
	}
	return out
}

func isPureASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			return false
		}
	}
	return true
}

func runesEqualFold(a, b rune) bool {
	if a == b {
		return true
	}
	if unicode.ToLower(a) == unicode.ToLower(b) {
		return true
	}
	return strings.EqualFold(string(a), string(b))
}

// ScorePathFuzzy scores a repository-relative POSIX path against one or more fuzzy query tokens (AND logic).
// Returns (baseScore, exact, matched). Supports 1-2 character typos/transpositions on tokens >= 3 chars.
func ScorePathFuzzy(relPath string, parts []string) (int, bool, bool) {
	if len(parts) == 0 {
		return 0, true, true
	}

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
	nRunes := []rune(needle)
	nLen := len(nRunes)
	if nLen == 0 {
		return 0, true, true
	}

	// Fast path 1: Exact filename or exact substring match (using rune-safe original byte offsets!)
	if hits := findAllFoldRanges(baseName, needle, caseSensitive, 1); len(hits) > 0 {
		idx := hits[0][0]
		score := nLen * (scoreMatch + scoreFilenameBonus)
		if caseSensitive || strings.Contains(baseName, needle) {
			score += nLen * scoreCaseBonus
		}
		score += scoreExactSubBonus
		baseNoExt := strings.TrimSuffix(baseName, extOf(baseName))
		if strings.EqualFold(baseName, needle) || strings.EqualFold(baseNoExt, needle) {
			score += scoreExactNameBonus
		} else if idx == 0 || isBoundaryByte(baseName, idx) {
			score += scoreBoundaryBonus * 2
		}
		score -= min(12, len(relPath)/16)
		return max(1, score), true, true
	}

	if hits := findAllFoldRanges(relPath, needle, caseSensitive, 1); len(hits) > 0 {
		idx := hits[0][0]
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
	if sc, ok := scoreTypoTolerantPath(relPath, baseName, strings.ToLower(needle), nLen, maxTypos); ok {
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

func alignSubsequence(hRunes, nRunes []rune, fnStart int, caseSensitive bool) (int, bool) {
	hLen := len(hRunes)
	nLen := len(nRunes)
	if nLen > hLen {
		return 0, false
	}

	ni := 0
	for hi := 0; hi < hLen && ni < nLen; hi++ {
		if runesMatch(hRunes[hi], nRunes[ni], caseSensitive) {
			ni++
		}
	}
	if ni < nLen {
		return 0, false
	}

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
				charScore += 4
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
	return runesEqualFold(a, b)
}

func scoreTypoTolerantPath(relPath, baseName, needleLower string, nLen, maxTypos int) (int, bool) {
	minScore := (nLen * 16 * 50) / 100
	best := 0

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
// (matching crates/fff-core/src/grep/fuzzy_grep.rs, including spaceless CJK sentences and long compound identifiers).
func FuzzyMatchLine(line, needle string, caseSensitive bool) (int, int, int, bool) {
	nRunes := []rune(needle)
	nLen := len(nRunes)
	if nLen == 0 || len(line) == 0 {
		return 0, 0, 0, false
	}

	maxTypos := MaxAllowedTypos(nLen)
	minScore := (nLen * 16 * 55) / 100
	bestScore := 0
	bestStart, bestEnd := 0, 0

	var needleCmp []rune
	if caseSensitive {
		needleCmp = nRunes
	} else {
		needleCmp = []rune(strings.ToLower(needle))
	}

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
		stripped := strings.NewReplacer("_", "", "-", "").Replace(cmpText)
		for _, target := range []string{cmpText, stripped} {
			tRunes := []rune(target)
			if len(tRunes) < max(1, nLen-maxTypos) {
				continue
			}
			// Semi-global Sellers/Myers DP handles arbitrary substring alignment within spans up to 1024 runes
			// (covering spaceless CJK paragraphs and 50+ char camelCase identifiers cleanly!).
			if len(tRunes) > 1024 {
				tRunes = tRunes[:1024]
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

func minSubstringDamerauDistance(needle, haystack []rune, maxDist int) int {
	m := len(needle)
	n := len(haystack)
	if m == 0 {
		return 0
	}
	if n == 0 {
		return m
	}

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
// Code Definition & Import Line Classification
// ---------------------------------------------------------------------------

var defModifiers = []string{
	"pub", "export", "default", "async", "abstract",
	"unsafe", "static", "protected", "private", "public",
	"declare", "readonly", "final", "override", "virtual", "inline", "const",
}

var defKeywords = []string{
	"struct", "fn", "enum", "trait", "impl", "class",
	"interface", "function", "def", "func", "type",
	"module", "object", "const", "var", "namespace",
}

// IsDefinitionLine reports whether line looks like a code declaration/definition.
func IsDefinitionLine(line string) bool {
	s := stripLeadingCommentsAndWS(line)
	if s == "" {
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

// IsGoBlockEntryDefinition reports whether a line inside a Go `type ( ... )`, `const ( ... )`,
// or `var ( ... )` parenthesized block declares an identifier.
func IsGoBlockEntryDefinition(line string) bool {
	s := stripLeadingCommentsAndWS(line)
	if s == "" || strings.HasPrefix(s, ")") {
		return false
	}
	r, _ := utf8.DecodeRuneInString(s)
	return r == '_' || unicode.IsLetter(r)
}

func stripLeadingCommentsAndWS(s string) string {
	for {
		s = strings.TrimLeft(s, " \t")
		if strings.HasPrefix(s, "/*") {
			if end := strings.Index(s, "*/"); end >= 0 {
				s = s[end+2:]
				continue
			}
			return ""
		}
		break
	}
	if strings.HasPrefix(s, "//") || strings.HasPrefix(s, "#") || strings.HasPrefix(s, "*") {
		return ""
	}
	return s
}

func skipDefModifiers(s string) string {
	for {
		s = stripLeadingCommentsAndWS(s)
		if strings.HasPrefix(s, "pub(") {
			if end := strings.IndexByte(s, ')'); end >= 0 {
				s = strings.TrimLeft(s[end+1:], " \t")
				continue
			}
		}
		// Rust `extern "C" fn` / C++ `extern "C"`
		if strings.HasPrefix(s, "extern") && (len(s) == 6 || s[6] == ' ' || s[6] == '\t' || s[6] == '"') {
			rest := strings.TrimLeft(s[6:], " \t")
			if strings.HasPrefix(rest, `"`) {
				if qEnd := strings.IndexByte(rest[1:], '"'); qEnd >= 0 {
					s = strings.TrimLeft(rest[qEnd+2:], " \t")
					continue
				}
			} else {
				s = rest
				continue
			}
		}
		matched := false
		for _, mod := range defModifiers {
			if strings.HasPrefix(s, mod) && len(s) > len(mod) && (s[len(mod)] == ' ' || s[len(mod)] == '\t') {
				after := strings.TrimLeft(s[len(mod):], " \t")
				// Keep `const` as definition keyword unless followed by `fn` / `function` / `class` / `enum` (`const fn` / `export const enum`)
				if mod == "const" {
					isConstModifier := false
					for _, nextKW := range []string{"fn", "function", "enum", "class"} {
						if strings.HasPrefix(after, nextKW) && (len(after) == len(nextKW) || !isIdentByte(after[len(nextKW)])) {
							isConstModifier = true
							break
						}
					}
					if !isConstModifier {
						continue
					}
				}
				s = after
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

// IsIdentifierQuery reports whether pattern consists solely of identifier/symbol characters
// (Unicode letters, digits, '_', '-'), indicating the caller is looking up a named symbol rather than a structural regex.
func IsIdentifierQuery(pattern string) bool {
	if pattern == "" {
		return false
	}
	for _, r := range pattern {
		if !(unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-') {
			return false
		}
	}
	return true
}

// MatchesDeclaredSymbolWithBlock reports whether a match span [start, end) on a definition line
// overlaps the declared identifier (or target type in Rust `impl Trait for Type` / LHS of destructuring),
// rejecting incidental calls inside one-line function bodies (`func f() { OtherCall() }`) or RHS expressions.
func MatchesDeclaredSymbolWithBlock(line string, start, end int, inGoBlock bool) bool {
	if start < 0 || start >= end || end > len(line) {
		return false
	}
	declStart, ok := findDeclaredIdentSpan(line, inGoBlock)
	if !ok {
		// Fallback for destructured declarations (`const { Foo } = rhs()`): must appear on LHS of `=`
		if eq := strings.IndexByte(line, '='); eq >= 0 && start > eq {
			return false
		}
		return true
	}
	declEnd := declStart
	for declEnd < len(line) {
		r, w := utf8.DecodeRuneInString(line[declEnd:])
		if !isIdentRune(r) {
			break
		}
		declEnd += w
	}
	if start < declEnd && end > declStart {
		return true
	}
	// Rust `impl Trait for MyStruct`: allow `MyStruct` right after `for` before `{`
	prefix := strings.TrimSpace(line[:start])
	if strings.HasSuffix(prefix, "for") && strings.Contains(prefix, "impl") && !strings.Contains(prefix, "{") {
		return true
	}
	return false
}

// DeclaresSymbolAt checks whether the match byte range [start, end) on a definition line is the
// PRIMARY declared identifier itself — accurately handling Go method receivers (`func (f *Foo) Foo()`),
// Go grouped `type/const/var (...)` lines, inline block comments (`func /* ... */ Name()`), while
// rejecting base classes / interfaces / underlying types (`class A extends Base`, `type A Base`).
func DeclaresSymbolAt(line string, start, end int) bool {
	return DeclaresSymbolAtWithBlock(line, start, end, false)
}

// DeclaresSymbolAtWithBlock extends DeclaresSymbolAt with awareness of Go `type/const/var (...)` blocks.
func DeclaresSymbolAtWithBlock(line string, start, end int, inGoBlock bool) bool {
	if start < 0 || start >= end || end > len(line) {
		return false
	}
	prevRune, hasPrev := lastRuneBefore(line, start)
	if hasPrev && isIdentRune(prevRune) {
		return false
	}
	nextRune, hasNext := firstRuneAt(line, end)
	if hasNext && isIdentRune(nextRune) {
		return false
	}

	declStart, ok := findDeclaredIdentSpan(line, inGoBlock)
	if !ok {
		return false
	}
	return declStart == start
}

// findDeclaredIdentSpan locates the byte start offset of the primary declared identifier on line.
func findDeclaredIdentSpan(line string, inGoBlock bool) (int, bool) {
	pos := advanceWSAndBlockComments(line, 0)
	if pos >= len(line) {
		return 0, false
	}

	if inGoBlock {
		// Inside `type ( Foo struct{} )` or `const ( Limit = 50 )`: first identifier on line is the declared symbol!
		if r, _ := utf8.DecodeRuneInString(line[pos:]); r == '_' || unicode.IsLetter(r) {
			return pos, true
		}
		return 0, false
	}

	// Skip modifiers (`pub`, `pub(crate)`, `export`, `default`, `async`, `declare`, `extern "C"`, etc.)
	for pos < len(line) {
		pos = advanceWSAndBlockComments(line, pos)
		if strings.HasPrefix(line[pos:], "pub(") {
			if closeIdx := strings.IndexByte(line[pos:], ')'); closeIdx >= 0 {
				pos += closeIdx + 1
				continue
			}
		}
		if strings.HasPrefix(line[pos:], "extern") && (pos+6 == len(line) || !isIdentByte(line[pos+6])) {
			p2 := advanceWSAndBlockComments(line, pos+6)
			if p2 < len(line) && line[p2] == '"' {
				if qEnd := strings.IndexByte(line[p2+1:], '"'); qEnd >= 0 {
					pos = p2 + qEnd + 2
					continue
				}
			}
			pos = p2
			continue
		}
		matchedMod := false
		for _, mod := range defModifiers {
			if strings.HasPrefix(line[pos:], mod) && pos+len(mod) < len(line) && (line[pos+len(mod)] == ' ' || line[pos+len(mod)] == '\t') {
				afterPos := advanceWSAndBlockComments(line, pos+len(mod))
				if mod == "const" {
					isConstMod := false
					for _, nk := range []string{"fn", "function", "enum", "class"} {
						if strings.HasPrefix(line[afterPos:], nk) && (afterPos+len(nk) == len(line) || !isIdentByte(line[afterPos+len(nk)])) {
							isConstMod = true
							break
						}
					}
					if !isConstMod {
						continue
					}
				}
				pos = afterPos
				matchedMod = true
				break
			}
		}
		if !matchedMod {
			break
		}
	}

	// Consume the definition keyword (`func`, `type`, `class`, `fn`, `impl`, etc.)
	matchedKW := ""
	for _, kw := range defKeywords {
		if strings.HasPrefix(line[pos:], kw) && (pos+len(kw) == len(line) || !isIdentByte(line[pos+len(kw)])) {
			matchedKW = kw
			pos += len(kw)
			break
		}
	}
	if matchedKW == "" {
		return 0, false
	}

	pos = advanceWSAndBlockComments(line, pos)
	if pos >= len(line) {
		return 0, false
	}

	// Go receiver method: `func (r *Receiver[T]) MethodName(...)`
	if matchedKW == "func" && line[pos] == '(' {
		depth := 0
		for pos < len(line) {
			if line[pos] == '(' {
				depth++
			} else if line[pos] == ')' {
				depth--
				if depth == 0 {
					pos++
					break
				}
			}
			pos++
		}
		pos = advanceWSAndBlockComments(line, pos)
	}

	// Rust `impl<T> Trait for Type` or `impl<T> Type`: skip generic `<...>` parameter list right after `impl`
	if matchedKW == "impl" && pos < len(line) && line[pos] == '<' {
		depth := 0
		for pos < len(line) {
			if line[pos] == '<' {
				depth++
			} else if line[pos] == '>' {
				depth--
				if depth == 0 {
					pos++
					break
				}
			}
			pos++
		}
		pos = advanceWSAndBlockComments(line, pos)
	}

	// TS `function* gen()` generator star
	if (matchedKW == "function" || matchedKW == "fn") && pos < len(line) && line[pos] == '*' {
		pos = advanceWSAndBlockComments(line, pos+1)
	}

	if pos >= len(line) {
		return 0, false
	}
	r, _ := utf8.DecodeRuneInString(line[pos:])
	if r == '_' || unicode.IsLetter(r) {
		return pos, true
	}
	return 0, false
}

func advanceWSAndBlockComments(s string, pos int) int {
	for pos < len(s) {
		for pos < len(s) && (s[pos] == ' ' || s[pos] == '\t') {
			pos++
		}
		if pos+1 < len(s) && s[pos] == '/' && s[pos+1] == '*' {
			if end := strings.Index(s[pos+2:], "*/"); end >= 0 {
				pos += 2 + end + 2
				continue
			}
			return len(s)
		}
		break
	}
	return pos
}

func lastRuneBefore(s string, idx int) (rune, bool) {
	if idx <= 0 {
		return 0, false
	}
	r, _ := utf8.DecodeLastRuneInString(s[:idx])
	return r, true
}

func firstRuneAt(s string, idx int) (rune, bool) {
	if idx >= len(s) {
		return 0, false
	}
	r, _ := utf8.DecodeRuneInString(s[idx:])
	return r, true
}

func isIdentRune(r rune) bool {
	return r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r)
}

func isIdentByte(b byte) bool {
	return b == '_' || (b >= '0' && b <= '9') || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

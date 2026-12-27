package tools

import (
	"errors"
	"os"
	"regexp"
	"strings"
	"sync"
	"unicode/utf8"
)

const narrowNoBreakSpace = "\u202F"

var (
	amPmSuffixRe = regexp.MustCompile(` (AM|PM)\.`)

	// unicodeSpaceReplacer flattens the Unicode space characters Pi treats as "spaces in a path"
	// (U+00A0, U+2000..U+200A, U+202F, U+205F, U+3000) to ASCII spaces. It is used only to build
	// fallback spellings for a path that names nothing as written.
	unicodeSpaceReplacer = strings.NewReplacer(
		"\u00A0", " ",
		"\u2000", " ", "\u2001", " ", "\u2002", " ", "\u2003", " ", "\u2004", " ", "\u2005", " ",
		"\u2006", " ", "\u2007", " ", "\u2008", " ", "\u2009", " ", "\u200A", " ",
		"\u202F", " ", "\u205F", " ", "\u3000", " ",
	)

	nfdTableOnce sync.Once
	nfdTable     map[rune]string
)

func loadNFDTable() map[rune]string {
	nfdTableOnce.Do(func() {
		tbl := make(map[rune]string, 2100)
		for _, rec := range strings.Split(nfdDecompositionData, "\n") {
			if rec == "" {
				continue
			}
			r, size := utf8.DecodeRuneInString(rec)
			tbl[r] = rec[size:]
		}
		nfdTable = tbl
	})
	return nfdTable
}

const (
	hangulSBase  = 0xAC00
	hangulLBase  = 0x1100
	hangulVBase  = 0x1161
	hangulTBase  = 0x11A7
	hangulTCount = 28
	hangulNCount = 588 // VCount (21) * TCount (28)
	hangulSCount = 11172
)

// toNFD returns s with every precomposed rune replaced by its full canonical decomposition
// (the spelling macOS stores for file names created through HFS+/Finder APIs). Combining marks
// that are already loose in s are kept in the order given.
func toNFD(s string) string {
	ascii := true
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			ascii = false
			break
		}
	}
	if ascii {
		return s
	}
	tbl := loadNFDTable()
	var b strings.Builder
	b.Grow(len(s) + 8)
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case r == utf8.RuneError && size == 1:
			b.WriteByte(s[i])
		case r >= hangulSBase && r < hangulSBase+hangulSCount:
			idx := r - hangulSBase
			b.WriteRune(hangulLBase + idx/hangulNCount)
			b.WriteRune(hangulVBase + (idx%hangulNCount)/hangulTCount)
			if t := idx % hangulTCount; t != 0 {
				b.WriteRune(hangulTBase + t)
			}
		default:
			if dec, ok := tbl[r]; ok {
				b.WriteString(dec)
			} else {
				b.WriteString(s[i : i+size])
			}
		}
		i += size
	}
	return b.String()
}

// macOSPathVariants returns the alternative spellings macOS may have stored for p, in Pi's order:
// U+202F before AM/PM (screenshot names), NFD, a curly apostrophe, and NFD with a curly apostrophe.
func macOSPathVariants(p string) []string {
	nfd := toNFD(p)
	return []string{
		amPmSuffixRe.ReplaceAllString(p, narrowNoBreakSpace+"$1."),
		nfd,
		strings.ReplaceAll(p, "'", "\u2019"),
		strings.ReplaceAll(nfd, "'", "\u2019"),
	}
}

// pathSpellingVariants lists the fallback spellings tried for a path that names nothing as written:
// its macOS variants first, then the path with Unicode spaces flattened to plain ones and that
// spelling's macOS variants. p itself is never included.
func pathSpellingVariants(p string) []string {
	seen := map[string]bool{p: true}
	var out []string
	add := func(vs ...string) {
		for _, v := range vs {
			if !seen[v] {
				seen[v] = true
				out = append(out, v)
			}
		}
	}
	add(macOSPathVariants(p)...)
	plain := unicodeSpaceReplacer.Replace(p)
	add(plain)
	add(macOSPathVariants(plain)...)
	return out
}

// ResolveExistingPath resolves p against cwd for tools that open an existing entry (read, edit, ls,
// find, grep). The path as written always wins: it is returned whenever it names anything (a file,
// a folder, a dangling link) or fails for any reason other than not existing. Only when it names
// nothing are the macOS spellings of p tried (U+202F before AM/PM, NFD, a curly apostrophe), then p
// with plain spaces and its variants. Only the spelling of p varies, never cwd. When no spelling
// names an entry the exact resolution is returned, so errors report the path as given.
func ResolveExistingPath(p, cwd string) string {
	exact := ResolvePath(p, cwd)
	if _, err := os.Lstat(exact); err == nil || !errors.Is(err, os.ErrNotExist) {
		return exact
	}
	for _, v := range pathSpellingVariants(p) {
		cand := ResolvePath(v, cwd)
		if cand == exact {
			continue
		}
		if _, err := os.Lstat(cand); err == nil {
			return cand
		}
	}
	return exact
}

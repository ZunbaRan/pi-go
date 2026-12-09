package fff

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	DefaultMaxIndexedFiles   = 200_000
	DefaultMaxGrepFileBytes  = 4 * 1024 * 1024 // 4 MiB
	DefaultMaxMatchesPerFile = 200
	HotFrecencyThreshold     = 25
	WarmFrecencyThreshold    = 20
	GitDirtyScoreBoost       = 35
)

var ignoredDirNames = map[string]bool{
	".git":         true,
	"node_modules": true,
	"__pycache__":  true,
	"venv":         true,
	".venv":        true,
	".npm":         true,
	".pub-cache":   true,
	".next":        true,
	".nuxt":        true,
	".svelte-kit":  true,
	".turbo":       true,
}

var ignoredPathSubstrings = []string{
	"target/debug",
	"target/release",
	"target/rust-analyzer",
	"target/criterion",
	"go/pkg/mod",
	".cargo/registry",
	".rustup/toolchains",
	".gradle/caches",
	".m2/repository",
	".npm/_cacache",
	".local/state",
	"Library/Application Support",
	"Library/Caches",
	"Library/Containers",
	"Library/Group Containers",
	"Library/pnpm",
	"Library/Metadata",
	"Library/Developer/CoreSimulator",
	"Library/Android",
	"Library/Logs",
	"Library/Preferences",
	"AppData/Local",
	"AppData/Roaming",
}

// IndexedFile represents a single workspace file in the FFF in-memory index.
type IndexedFile struct {
	RelPath       string
	BaseName      string
	Size          int64
	ModTimeUnixMs int64
	GitStatus     string // "", "modified", "staged", "untracked", "added"
	FrecencyScore int
}

// FileAnnotation returns at most ONE human-scannable tag (`[modified in git]`,
// `[VERY often touched file]`, or `[often touched file]`), matching pi-fff `fffFileAnnotation`.
func FileAnnotation(gitStatus string, frecency int) string {
	if gitStatus != "" && gitStatus != "clean" && gitStatus != "unknown" {
		return "  [" + gitStatus + " in git]"
	}
	if frecency >= HotFrecencyThreshold {
		return "  [VERY often touched file]"
	}
	if frecency >= WarmFrecencyThreshold {
		return "  [often touched file]"
	}
	return ""
}

// FrecencyStore tracks file access frequency and recency across tool calls and sessions
// using serialized atomic temp+rename JSON writes (zero lost updates / zero torn reads).
type FrecencyStore struct {
	mu      sync.RWMutex
	ioMu    sync.Mutex
	tmpSeq  atomic.Uint64
	path    string
	records map[string]frecencyRecord
}

type frecencyRecord struct {
	Count        int   `json:"count"`
	LastAccessMs int64 `json:"lastAccessMs"`
}

// NewFrecencyStore loads or initializes a pure-Go FrecencyStore at jsonPath (empty path = in-memory only).
func NewFrecencyStore(jsonPath string) *FrecencyStore {
	s := &FrecencyStore{
		path:    jsonPath,
		records: make(map[string]frecencyRecord),
	}
	if jsonPath != "" {
		if b, err := os.ReadFile(jsonPath); err == nil {
			_ = json.Unmarshal(b, &s.records)
		}
	}
	return s
}

// Touch increments the frecency counter for absPath and atomically persists if configured.
func (s *FrecencyStore) Touch(absPath string, isWrite bool) {
	if s == nil || absPath == "" {
		return
	}
	clean := canonicalNearestAncestor(absPath)
	delta := 4
	if isWrite {
		delta = 10
	}
	now := time.Now().UnixMilli()

	s.mu.Lock()
	rec := s.records[clean]
	rec.Count += delta
	rec.LastAccessMs = now
	s.records[clean] = rec
	persistPath := s.path
	if persistPath != "" && len(s.records) > 2000 {
		s.pruneLocked()
	}
	s.mu.Unlock()

	if persistPath != "" {
		s.ioMu.Lock()
		defer s.ioMu.Unlock()

		s.mu.RLock()
		snapshot, err := json.Marshal(s.records)
		s.mu.RUnlock()
		if err != nil || len(snapshot) == 0 {
			return
		}
		dir := filepath.Dir(persistPath)
		_ = os.MkdirAll(dir, 0o700)
		tmp := fmt.Sprintf("%s.tmp.%d.%d", persistPath, os.Getpid(), s.tmpSeq.Add(1))
		if wErr := os.WriteFile(tmp, snapshot, 0o600); wErr == nil {
			if rErr := os.Rename(tmp, persistPath); rErr != nil {
				_ = os.Remove(tmp)
				_ = os.WriteFile(persistPath, snapshot, 0o600)
			}
		}
	}
}

func (s *FrecencyStore) pruneLocked() {
	type kv struct {
		k  string
		ts int64
	}
	all := make([]kv, 0, len(s.records))
	for k, v := range s.records {
		all = append(all, kv{k, v.LastAccessMs})
	}
	sort.Slice(all, func(i, j int) bool { return all[i].ts > all[j].ts })
	for i := 1500; i < len(all); i++ {
		delete(s.records, all[i].k)
	}
}

// Score computes an effective decay-adjusted frecency score for absPath.
func (s *FrecencyStore) Score(absPath string) int {
	if s == nil || absPath == "" {
		return 0
	}
	clean := canonicalNearestAncestor(absPath)
	s.mu.RLock()
	rec, ok := s.records[clean]
	s.mu.RUnlock()
	if !ok || rec.Count <= 0 {
		return 0
	}
	ageHours := float64(max(int64(0), time.Now().UnixMilli()-rec.LastAccessMs)) / (1000 * 3600)
	switch {
	case ageHours < 4:
		return rec.Count + 8
	case ageHours < 24:
		return rec.Count + 4
	case ageHours < 24*7:
		return rec.Count
	default:
		return rec.Count / 2
	}
}

// Finder indexes a single workspace root directory for instant fuzzy find and ranked grep.
type Finder struct {
	root           string
	realRoot       string
	followSymlinks bool
	maxFiles       int
	frecency       *FrecencyStore

	mu           sync.RWMutex
	files        []IndexedFile
	byRel        map[string]int
	ignoreRules  []gitignoreRule
	gitRepoFound bool
	gitWorkdir   string
	scannedAt    time.Time
	needsRefresh bool
}

// FinderConfig configures a Finder instance.
type FinderConfig struct {
	Root           string
	FollowSymlinks bool
	MaxFiles       int
	Frecency       *FrecencyStore
}

// NewFinder creates a Finder for cfg.Root and performs an initial scan.
func NewFinder(ctx context.Context, cfg FinderConfig) (*Finder, error) {
	root, err := filepath.Abs(cfg.Root)
	if err != nil {
		return nil, err
	}
	maxF := cfg.MaxFiles
	if maxF <= 0 {
		maxF = DefaultMaxIndexedFiles
	}
	f := &Finder{
		root:           root,
		realRoot:       canonicalPathOrClean(root),
		followSymlinks: cfg.FollowSymlinks,
		maxFiles:       maxF,
		frecency:       cfg.Frecency,
		byRel:          make(map[string]int),
	}
	if err := f.Rescan(ctx); err != nil {
		return nil, err
	}
	return f, nil
}

// Root returns the absolute root path of this Finder.
func (f *Finder) Root() string { return f.root }

// MarkStale marks the index for a fast refresh prior to the next search query.
func (f *Finder) MarkStale() {
	f.mu.Lock()
	f.needsRefresh = true
	f.mu.Unlock()
}

// HealthSnapshot reports index diagnostics for `/fff-health`.
type HealthSnapshot struct {
	Root         string
	IndexedFiles int
	GitFound     bool
	GitWorkdir   string
	ScannedAt    time.Time
}

// Health returns a diagnostic summary of the current index.
func (f *Finder) Health() HealthSnapshot {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return HealthSnapshot{
		Root:         f.root,
		IndexedFiles: len(f.files),
		GitFound:     f.gitRepoFound,
		GitWorkdir:   f.gitWorkdir,
		ScannedAt:    f.scannedAt,
	}
}

// NotifyFileTouched updates frecency and inserts/updates a single touched file immediately
// while strictly honoring .gitignore, ignored directories, and MaxFiles (preventing secret leaks!).
func (f *Finder) NotifyFileTouched(absOrRel string, isWrite bool) {
	abs := absOrRel
	if !filepath.IsAbs(abs) {
		abs = filepath.Join(f.root, abs)
	}
	abs = filepath.Clean(abs)
	canonAbs := canonicalNearestAncestor(abs)
	rel, err := filepath.Rel(f.realRoot, canonAbs)
	if err != nil {
		return
	}
	posixRel := filepath.ToSlash(rel)
	if posixRel == "." || posixRel == ".." || strings.HasPrefix(posixRel, "../") {
		return
	}

	// Check ignore rules BEFORE recording frecency or indexing!
	if isExcludedByDirRules(posixRel) {
		return
	}

	f.mu.Lock()
	defer f.mu.Unlock()

	// Collect applicable root + nested .gitignore rules for posixRel
	rules := f.rulesForRelPathLocked(posixRel)
	if isGitignored(posixRel, false, rules) {
		return
	}

	if f.frecency != nil {
		f.frecency.Touch(canonAbs, isWrite)
	}

	st, statErr := os.Stat(abs)
	if statErr != nil || st.IsDir() {
		if _, exists := f.byRel[posixRel]; exists {
			f.needsRefresh = true
		}
		return
	}

	frec := 0
	if f.frecency != nil {
		frec = f.frecency.Score(canonAbs)
	}
	if idx, exists := f.byRel[posixRel]; exists {
		f.files[idx].Size = st.Size()
		f.files[idx].ModTimeUnixMs = st.ModTime().UnixMilli()
		f.files[idx].FrecencyScore = frec
		if isWrite && f.gitRepoFound && f.files[idx].GitStatus == "" {
			f.files[idx].GitStatus = "modified"
		}
	} else if len(f.files) < f.maxFiles {
		gitSt := ""
		if isWrite && f.gitRepoFound {
			gitSt = "untracked"
		}
		f.byRel[posixRel] = len(f.files)
		f.files = append(f.files, IndexedFile{
			RelPath:       posixRel,
			BaseName:      filepath.Base(abs),
			Size:          st.Size(),
			ModTimeUnixMs: st.ModTime().UnixMilli(),
			GitStatus:     gitSt,
			FrecencyScore: frec,
		})
	}
}

func isExcludedByDirRules(posixRel string) bool {
	if isIgnoredSubpath(posixRel) {
		return true
	}
	parts := strings.Split(posixRel, "/")
	for i := 0; i < len(parts)-1; i++ {
		if ignoredDirNames[parts[i]] {
			return true
		}
	}
	return false
}

func (f *Finder) rulesForRelPathLocked(posixRel string) []gitignoreRule {
	rules := append([]gitignoreRule(nil), f.ignoreRules...)
	parts := strings.Split(posixRel, "/")
	curRel := ""
	for i := 0; i < len(parts)-1; i++ {
		if curRel == "" {
			curRel = parts[i]
		} else {
			curRel = curRel + "/" + parts[i]
		}
		nested := filepath.Join(f.root, filepath.FromSlash(curRel), ".gitignore")
		rules = append(rules, parseGitignoreFile(nested, curRel)...)
	}
	return rules
}

// Rescan walks f.root, honoring .gitignore and IGNORED_DIRS, and overlays live git status + frecency.
func (f *Finder) Rescan(ctx context.Context) error {
	gitStatusMap, gitFound, gitWorkdir := queryGitStatus(ctx, f.root)
	rootRules := loadRootGitignore(f.root)

	var files []IndexedFile
	byRel := make(map[string]int, 256)
	visitedRealDirs := make(map[string]bool)
	visitedRealDirs[f.realRoot] = true

	var walkDir func(osDir, relDir string, matchers []gitignoreRule) error
	walkDir = func(osDir, relDir string, matchers []gitignoreRule) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if len(files) >= f.maxFiles {
			return fs.SkipAll
		}
		entries, err := os.ReadDir(osDir)
		if err != nil {
			return nil
		}

		if relDir != "" {
			nestedIgnore := filepath.Join(osDir, ".gitignore")
			if rules := parseGitignoreFile(nestedIgnore, relDir); len(rules) > 0 {
				matchers = append(append([]gitignoreRule(nil), matchers...), rules...)
			}
		}

		for _, de := range entries {
			if len(files) >= f.maxFiles {
				return fs.SkipAll
			}
			name := de.Name()
			if name == ".git" {
				continue
			}
			childRel := name
			if relDir != "" {
				childRel = relDir + "/" + name
			}
			childOS := filepath.Join(osDir, name)

			isDir := de.IsDir()
			isSymlink := de.Type()&fs.ModeSymlink != 0
			var info fs.FileInfo
			if isSymlink {
				if !f.followSymlinks {
					continue
				}
				st, statErr := os.Stat(childOS)
				if statErr != nil {
					continue
				}
				info = st
				isDir = st.IsDir()
				if isDir {
					realTarget, evalErr := filepath.EvalSymlinks(childOS)
					if evalErr != nil || visitedRealDirs[realTarget] {
						continue
					}
					visitedRealDirs[realTarget] = true
				}
			}

			if isDir {
				if ignoredDirNames[name] || isIgnoredSubpath(childRel) {
					continue
				}
				// Prune ignored directory ONLY when no `!negation` rule could rescue a descendant inside it!
				if isGitignored(childRel, true, matchers) && !hasPotentialNegationUnder(childRel, matchers) {
					continue
				}
				if err := walkDir(childOS, childRel, matchers); err != nil {
					if errors.Is(err, fs.SkipAll) {
						return fs.SkipAll
					}
					return err
				}
				continue
			}

			if isGitignored(childRel, false, matchers) {
				continue
			}
			if info == nil {
				st, iErr := de.Info()
				if iErr != nil {
					continue
				}
				info = st
			}
			if !info.Mode().IsRegular() {
				continue
			}

			frec := 0
			if f.frecency != nil {
				frec = f.frecency.Score(childOS)
			}
			byRel[childRel] = len(files)
			files = append(files, IndexedFile{
				RelPath:       childRel,
				BaseName:      name,
				Size:          info.Size(),
				ModTimeUnixMs: info.ModTime().UnixMilli(),
				GitStatus:     gitStatusMap[childRel],
				FrecencyScore: frec,
			})
		}
		return nil
	}

	if err := walkDir(f.root, "", rootRules); err != nil && !errors.Is(err, fs.SkipAll) {
		return err
	}

	f.mu.Lock()
	f.files = files
	f.byRel = byRel
	f.ignoreRules = rootRules
	f.gitRepoFound = gitFound
	f.gitWorkdir = gitWorkdir
	f.scannedAt = time.Now()
	f.needsRefresh = false
	f.mu.Unlock()
	return nil
}

func (f *Finder) snapshotFiles(ctx context.Context) []IndexedFile {
	f.mu.RLock()
	stale := f.needsRefresh
	f.mu.RUnlock()
	if stale {
		_ = f.Rescan(ctx)
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	cp := make([]IndexedFile, len(f.files))
	copy(cp, f.files)
	return cp
}

// ---------------------------------------------------------------------------
// FileSearch
// ---------------------------------------------------------------------------

// ScoredFile pairs an IndexedFile with its computed FuzzyScore.
type ScoredFile struct {
	File  IndexedFile
	Score FuzzyScore
}

// FileSearchResult holds fuzzy file search results.
type FileSearchResult struct {
	AllItems     []ScoredFile
	Items        []ScoredFile
	TotalMatched int
	TotalFiles   int
}

// FileSearch executes a fuzzy + constraint query against the indexed workspace.
func (f *Finder) FileSearch(ctx context.Context, pq ParsedQuery, pageIndex, pageSize int) FileSearchResult {
	files := f.snapshotFiles(ctx)
	totalFiles := len(files)
	if pageSize <= 0 {
		pageSize = 30
	}
	if pageIndex < 0 {
		pageIndex = 0
	}

	var matched []ScoredFile
	for _, item := range files {
		if !MatchesFilters(item.RelPath, pq.Includes, pq.Excludes) {
			continue
		}
		if pq.GitFilter != "" {
			switch pq.GitFilter {
			case "modified", "dirty":
				if item.GitStatus == "" {
					continue
				}
			default:
				if item.GitStatus != pq.GitFilter {
					continue
				}
			}
		}

		baseScore := 100
		exact := true
		if len(pq.FuzzyParts) > 0 {
			sc, ex, ok := ScorePathFuzzy(item.RelPath, pq.FuzzyParts)
			if !ok {
				continue
			}
			baseScore = sc
			exact = ex
		}

		gitBoost := 0
		if item.GitStatus != "" {
			gitBoost = GitDirtyScoreBoost
		}
		frecBoost := min(40, item.FrecencyScore)
		tot := baseScore + gitBoost + frecBoost

		matched = append(matched, ScoredFile{
			File: item,
			Score: FuzzyScore{
				BaseScore:     baseScore,
				FrecencyBoost: frecBoost,
				GitBoost:      gitBoost,
				Total:         tot,
				Exact:         exact,
			},
		})
	}

	sort.SliceStable(matched, func(i, j int) bool {
		if matched[i].Score.Total != matched[j].Score.Total {
			return matched[i].Score.Total > matched[j].Score.Total
		}
		if matched[i].Score.Exact != matched[j].Score.Exact {
			return matched[i].Score.Exact
		}
		if len(matched[i].File.RelPath) != len(matched[j].File.RelPath) {
			return len(matched[i].File.RelPath) < len(matched[j].File.RelPath)
		}
		return matched[i].File.RelPath < matched[j].File.RelPath
	})

	totalMatched := len(matched)
	start := pageIndex * pageSize
	if start >= totalMatched {
		return FileSearchResult{AllItems: matched, TotalMatched: totalMatched, TotalFiles: totalFiles}
	}
	end := min(totalMatched, start+pageSize)
	return FileSearchResult{
		AllItems:     matched,
		Items:        matched[start:end],
		TotalMatched: totalMatched,
		TotalFiles:   totalFiles,
	}
}

// ---------------------------------------------------------------------------
// Content Grep
// ---------------------------------------------------------------------------

type GrepMode string

const (
	GrepModePlain GrepMode = "plain"
	GrepModeRegex GrepMode = "regex"
	GrepModeFuzzy GrepMode = "fuzzy"
)

type GrepMatch struct {
	RelPath       string
	GitStatus     string
	FrecencyScore int
	LineNumber    int
	LineContent   string
	ContextBefore []string
	ContextAfter  []string
	MatchRanges   [][2]int
	IsDefinition  bool
	IsExactDecl   bool
	IsImport      bool
	FuzzyScore    int
}

type GrepOptions struct {
	Pattern           string
	Includes          []PathFilter
	Excludes          []PathFilter
	Mode              GrepMode
	SmartCase         bool
	IgnoreCase        bool
	DefinitionsOnly   bool
	BeforeContext     int
	AfterContext      int
	MaxMatchesPerFile int
	Offset            int
	PageSize          int
}

type GrepResult struct {
	AllItems           []GrepMatch
	Items              []GrepMatch
	TotalMatched       int
	TotalFiles         int
	CappedFileCount    int
	NextOffset         int
	HasMore            bool
	RegexFallbackError string
}

// Grep searches indexed files in priority order using a bounded parallel worker pool.
func (f *Finder) Grep(ctx context.Context, opts GrepOptions) (GrepResult, error) {
	files := f.snapshotFiles(ctx)
	totalFiles := len(files)
	if opts.PageSize <= 0 {
		opts.PageSize = 20
	}
	if opts.MaxMatchesPerFile <= 0 {
		opts.MaxMatchesPerFile = DefaultMaxMatchesPerFile
	}

	var candidates []IndexedFile
	for _, item := range files {
		if item.Size == 0 || item.Size > DefaultMaxGrepFileBytes {
			continue
		}
		if !MatchesFilters(item.RelPath, opts.Includes, opts.Excludes) {
			continue
		}
		candidates = append(candidates, item)
	}

	sort.SliceStable(candidates, func(i, j int) bool {
		pi := fileGrepPriority(candidates[i])
		pj := fileGrepPriority(candidates[j])
		if pi != pj {
			return pi > pj
		}
		return candidates[i].RelPath < candidates[j].RelPath
	})

	caseSensitive := true
	if opts.IgnoreCase || (opts.SmartCase && !hasUppercase(opts.Pattern)) {
		caseSensitive = false
	}

	mode := opts.Mode
	var re *regexp.Regexp
	var regexFallbackErr string
	if mode == GrepModeRegex {
		expr := opts.Pattern
		if !caseSensitive {
			expr = "(?i)" + expr
		}
		compiled, err := regexp.Compile(expr)
		if err != nil {
			regexFallbackErr = err.Error()
			mode = GrepModePlain
		} else {
			re = compiled
		}
	}

	var needleBytes []byte
	var needleLowerBytes []byte
	if mode == GrepModePlain {
		needleBytes = []byte(opts.Pattern)
		needleLowerBytes = bytes.ToLower(needleBytes)
	}

	numWorkers := min(max(2, runtime.NumCPU()), 8)
	if len(candidates) < numWorkers {
		numWorkers = max(1, len(candidates))
	}

	perFileMatches := make([][]GrepMatch, len(candidates))
	cappedFlags := make([]bool, len(candidates))
	var idxMu sync.Mutex
	nextIdx := 0

	var wg sync.WaitGroup
	for w := 0; w < numWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				if ctx.Err() != nil {
					return
				}
				idxMu.Lock()
				i := nextIdx
				nextIdx++
				idxMu.Unlock()
				if i >= len(candidates) {
					return
				}
				cand := candidates[i]
				matches, capped := scanSingleFile(
					filepath.Join(f.root, filepath.FromSlash(cand.RelPath)),
					cand,
					opts,
					mode,
					caseSensitive,
					re,
					needleBytes,
					needleLowerBytes,
				)
				if len(matches) > 0 {
					perFileMatches[i] = matches
					cappedFlags[i] = capped
				}
			}
		}()
	}
	wg.Wait()
	if ctx.Err() != nil {
		return GrepResult{}, errors.New("Operation aborted")
	}

	var all []GrepMatch
	cappedFiles := 0
	for i, fm := range perFileMatches {
		if len(fm) > 0 {
			all = append(all, fm...)
			if cappedFlags[i] {
				cappedFiles++
			}
		}
	}

	if opts.DefinitionsOnly && len(all) > 1 {
		all = orderExactDefinitionsFirst(all)
	}

	totalMatched := len(all)
	if opts.Offset >= totalMatched {
		return GrepResult{
			AllItems:           all,
			TotalMatched:       totalMatched,
			TotalFiles:         totalFiles,
			CappedFileCount:    cappedFiles,
			RegexFallbackError: regexFallbackErr,
		}, nil
	}
	end := min(totalMatched, opts.Offset+opts.PageSize)
	hasMore := end < totalMatched
	return GrepResult{
		AllItems:           all,
		Items:              all[opts.Offset:end],
		TotalMatched:       totalMatched,
		TotalFiles:         totalFiles,
		CappedFileCount:    cappedFiles,
		NextOffset:         end,
		HasMore:            hasMore,
		RegexFallbackError: regexFallbackErr,
	}, nil
}

func fileGrepPriority(f IndexedFile) int {
	p := min(40, f.FrecencyScore)
	if f.GitStatus != "" {
		p += GitDirtyScoreBoost
	}
	low := strings.ToLower(f.RelPath)
	if strings.HasSuffix(low, ".lock") || strings.HasSuffix(low, "go.sum") || strings.HasSuffix(low, ".min.js") || strings.HasSuffix(low, ".map") {
		p -= 30
	}
	return p
}

func isGoDeclBlockOpener(line string) bool {
	s := stripLeadingCommentsAndWS(line)
	for _, kw := range []string{"type", "const", "var"} {
		if strings.HasPrefix(s, kw) && len(s) > len(kw) && (s[len(kw)] == ' ' || s[len(kw)] == '\t' || s[len(kw)] == '(') {
			rest := strings.TrimSpace(s[len(kw):])
			if idx := strings.Index(rest, "//"); idx >= 0 {
				rest = strings.TrimSpace(rest[:idx])
			}
			if rest == "(" {
				return true
			}
		}
	}
	return false
}

func scanSingleFile(
	absPath string,
	meta IndexedFile,
	opts GrepOptions,
	mode GrepMode,
	caseSensitive bool,
	re *regexp.Regexp,
	needleBytes, needleLowerBytes []byte,
) ([]GrepMatch, bool) {
	raw, err := readRegularFileBounded(absPath, DefaultMaxGrepFileBytes)
	// Skip empty files AND files that grew past DefaultMaxGrepFileBytes on disk (BUG-18: never split UTF-8!)
	if err != nil || len(raw) == 0 || int64(len(raw)) > DefaultMaxGrepFileBytes {
		return nil, false
	}
	probe := raw
	if len(probe) > 512 {
		probe = probe[:512]
	}
	if bytes.IndexByte(probe, 0) >= 0 {
		return nil, false
	}

	if mode == GrepModePlain && len(needleBytes) > 0 {
		if caseSensitive {
			if !bytes.Contains(raw, needleBytes) {
				return nil, false
			}
		} else if !containsFoldASCIIOrUTF8(raw, needleLowerBytes, opts.Pattern) {
			return nil, false
		}
	}

	text := string(raw)
	rawLines := strings.Split(text, "\n")
	for i := range rawLines {
		rawLines[i] = strings.TrimRight(rawLines[i], "\r")
	}

	isGoFile := strings.HasSuffix(strings.ToLower(meta.RelPath), ".go")
	inGoDeclBlock := false
	capped := false
	var out []GrepMatch

	for lineIdx, line := range rawLines {
		trimmed := strings.TrimSpace(line)
		wasInBlock := inGoDeclBlock
		if isGoFile {
			if !inGoDeclBlock && isGoDeclBlockOpener(line) {
				inGoDeclBlock = true
			} else if inGoDeclBlock && strings.HasPrefix(trimmed, ")") {
				inGoDeclBlock = false
				wasInBlock = false
			}
		}

		if len(line) == 0 {
			continue
		}

		var (
			matched    bool
			ranges     [][2]int
			fuzzyScore int
		)

		switch mode {
		case GrepModePlain:
			ranges = findAllFoldRanges(line, opts.Pattern, caseSensitive, 8)
			matched = len(ranges) > 0
		case GrepModeRegex:
			if locs := re.FindAllStringIndex(line, 8); len(locs) > 0 {
				matched = true
				for _, l := range locs {
					ranges = append(ranges, [2]int{l[0], l[1]})
				}
			}
		case GrepModeFuzzy:
			sc, s, e, ok := FuzzyMatchLine(line, opts.Pattern, caseSensitive)
			if ok {
				matched = true
				fuzzyScore = sc
				ranges = [][2]int{{s, e}}
			}
		}
		if !matched {
			continue
		}

		isDef := IsDefinitionLine(line)
		isBlockDef := false
		if !isDef && wasInBlock && IsGoBlockEntryDefinition(line) {
			isDef = true
			isBlockDef = true
		}
		if opts.DefinitionsOnly && !isDef {
			continue
		}

		exactDecl := false
		matchesDecl := false
		if isDef {
			for _, r := range ranges {
				if MatchesDeclaredSymbolWithBlock(line, r[0], r[1], isBlockDef) {
					matchesDecl = true
				}
				if DeclaresSymbolAtWithBlock(line, r[0], r[1], isBlockDef) {
					exactDecl = true
					matchesDecl = true
					break
				}
			}
		}
		if opts.DefinitionsOnly && IsIdentifierQuery(opts.Pattern) && !matchesDecl {
			continue
		}

		var before, after []string
		if opts.BeforeContext > 0 {
			bStart := max(0, lineIdx-opts.BeforeContext)
			before = append([]string(nil), rawLines[bStart:lineIdx]...)
		}
		if opts.AfterContext > 0 {
			aEnd := min(len(rawLines), lineIdx+1+opts.AfterContext)
			after = append([]string(nil), rawLines[lineIdx+1:aEnd]...)
		}

		out = append(out, GrepMatch{
			RelPath:       meta.RelPath,
			GitStatus:     meta.GitStatus,
			FrecencyScore: meta.FrecencyScore,
			LineNumber:    lineIdx + 1,
			LineContent:   line,
			ContextBefore: before,
			ContextAfter:  after,
			MatchRanges:   ranges,
			IsDefinition:  isDef,
			IsExactDecl:   exactDecl,
			IsImport:      IsImportLine(line),
			FuzzyScore:    fuzzyScore,
		})
		if len(out) >= opts.MaxMatchesPerFile {
			capped = lineIdx < len(rawLines)-1
			break
		}
	}
	return out, capped
}

func containsFoldASCIIOrUTF8(raw, lowerNeedle []byte, needle string) bool {
	if !isPureASCII(needle) || !isPureASCIIBytes(raw) {
		// Safe full UTF-8 casefold check (handles 'İ' -> 'i', 'ẞ' -> 'ß', etc.)
		s := string(raw)
		if strings.Contains(strings.ToLower(s), strings.ToLower(needle)) {
			return true
		}
		return len(findAllFoldRanges(s, needle, false, 1)) > 0
	}
	if len(lowerNeedle) == 0 {
		return true
	}
	first := lowerNeedle[0]
	firstUpper := first
	if first >= 'a' && first <= 'z' {
		firstUpper = first - 32
	}
	limit := len(raw) - len(lowerNeedle)
	for i := 0; i <= limit; i++ {
		b := raw[i]
		if b != first && b != firstUpper {
			continue
		}
		ok := true
		for j := 1; j < len(lowerNeedle); j++ {
			rb := raw[i+j]
			if rb >= 'A' && rb <= 'Z' {
				rb += 32
			}
			if rb != lowerNeedle[j] {
				ok = false
				break
			}
		}
		if ok {
			return true
		}
	}
	return false
}

func isPureASCIIBytes(b []byte) bool {
	for _, c := range b {
		if c >= 0x80 {
			return false
		}
	}
	return true
}

func orderExactDefinitionsFirst(items []GrepMatch) []GrepMatch {
	type fileMeta struct {
		order int
		exact bool
	}
	files := make(map[string]*fileMeta)
	for _, it := range items {
		fm, exists := files[it.RelPath]
		if !exists {
			fm = &fileMeta{order: len(files)}
			files[it.RelPath] = fm
		}
		if it.IsExactDecl {
			fm.exact = true
		}
	}
	cp := append([]GrepMatch(nil), items...)
	sort.SliceStable(cp, func(i, j int) bool {
		fi := files[cp[i].RelPath]
		fj := files[cp[j].RelPath]
		if fi.exact != fj.exact {
			return fi.exact
		}
		if fi.order != fj.order {
			return fi.order < fj.order
		}
		if cp[i].IsExactDecl != cp[j].IsExactDecl {
			return cp[i].IsExactDecl
		}
		return cp[i].LineNumber < cp[j].LineNumber
	})
	return cp
}

func readRegularFileBounded(path string, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return io.ReadAll(io.LimitReader(f, maxBytes+1))
}

// ---------------------------------------------------------------------------
// Auxiliary Out-of-Workspace Finder Pool
// ---------------------------------------------------------------------------

const (
	maxAuxFinders = 3
	auxIdleTTL    = 5 * time.Minute
)

type auxEntry struct {
	root     string
	finder   *Finder
	lastUsed time.Time
}

type AuxPool struct {
	mu             sync.Mutex
	followSymlinks bool
	maxFiles       int
	frecency       *FrecencyStore
	entries        []*auxEntry
}

func newAuxPool(followSymlinks bool, maxFiles int, frec *FrecencyStore) *AuxPool {
	return &AuxPool{
		followSymlinks: followSymlinks,
		maxFiles:       maxFiles,
		frecency:       frec,
	}
}

func (p *AuxPool) acquire(ctx context.Context, root string) (*Finder, error) {
	absRoot := canonicalPathOrClean(root)
	now := time.Now()

	p.mu.Lock()
	var kept []*auxEntry
	var hit *Finder
	for _, e := range p.entries {
		if now.Sub(e.lastUsed) > auxIdleTTL {
			continue
		}
		kept = append(kept, e)
		if e.root == absRoot {
			e.lastUsed = now
			hit = e.finder
		}
	}
	p.entries = kept
	p.mu.Unlock()

	if hit != nil {
		return hit, nil
	}

	created, err := NewFinder(ctx, FinderConfig{
		Root:           absRoot,
		FollowSymlinks: p.followSymlinks,
		MaxFiles:       p.maxFiles,
		Frecency:       p.frecency,
	})
	if err != nil {
		return nil, err
	}

	p.mu.Lock()
	if len(p.entries) >= maxAuxFinders {
		oldestIdx := 0
		for i, e := range p.entries {
			if e.lastUsed.Before(p.entries[oldestIdx].lastUsed) {
				oldestIdx = i
			}
		}
		p.entries = append(p.entries[:oldestIdx], p.entries[oldestIdx+1:]...)
	}
	p.entries = append(p.entries, &auxEntry{
		root:     absRoot,
		finder:   created,
		lastUsed: time.Now(),
	})
	p.mu.Unlock()
	return created, nil
}

// ---------------------------------------------------------------------------
// Spec-Compliant Gitignore Engine & Git Status Parser
// ---------------------------------------------------------------------------

func isIgnoredSubpath(posixRel string) bool {
	for _, sub := range ignoredPathSubstrings {
		if posixRel == sub || strings.HasPrefix(posixRel, sub+"/") || strings.Contains(posixRel, "/"+sub+"/") || strings.HasSuffix(posixRel, "/"+sub) {
			return true
		}
	}
	return false
}

type gitignoreRule struct {
	relDir  string // "" for root .gitignore, "sub" for sub/.gitignore
	negated bool
	dirOnly bool
	re      *regexp.Regexp
}

func loadRootGitignore(root string) []gitignoreRule {
	var rules []gitignoreRule
	rules = append(rules, parseGitignoreFile(filepath.Join(root, ".gitignore"), "")...)
	rules = append(rules, parseGitignoreFile(filepath.Join(root, ".git", "info", "exclude"), "")...)
	return rules
}

func parseGitignoreFile(filePath, relDir string) []gitignoreRule {
	b, err := os.ReadFile(filePath)
	if err != nil {
		return nil
	}
	var out []gitignoreRule
	for _, rawLine := range strings.Split(string(b), "\n") {
		line := strings.TrimRight(rawLine, "\r")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		neg := false
		if strings.HasPrefix(trimmed, "!") {
			neg = true
			trimmed = strings.TrimSpace(trimmed[1:])
			if trimmed == "" {
				continue
			}
		}
		dirOnly := strings.HasSuffix(trimmed, "/")
		clean := strings.TrimSuffix(trimmed, "/")
		if clean == "" {
			continue
		}
		// According to gitignore(5): a pattern is anchored to relDir if it starts with `/`
		// OR contains an internal `/` (after stripping any trailing `/`).
		anchored := strings.HasPrefix(clean, "/") || strings.Contains(clean, "/")
		clean = strings.TrimPrefix(clean, "/")
		if clean == "" {
			continue
		}

		re := compileGitignoreRegex(clean, anchored)
		if re == nil {
			continue
		}
		out = append(out, gitignoreRule{
			relDir:  relDir,
			negated: neg,
			dirOnly: dirOnly,
			re:      re,
		})
	}
	return out
}

// compileGitignoreRegex compiles a single gitignore pattern (relative to its own .gitignore directory)
// matching exact path segments and all descendants beneath a matched directory (`(?:/.*)?$`),
// NEVER doing arbitrary substring matches across unrelated identifiers!
func compileGitignoreRegex(pat string, anchored bool) *regexp.Regexp {
	var body strings.Builder
	i := 0
	for i < len(pat) {
		switch pat[i] {
		case '*':
			if i+1 < len(pat) && pat[i+1] == '*' {
				if i+2 < len(pat) && pat[i+2] == '/' {
					body.WriteString("(?:.*/)?")
					i += 3
					continue
				}
				body.WriteString(".*")
				i += 2
				continue
			}
			// In gitignore, `dir/*` matches entries INSIDE `dir/`, not `dir` itself!
			if i > 0 && pat[i-1] == '/' && i == len(pat)-1 {
				body.WriteString("[^/]+")
			} else {
				body.WriteString("[^/]*")
			}
		case '?':
			body.WriteString("[^/]")
		case '[':
			if end := strings.IndexByte(pat[i+1:], ']'); end >= 0 {
				inner := pat[i+1 : i+1+end]
				if strings.HasPrefix(inner, "!") {
					inner = "^" + inner[1:]
				}
				body.WriteByte('[')
				body.WriteString(inner)
				body.WriteByte(']')
				i += end + 2
				continue
			}
			body.WriteString(`\[`)
		case '.', '+', '^', '$', '(', ')', '{', '}', '|', '\\', ']':
			body.WriteByte('\\')
			body.WriteByte(pat[i])
		default:
			body.WriteByte(pat[i])
		}
		i++
	}

	var expr string
	if anchored {
		expr = "^" + body.String() + "(?:/.*)?$"
	} else {
		expr = "(?:^|/)" + body.String() + "(?:/.*)?$"
	}
	re, _ := regexp.Compile(expr)
	return re
}

func isGitignored(relPath string, isDir bool, rules []gitignoreRule) bool {
	ignored := false
	for _, r := range rules {
		sub := relPath
		if r.relDir != "" {
			prefix := r.relDir + "/"
			if !strings.HasPrefix(relPath, prefix) {
				continue
			}
			sub = strings.TrimPrefix(relPath, prefix)
		}
		if sub == "" {
			continue
		}
		if r.dirOnly && !isDir {
			// A `dir/` rule still ignores files INSIDE `dir/...`, so only skip top-level bare file matches
			// where the rule matched `sub` directly as a leaf without `/`!
			// Wait: if rule is `bin/`, `r.re` is `^bin(?:/.*)?$`. On file `bin` (`isDir=false`, no `/`),
			// `bin/` should NOT ignore a regular file named `bin`, ONLY `bin/...` or dir `bin`!
			if !strings.Contains(sub, "/") {
				continue
			}
		}
		if r.re.MatchString(sub) {
			ignored = !r.negated
		}
	}
	return ignored
}

func hasPotentialNegationUnder(dirRel string, rules []gitignoreRule) bool {
	for _, r := range rules {
		if r.negated {
			if r.relDir == "" || strings.HasPrefix(dirRel, r.relDir) || strings.HasPrefix(r.relDir, dirRel) {
				return true
			}
		}
	}
	return false
}

func queryGitStatus(ctx context.Context, root string) (map[string]string, bool, string) {
	gCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	topCmd := exec.CommandContext(gCtx, "git", "-C", root, "rev-parse", "--show-toplevel")
	topOut, err := topCmd.Output()
	if err != nil {
		return nil, false, ""
	}
	gitTop := canonicalPathOrClean(strings.TrimSpace(string(topOut)))
	realRoot := canonicalPathOrClean(root)

	stCmd := exec.CommandContext(gCtx, "git", "-C", gitTop, "status", "--porcelain=v1", "-z", "-uall")
	out, err := stCmd.Output()
	if err != nil {
		return nil, true, gitTop
	}

	statusByRel := make(map[string]string)
	entries := bytes.Split(out, []byte{0})
	for i := 0; i < len(entries); i++ {
		e := entries[i]
		if len(e) < 4 {
			continue
		}
		xy := string(e[:2])
		p := string(e[3:])
		if xy[0] == 'R' || xy[0] == 'C' || xy[1] == 'R' || xy[1] == 'C' {
			i++
		}
		absFile := filepath.Join(gitTop, filepath.FromSlash(p))
		relToRoot, rErr := filepath.Rel(realRoot, absFile)
		if rErr != nil {
			continue
		}
		posix := filepath.ToSlash(relToRoot)
		if posix == ".." || strings.HasPrefix(posix, "../") {
			continue
		}
		statusByRel[posix] = classifyGitXY(xy)
	}
	return statusByRel, true, gitTop
}

func classifyGitXY(xy string) string {
	switch {
	case xy == "??":
		return "untracked"
	case xy[0] == 'A':
		return "added"
	case xy[1] == 'M' || xy[1] == 'D':
		return "modified"
	case xy[0] != ' ' && xy[0] != '?':
		return "staged"
	default:
		return "modified"
	}
}

package fff

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
)

const (
	ExtensionName = "fff"

	DefaultGrepLimit     = 20
	DefaultFindLimit     = 30
	GrepPageSizeMax      = 50
	GrepContextMax       = 20
	GrepMaxLineLength    = 500
	FindWeakSampleSize   = 5
	MaxStoredCursors     = 200
)

// Mode controls whether FFF replaces built-in `find`/`grep` or registers `fffind`/`ffgrep` alongside them.
type Mode string

const (
	// ModeOverride (default) replaces pi-go's built-in `find` and `grep` tools seamlessly.
	ModeOverride Mode = "override"
	// ModeAdditive registers `fffind` and `ffgrep` without overriding built-in `find` and `grep`.
	ModeAdditive Mode = "tools"
)

// Options configures the pure-Go FFF extension.
type Options struct {
	// Mode selects `ModeOverride` ("override", default — replaces `find` and `grep`)
	// or `ModeAdditive` ("tools" — registers `fffind` and `ffgrep`).
	Mode Mode
	// FrecencyFile overrides the JSON persistence path for cross-session frecency
	// (defaults to `<agentDir>/fff/frecency.json`; set DisablePersistence=true for memory-only).
	FrecencyFile       string
	DisablePersistence bool
	// FollowSymlinks follows directory symlinks while breaking cycles (default: true when nil).
	FollowSymlinks *bool
	// EnableRootScan allows indexing `/` if launched from filesystem root (default: false).
	EnableRootScan bool
	// EnableHomeScan allows indexing `$HOME` if launched directly in `$HOME` (default: false for low memory).
	EnableHomeScan bool
	// AssistReadNotFound appends fuzzy path suggestions when `read` fails with file-not-found (default: true when nil).
	AssistReadNotFound *bool
	// MaxIndexedFiles caps total indexed files per workspace (default: 200,000).
	MaxIndexedFiles int
}

type grepStage string

const (
	stageNormal           grepStage = "normal"
	stageDefinitions      grepStage = "definitions"
	stageReferences       grepStage = "references"
	stageFuzzyDefinitions grepStage = "fuzzy_definitions"
	stageFuzzyMatches     grepStage = "fuzzy_matches"
)

type grepCursorState struct {
	finder          *Finder
	pattern         string
	includes        []PathFilter
	excludes        []PathFilter
	mode            GrepMode
	smartCase       bool
	stage           grepStage
	beforeContext   int
	afterContext    int
	pageSize        int
	nextOffset      int
	foundMatches    bool
}

type findCursorState struct {
	finder        *Finder
	parsed        ParsedQuery
	pattern       string
	pageSize      int
	nextPageIndex int
}

// Engine coordinates workspace Finder lifecycle, frecency tracking, and cursor caches.
type Engine struct {
	opts           Options
	followSymlinks bool
	assistRead     bool

	mu          sync.Mutex
	activeCwd   string
	mainFinder  *Finder
	frecency    *FrecencyStore
	auxPool     *AuxPool

	cursorMu      sync.Mutex
	cursorSeq     atomic.Uint64
	grepCursors   map[string]grepCursorState
	grepOrder     []string
	findCursors   map[string]findCursorState
	findOrder     []string
}

// New creates a standard `extensions.InlineExtension` that replaces `pi-go`'s built-in search
// (`find` and `grep` by default) with the pure-Go FFF engine.
func New(opts Options) extensions.InlineExtension {
	ext, _ := NewWithEngine(opts)
	return ext
}

// NewWithEngine returns both the `extensions.InlineExtension` and its `*Engine` handle for programmatic inspection.
func NewWithEngine(opts Options) (extensions.InlineExtension, *Engine) {
	if opts.Mode == "" {
		opts.Mode = ModeOverride
	}
	follow := true
	if opts.FollowSymlinks != nil {
		follow = *opts.FollowSymlinks
	}
	assist := true
	if opts.AssistReadNotFound != nil {
		assist = *opts.AssistReadNotFound
	}
	eng := &Engine{
		opts:           opts,
		followSymlinks: follow,
		assistRead:     assist,
		grepCursors:    make(map[string]grepCursorState),
		findCursors:    make(map[string]findCursorState),
	}

	ext := extensions.NewExtension(ExtensionName, func(pi extensions.API) error {
		eng.registerTools(pi)
		eng.registerCommands(pi)
		eng.registerHooks(pi)
		return nil
	})
	return ext, eng
}

// Finder returns the active workspace Finder if initialized.
func (e *Engine) Finder() *Finder {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.mainFinder
}

// Rescan forces an immediate re-index of the active workspace.
func (e *Engine) Rescan(ctx context.Context) error {
	e.mu.Lock()
	f := e.mainFinder
	cwd := e.activeCwd
	e.mu.Unlock()
	if f != nil {
		return f.Rescan(ctx)
	}
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	_, err := e.ensureFinder(ctx, cwd)
	return err
}

func (e *Engine) initStoresLocked() {
	if e.frecency == nil {
		frecPath := ""
		if !e.opts.DisablePersistence {
			frecPath = e.opts.FrecencyFile
			if frecPath == "" {
				agentDir := os.Getenv("PI_CODING_AGENT_DIR")
				if agentDir == "" {
					if home, err := os.UserHomeDir(); err == nil && home != "" {
						agentDir = filepath.Join(home, ".pi", "agent")
					}
				}
				if agentDir != "" {
					frecPath = filepath.Join(agentDir, "fff", "frecency-go.json")
				}
			}
		}
		e.frecency = NewFrecencyStore(frecPath)
	}
	if e.auxPool == nil {
		e.auxPool = newAuxPool(e.followSymlinks, e.frecency)
	}
}

func (e *Engine) scanOptOutReason(cwd string) string {
	clean := filepath.Clean(cwd)
	if !e.opts.EnableRootScan && (clean == "/" || clean == `\` || (len(clean) == 3 && clean[1] == ':' && (clean[2] == '\\' || clean[2] == '/'))) {
		return "(fff): cwd is filesystem root and EnableRootScan is false"
	}
	if !e.opts.EnableHomeScan {
		if home, err := os.UserHomeDir(); err == nil && home != "" && filepath.Clean(home) == clean {
			return "(fff): cwd is $HOME and EnableHomeScan is false"
		}
	}
	return ""
}

func (e *Engine) ensureFinder(ctx context.Context, cwd string) (*Finder, error) {
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	absCwd, err := filepath.Abs(cwd)
	if err != nil {
		return nil, err
	}
	if reason := e.scanOptOutReason(absCwd); reason != "" {
		return nil, errors.New(reason)
	}

	e.mu.Lock()
	e.initStoresLocked()
	if e.mainFinder != nil && e.activeCwd == absCwd {
		f := e.mainFinder
		e.mu.Unlock()
		return f, nil
	}
	frec := e.frecency
	maxFiles := e.opts.MaxIndexedFiles
	follow := e.followSymlinks
	e.mu.Unlock()

	created, err := NewFinder(ctx, FinderConfig{
		Root:           absCwd,
		FollowSymlinks: follow,
		MaxFiles:       maxFiles,
		Frecency:       frec,
	})
	if err != nil {
		return nil, err
	}

	e.mu.Lock()
	e.activeCwd = absCwd
	e.mainFinder = created
	e.mu.Unlock()
	return created, nil
}

func (e *Engine) resolveFinderForPath(ctx context.Context, cwd, pathParam string) (*Finder, string, error) {
	if auxRoot, suffix, external := RouteExternalPath(pathParam, cwd); external {
		if reason := e.scanOptOutReason(auxRoot); reason != "" {
			return nil, "", errors.New(reason)
		}
		e.mu.Lock()
		e.initStoresLocked()
		pool := e.auxPool
		e.mu.Unlock()
		f, err := pool.acquire(ctx, auxRoot)
		if err != nil {
			return nil, "", err
		}
		return f, suffix, nil
	}
	f, err := e.ensureFinder(ctx, cwd)
	if err != nil {
		return nil, "", err
	}
	return f, pathParam, nil
}

func (e *Engine) storeGrepCursor(st grepCursorState) string {
	id := fmt.Sprintf("fff_c%d", e.cursorSeq.Add(1))
	e.cursorMu.Lock()
	defer e.cursorMu.Unlock()
	e.grepCursors[id] = st
	e.grepOrder = append(e.grepOrder, id)
	if len(e.grepOrder) > MaxStoredCursors {
		oldest := e.grepOrder[0]
		e.grepOrder = e.grepOrder[1:]
		delete(e.grepCursors, oldest)
	}
	return id
}

func (e *Engine) getGrepCursor(id string) (grepCursorState, bool) {
	e.cursorMu.Lock()
	defer e.cursorMu.Unlock()
	st, ok := e.grepCursors[id]
	return st, ok
}

func (e *Engine) storeFindCursor(st findCursorState) string {
	id := fmt.Sprintf("%d", e.cursorSeq.Add(1))
	e.cursorMu.Lock()
	defer e.cursorMu.Unlock()
	e.findCursors[id] = st
	e.findOrder = append(e.findOrder, id)
	if len(e.findOrder) > MaxStoredCursors {
		oldest := e.findOrder[0]
		e.findOrder = e.findOrder[1:]
		delete(e.findCursors, oldest)
	}
	return id
}

func (e *Engine) getFindCursor(id string) (findCursorState, bool) {
	e.cursorMu.Lock()
	defer e.cursorMu.Unlock()
	st, ok := e.findCursors[id]
	return st, ok
}

// ---------------------------------------------------------------------------
// Extension Tools (`find`/`grep` or `fffind`/`ffgrep`), Commands & Hooks
// ---------------------------------------------------------------------------

func (e *Engine) toolNames() (findName, grepName string) {
	if e.opts.Mode == ModeAdditive {
		return "fffind", "ffgrep"
	}
	return "find", "grep"
}

func (e *Engine) registerTools(pi extensions.API) {
	findName, grepName := e.toolNames()

	// 1. FFF `find` (or `fffind`)
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          findName,
			Label:         findName,
			Description:   fmt.Sprintf("Fuzzy path search and glob search. Matches against the whole repo-relative path, not just the filename. Frecency-ranked, git-aware. Multi-word = narrower (AND). Default limit %d.", DefaultFindLimit),
			PromptSnippet: "Fuzzy & glob file search (frecency-ranked, git-aware)",
			PromptGuidelines: []string{
				fmt.Sprintf("%s: matches the WHOLE path, not just the filename — multi-word queries narrow (AND) regardless of word order.", findName),
				fmt.Sprintf("%s: prefer this over ls/bash as the first exploration step whenever looking for a feature, concept, or file.", findName),
				fmt.Sprintf("%s: use `path` for directory/glob scoping ('pkg/', '*.go') and `exclude` to cut noise ('test/,*.min.js').", findName),
			},
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"pattern": map[string]any{
						"type":        "string",
						"description": "Fuzzy path/filename query or glob pattern. Multi-word = narrower (AND) not bound to order.",
					},
					"path": map[string]any{
						"type":        "string",
						"description": "Optional path constraint: directory prefix ('pkg/'), filename ('main.go'), glob ('*.go', 'pkg/**/*.go'), or external path ('../other').",
					},
					"exclude": map[string]any{
						"description": "Optional exclude paths (comma/space-separated string or array of strings, e.g. 'test/,*.min.js').",
					},
					"limit": map[string]any{
						"type":        "number",
						"description": fmt.Sprintf("Max results per page (default %d)", DefaultFindLimit),
					},
					"cursor": map[string]any{
						"type":        "string",
						"description": "Pagination cursor from a previous result",
					},
				},
				"required": []any{"pattern"},
			},
		},
		ExecuteWithContext: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, extCtx extensions.ToolContext) (agent.ToolResult, error) {
			return e.executeFind(ctx, params, extCtx.Cwd())
		},
	})

	// 2. FFF `grep` (or `ffgrep`)
	pi.RegisterTool(extensions.ToolDefinition{
		Tool: agent.Tool{
			Name:          grepName,
			Label:         grepName,
			Description:   fmt.Sprintf("Grep file contents. Smart-case, auto-detects regex vs literal, definition-aware, git-aware, with automatic fuzzy fallback on 0 exact matches. Results are ranked by git status and frecency; matches within a file stay in source order. Default limit %d.", DefaultGrepLimit),
			PromptSnippet: "Grep contents (smart-case, definition-aware, git/frecency-ranked)",
			PromptGuidelines: []string{
				fmt.Sprintf("%s: prefer bare identifiers as patterns. Literal queries are fastest and automatically fall back to typo-tolerant fuzzy matching on 0 hits.", grepName),
				fmt.Sprintf("%s: set `definitions_only: true` when looking for symbol declarations (`func`, `type`, `struct`, `class`, `interface`, `fn`, `def`).", grepName),
				fmt.Sprintf("%s: use `path` for include ('pkg/', '*.go') and `exclude` for noise ('test/,*.min.js').", grepName),
			},
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"pattern": map[string]any{
						"type":        "string",
						"description": "Search pattern (literal text or regex)",
					},
					"definitions_only": map[string]any{
						"type":        "boolean",
						"description": "Return matching declarations first; automatically falls back to references and fuzzy matches if none are found.",
					},
					"path": map[string]any{
						"type":        "string",
						"description": "Optional path constraint: directory prefix ('pkg/'), filename ('main.go'), glob ('*.go'), or external path.",
					},
					"exclude": map[string]any{
						"description": "Optional exclude paths (comma/space-separated string or array of strings, e.g. 'test/,*.min.js').",
					},
					"caseSensitive": map[string]any{
						"type":        "boolean",
						"description": "Force case-sensitive matching. Default uses smart-case (case-insensitive when pattern is all lowercase).",
					},
					"ignoreCase": map[string]any{
						"type":        "boolean",
						"description": "Force case-insensitive matching even when pattern contains uppercase characters.",
					},
					"literal": map[string]any{
						"type":        "boolean",
						"description": "Force literal plain-text matching even if pattern contains regex metacharacters.",
					},
					"context": map[string]any{
						"type":        "number",
						"description": fmt.Sprintf("Context lines before+after each match (0-%d)", GrepContextMax),
					},
					"limit": map[string]any{
						"type":        "number",
						"description": fmt.Sprintf("Max matches per page (default %d)", DefaultGrepLimit),
					},
					"cursor": map[string]any{
						"type":        "string",
						"description": "Pagination cursor from a previous result",
					},
				},
				"required": []any{"pattern"},
			},
		},
		ExecuteWithContext: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, extCtx extensions.ToolContext) (agent.ToolResult, error) {
			return e.executeGrep(ctx, params, extCtx.Cwd())
		},
	})
}

func (e *Engine) executeFind(ctx context.Context, params map[string]any, cwd string) (agent.ToolResult, error) {
	if ctx.Err() != nil {
		return agent.ToolResult{}, errors.New("Operation aborted")
	}
	pattern, _ := params["pattern"].(string)
	pathParam, _ := params["path"].(string)
	excludeRaw := params["exclude"]
	cursorID, _ := params["cursor"].(string)
	limit := intParam(params, "limit", DefaultFindLimit)
	if limit < 1 {
		limit = 1
	}

	var (
		finder    *Finder
		pq        ParsedQuery
		pageSize  int
		pageIndex int
	)

	if cursorID != "" {
		st, ok := e.getFindCursor(cursorID)
		if !ok {
			return agent.ToolResult{}, errors.New("Search cursor expired. Start a new search without the cursor.")
		}
		finder = st.finder
		pq = st.parsed
		pattern = st.pattern
		pageSize = st.pageSize
		pageIndex = st.nextPageIndex
	} else {
		f, scopedPath, err := e.resolveFinderForPath(ctx, cwd, pathParam)
		if err != nil {
			return agent.ToolResult{}, err
		}
		parsed, err := ParseFindQuery(scopedPath, pattern, excludeRaw, f.Root())
		if err != nil {
			return agent.ToolResult{}, err
		}
		finder = f
		pq = parsed
		pageSize = limit
		pageIndex = 0
	}

	res := finder.FileSearch(ctx, pq, pageIndex, pageSize)
	if len(res.Items) == 0 {
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock("No files found matching pattern")},
			Details: map[string]any{"totalMatched": 0, "totalFiles": res.TotalFiles},
		}, nil
	}

	// Weak-match clamping (matching pi-fff formatFindOutput)
	fuzzyText := strings.Join(pq.FuzzyParts, " ")
	weak := false
	if len(pq.FuzzyParts) > 0 {
		topBase := res.Items[0].Score.BaseScore
		if topBase < WeakScoreThreshold(fuzzyText) {
			weak = true
		}
	}
	shown := res.Items
	if weak && len(shown) > FindWeakSampleSize {
		shown = shown[:FindWeakSampleSize]
	}

	var lines []string
	for _, it := range shown {
		lines = append(lines, it.File.RelPath+FileAnnotation(it.File.GitStatus, it.File.FrecencyScore))
	}
	output := strings.Join(lines, "\n")

	shownSoFar := pageIndex*pageSize + len(res.Items)
	hasMore := len(res.Items) >= pageSize && res.TotalMatched > shownSoFar

	var notices []string
	if weak && len(shown) > 0 && res.TotalMatched > len(shown) {
		notices = append(notices, fmt.Sprintf("Query %q produced only weak scattered fuzzy matches. Output capped at %d/%d", pattern, len(shown), res.TotalMatched))
	}
	if !weak && hasMore {
		remaining := res.TotalMatched - shownSoFar
		nextCur := e.storeFindCursor(findCursorState{
			finder:        finder,
			parsed:        pq,
			pattern:       pattern,
			pageSize:      pageSize,
			nextPageIndex: pageIndex + 1,
		})
		suffix := "es"
		if remaining == 1 {
			suffix = ""
		}
		notices = append(notices, fmt.Sprintf("%d more match%s available. cursor=%q to continue", remaining, suffix, nextCur))
	}
	if len(notices) > 0 {
		output += "\n\n[" + strings.Join(notices, ". ") + "]"
	}

	return agent.ToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(output)},
		Details: map[string]any{
			"totalMatched": res.TotalMatched,
			"totalFiles":   res.TotalFiles,
			"pageIndex":    pageIndex,
			"hasMore":      hasMore,
		},
	}, nil
}

var wildcardOnlyRe = regexp.MustCompile(`^(?:[.^$]*(?:[.][*+?]|\*|\+)[.^$]*|[.^$\s]*|\.\*\??|\.\*[+?]?|\.\+\??|\.|\*|\?)$`)

func (e *Engine) executeGrep(ctx context.Context, params map[string]any, cwd string) (agent.ToolResult, error) {
	if ctx.Err() != nil {
		return agent.ToolResult{}, errors.New("Operation aborted")
	}
	pattern, _ := params["pattern"].(string)
	pathParam, _ := params["path"].(string)
	if globAlias, ok := params["glob"].(string); ok && globAlias != "" && pathParam == "" {
		// Seamless compatibility with built-in grep's `glob` parameter!
		pathParam = globAlias
	}
	excludeRaw := params["exclude"]
	cursorID, _ := params["cursor"].(string)
	defsOnly, _ := params["definitions_only"].(bool)
	caseSens, _ := params["caseSensitive"].(bool)
	ignoreCase, _ := params["ignoreCase"].(bool)
	forceLiteral, _ := params["literal"].(bool)
	ctxLines := clampInt(intParam(params, "context", 0), 0, GrepContextMax)
	limit := clampInt(intParam(params, "limit", DefaultGrepLimit), 1, GrepPageSizeMax)

	if cursorID != "" {
		st, ok := e.getGrepCursor(cursorID)
		if !ok {
			return agent.ToolResult{}, errors.New("Search cursor expired. Start a new search without the cursor.")
		}
		res, err := st.finder.Grep(ctx, GrepOptions{
			Pattern:           st.pattern,
			Includes:          st.includes,
			Excludes:          st.excludes,
			Mode:              st.mode,
			SmartCase:         st.smartCase,
			DefinitionsOnly:   st.stage == stageDefinitions || st.stage == stageFuzzyDefinitions,
			BeforeContext:     st.beforeContext,
			AfterContext:      st.afterContext,
			MaxMatchesPerFile: DefaultMaxMatchesPerFile,
			Offset:            st.nextOffset,
			PageSize:          st.pageSize,
		})
		if err != nil {
			return agent.ToolResult{}, err
		}
		out := formatGrepOutput(res.Items)
		if res.HasMore {
			st.nextOffset = res.NextOffset
			nextID := e.storeGrepCursor(st)
			out += fmt.Sprintf("\n\n[Continue with cursor=%q]", nextID)
		}
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(out)},
			Details: map[string]any{"totalMatched": res.TotalMatched, "totalFiles": res.TotalFiles},
		}, nil
	}

	// Guard against wildcard-only regex (`.*`, `.+`, etc.) matching everything
	trimmedPat := strings.TrimSpace(pattern)
	hasRegexMeta := !forceLiteral && containsRegexMeta(pattern)
	if trimmedPat == "" || (hasRegexMeta && wildcardOnlyRe.MatchString(trimmedPat)) {
		msg := fmt.Sprintf("Pattern '%s' matches everything — grep needs a concrete substring or identifier. Example: `pattern: 'MyStruct'` or `pattern: 'func New'`.", pattern)
		return agent.ToolResult{
			Content: []ai.ContentBlock{ai.TextBlock(msg)},
			Details: map[string]any{"totalMatched": 0, "totalFiles": 0},
		}, nil
	}

	finder, scopedPath, err := e.resolveFinderForPath(ctx, cwd, pathParam)
	if err != nil {
		return agent.ToolResult{}, err
	}
	includes, excludes, err := BuildFileMatcher(scopedPath, excludeRaw, finder.Root())
	if err != nil {
		return agent.ToolResult{}, err
	}

	mode := GrepModePlain
	if hasRegexMeta {
		mode = GrepModeRegex
	}
	smartCase := !caseSens
	if ignoreCase {
		smartCase = true
		// Override even uppercase characters when ignoreCase:true is explicitly passed
	}
	effectiveSmartCase := smartCase
	effectivePattern := pattern

	runPass := func(m GrepMode, defOnly bool, inc []PathFilter, beforeCtx, afterCtx, pageSz int) (GrepResult, error) {
		sc := effectiveSmartCase
		if ignoreCase {
			// Force case-insensitive by using regex `(?i)` or lowercasing plain/fuzzy
			sc = true
		}
		res, gErr := finder.Grep(ctx, GrepOptions{
			Pattern:           effectivePattern,
			Includes:          inc,
			Excludes:          excludes,
			Mode:              m,
			SmartCase:         sc,
			DefinitionsOnly:   defOnly,
			BeforeContext:     beforeCtx,
			AfterContext:      afterCtx,
			MaxMatchesPerFile: DefaultMaxMatchesPerFile,
			Offset:            0,
			PageSize:          pageSz,
		})
		return res, gErr
	}
	if ignoreCase && hasUppercase(effectivePattern) && mode != GrepModeRegex {
		effectivePattern = strings.ToLower(effectivePattern)
	}

	var (
		res         GrepResult
		stage       = stageNormal
		fuzzyNotice string
	)
	if defsOnly {
		stage = stageDefinitions
		for {
			useMode := mode
			if stage == stageFuzzyDefinitions || stage == stageFuzzyMatches {
				useMode = GrepModeFuzzy
			}
			onlyDefs := stage == stageDefinitions || stage == stageFuzzyDefinitions
			res, err = runPass(useMode, onlyDefs, includes, ctxLines, ctxLines, limit)
			if err != nil {
				return agent.ToolResult{}, err
			}
			if len(res.Items) > 0 {
				mode = useMode
				break
			}
			next, hasNext := nextGrepStage(stage)
			if !hasNext {
				break
			}
			stage = next
		}
	} else {
		res, err = runPass(mode, false, includes, ctxLines, ctxLines, limit)
		if err != nil {
			return agent.ToolResult{}, err
		}
		// Automatic zero-hit typo-tolerant fuzzy fallback on plain queries!
		if len(res.Items) == 0 && mode == GrepModePlain {
			fuzzyInc := includes
			// If caller pinned a misnamed single file (`path` has extension), broaden across workspace
			lastSeg := filepath.Base(filepath.ToSlash(scopedPath))
			if hasFileExtension(lastSeg) {
				fuzzyInc = nil
			}
			fuzzyRes, fErr := runPass(GrepModeFuzzy, false, fuzzyInc, 0, 0, limit)
			if fErr == nil && len(fuzzyRes.Items) > 0 {
				fuzzyNotice = "0 exact matches. Maybe you meant this?"
				res = fuzzyRes
				mode = GrepModeFuzzy
				includes = fuzzyInc
			}
		}
	}

	// If scoped search found 0 matches across all stages, check broader workspace to suggest files!
	if len(res.Items) == 0 && len(includes) > 0 {
		if suggested := suggestBroaderFiles(ctx, finder, effectivePattern, mode, effectiveSmartCase, excludes); suggested != "" {
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(suggested)},
				Details: map[string]any{"totalMatched": 0, "totalFiles": res.TotalFiles},
			}, nil
		}
	}

	output := formatGrepOutput(res.Items)
	var notices []string
	if res.RegexFallbackError != "" {
		notices = append(notices, fmt.Sprintf("Invalid regex: %s, used literal match", res.RegexFallbackError))
	}
	if res.HasMore {
		curID := e.storeGrepCursor(grepCursorState{
			finder:        finder,
			pattern:       effectivePattern,
			includes:      includes,
			excludes:      excludes,
			mode:          mode,
			smartCase:     effectiveSmartCase,
			stage:         stage,
			beforeContext: ctxLines,
			afterContext:  ctxLines,
			pageSize:      limit,
			nextOffset:    res.NextOffset,
			foundMatches:  len(res.Items) > 0,
		})
		notices = append(notices, fmt.Sprintf("Continue with cursor=%q", curID))
	}
	if len(notices) > 0 {
		output += "\n\n[" + strings.Join(notices, ". ") + "]"
	}
	if fuzzyNotice != "" {
		output = "[" + fuzzyNotice + "]\n" + output
	}
	if defsOnly {
		if len(res.Items) == 0 {
			output = "[No matching definitions or other matches found.]\n" + output
		} else if stageNotice := grepStageNotice(stage); stageNotice != "" {
			output = "[" + stageNotice + "]\n" + output
		}
	}

	return agent.ToolResult{
		Content: []ai.ContentBlock{ai.TextBlock(output)},
		Details: map[string]any{
			"totalMatched": res.TotalMatched,
			"totalFiles":   res.TotalFiles,
		},
	}, nil
}

func suggestBroaderFiles(ctx context.Context, finder *Finder, pattern string, mode GrepMode, smartCase bool, excludes []PathFilter) string {
	useMode := mode
	if useMode == GrepModeFuzzy {
		useMode = GrepModePlain
	}
	broader, err := finder.Grep(ctx, GrepOptions{
		Pattern:           pattern,
		Excludes:          excludes,
		Mode:              useMode,
		SmartCase:         smartCase,
		MaxMatchesPerFile: 1,
		PageSize:          5,
	})
	if err == nil && len(broader.Items) > 0 {
		var files []string
		seen := make(map[string]bool)
		for _, it := range broader.Items {
			if !seen[it.RelPath] {
				seen[it.RelPath] = true
				files = append(files, it.RelPath)
				if len(files) >= 3 {
					break
				}
			}
		}
		if len(files) > 0 {
			return "No matches in the requested scope. These files elsewhere in the indexed project contain the pattern:\n" + strings.Join(files, "\n")
		}
	}
	return ""
}

func nextGrepStage(st grepStage) (grepStage, bool) {
	switch st {
	case stageDefinitions:
		return stageReferences, true
	case stageReferences:
		return stageFuzzyDefinitions, true
	case stageFuzzyDefinitions:
		return stageFuzzyMatches, true
	default:
		return "", false
	}
}

func grepStageNotice(st grepStage) string {
	switch st {
	case stageReferences:
		return "No matching definitions found. Showing other matches:"
	case stageFuzzyDefinitions:
		return "No exact matches found. Maybe you meant these definitions:"
	case stageFuzzyMatches:
		return "No exact matches or approximate definitions found. Maybe you meant these other matches:"
	default:
		return ""
	}
}

func formatGrepOutput(items []GrepMatch) string {
	if len(items) == 0 {
		return "No matches found"
	}
	var lines []string
	currentFile := ""
	for _, m := range items {
		if m.RelPath != currentFile {
			if len(lines) > 0 {
				lines = append(lines, "")
			}
			currentFile = m.RelPath
			lines = append(lines, m.RelPath+FileAnnotation(m.GitStatus, m.FrecencyScore))
		}
		for i, ctxLine := range m.ContextBefore {
			ln := m.LineNumber - len(m.ContextBefore) + i
			lines = append(lines, fmt.Sprintf(" %d- %s", ln, truncateGrepLine(ctxLine)))
		}
		lines = append(lines, fmt.Sprintf(" %d: %s", m.LineNumber, truncateGrepLine(m.LineContent)))
		for i, ctxLine := range m.ContextAfter {
			ln := m.LineNumber + 1 + i
			lines = append(lines, fmt.Sprintf(" %d- %s", ln, truncateGrepLine(ctxLine)))
		}
	}
	return strings.Join(lines, "\n")
}

func truncateGrepLine(s string) string {
	trimmed := strings.TrimSpace(s)
	r := []rune(trimmed)
	if len(r) <= GrepMaxLineLength {
		return trimmed
	}
	return string(r[:GrepMaxLineLength]) + "..."
}

func (e *Engine) registerCommands(pi extensions.API) {
	pi.RegisterCommand("fff-health", extensions.CommandDefinition{
		Description: "Show pure-Go FFF file finder health and index status",
		Handler: func(ctx extensions.CommandContext, _ string) error {
			f := e.Finder()
			if f == nil {
				var err error
				f, err = e.ensureFinder(context.Background(), ctx.Cwd())
				if err != nil {
					ctx.UI().Notify("FFF not initialized: "+err.Error(), "warning")
					return nil
				}
			}
			h := f.Health()
			gitStr := "no"
			if h.GitFound {
				gitStr = fmt.Sprintf("yes (%s)", h.GitWorkdir)
			}
			msg := strings.Join([]string{
				"FFF Pure-Go Engine",
				fmt.Sprintf("Mode: %s", e.opts.Mode),
				fmt.Sprintf("Root: %s", h.Root),
				fmt.Sprintf("Git: %s", gitStr),
				fmt.Sprintf("Indexed files: %d", h.IndexedFiles),
			}, "\n")
			ctx.UI().Notify(msg, "info")
			return nil
		},
	})

	pi.RegisterCommand("fff-rescan", extensions.CommandDefinition{
		Description: "Trigger FFF to rescan workspace files and git status",
		Handler: func(ctx extensions.CommandContext, _ string) error {
			f, err := e.ensureFinder(context.Background(), ctx.Cwd())
			if err != nil {
				ctx.UI().Notify("FFF rescan failed: "+err.Error(), "error")
				return nil
			}
			if err := f.Rescan(context.Background()); err != nil {
				ctx.UI().Notify("FFF rescan failed: "+err.Error(), "error")
				return nil
			}
			ctx.UI().Notify(fmt.Sprintf("FFF rescan complete (%d files indexed)", f.Health().IndexedFiles), "info")
			return nil
		},
	})
}

func (e *Engine) registerHooks(pi extensions.API) {
	pi.OnSessionStart(func(ctx extensions.Context, _ extensions.SessionStartEvent) error {
		cwd := ctx.Cwd()
		if e.scanOptOutReason(cwd) != "" {
			return nil
		}
		// Warm the workspace index asynchronously so session startup returns immediately!
		go func() {
			_, _ = e.ensureFinder(context.Background(), cwd)
		}()
		return nil
	})

	// Passive Frecency learning + Live Index Sync + `read` File-Not-Found Fuzzy Suggestion!
	pi.OnToolResult(func(ctx extensions.Context, ev extensions.ToolResultEvent) (*extensions.ToolResultPatch, error) {
		switch ev.ToolName {
		case "read", "write", "edit":
			p, _ := ev.Input["path"].(string)
			p = strings.TrimSpace(p)
			if p == "" {
				return nil, nil
			}
			if !ev.IsError {
				if f, err := e.ensureFinder(context.Background(), ctx.Cwd()); err == nil {
					f.NotifyFileTouched(p, ev.ToolName != "read")
				}
				return nil, nil
			}
			// When `read` fails with file-not-found, append top fuzzy path matches to save a blind search turn!
			if ev.ToolName == "read" && e.assistRead {
				errTxt := extractResultText(ev.Content)
				low := strings.ToLower(errTxt)
				if strings.Contains(low, "no such file") || strings.Contains(low, "not exist") || strings.Contains(low, "not found") || strings.Contains(low, "cannot find") {
					if f, err := e.ensureFinder(context.Background(), ctx.Cwd()); err == nil {
						queryToken := filepath.ToSlash(strings.TrimPrefix(p, "./"))
						// Split path segments into fuzzy tokens for best match
						tokens := strings.FieldsFunc(queryToken, func(r rune) bool {
							return r == '/' || r == '\\' || r == ' '
						})
						if len(tokens) > 0 {
							sr := f.FileSearch(context.Background(), ParsedQuery{FuzzyParts: tokens}, 0, 3)
							if len(sr.Items) > 0 {
								var cands []string
								for _, item := range sr.Items {
									cands = append(cands, item.File.RelPath)
								}
								hint := fmt.Sprintf("\n\n[FFF fuzzy path suggestion — did you mean: %s]", strings.Join(cands, ", "))
								patched := append([]ai.ContentBlock(nil), ev.Content...)
								if len(patched) > 0 && patched[len(patched)-1].Type == ai.ContentText {
									patched[len(patched)-1].Text += hint
								} else {
									patched = append(patched, ai.TextBlock(strings.TrimSpace(hint)))
								}
								return &extensions.ToolResultPatch{Content: patched}, nil
							}
						}
					}
				}
			}

		case "bash", "powershell":
			// Shell commands may create/delete/checkout files or alter git status -> mark index for lazy refresh!
			if f := e.Finder(); f != nil {
				f.MarkStale()
			}
		}
		return nil, nil
	})
}

func containsRegexMeta(s string) bool {
	return strings.ContainsAny(s, `.*+?^${}()|[]\`)
}

func intParam(params map[string]any, key string, def int) int {
	v, ok := params[key]
	if !ok || v == nil {
		return def
	}
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	case int64:
		return int(n)
	}
	return def
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func extractResultText(blocks []ai.ContentBlock) string {
	var sb strings.Builder
	for _, b := range blocks {
		if b.Type == ai.ContentText && b.Text != "" {
			if sb.Len() > 0 {
				sb.WriteByte('\n')
			}
			sb.WriteString(b.Text)
		}
	}
	return sb.String()
}


// Package toolsearch implements Pi's Okapi BM25 tool discovery ranker and the
// "tool_search" dynamic loader for deferred/codemode tools
// (matching @earendil-works/pi-codemode/ranking + extensions/tool-search v1.9.0).
package toolsearch

import (
	"context"
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"sort"
	"strings"
	"unicode"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
)

const (
	ToolName     = "tool_search"
	DefaultLimit = 8

	nameWeight      = 3.0
	namespaceWeight = 0.5
)

// Description matches Pi's exact TOOL_SEARCH_DESCRIPTION.
const Description = "# Tool discovery\n\nSearches over deferred tool metadata with BM25 and exposes matching tools for the next model call.\n\nSome of the tools, such as tools of MCP servers, may not have been provided to you upfront, and you should use this tool (`tool_search`) to search for the required tools. For MCP tool discovery, always use `tool_search`."

var stopWords = map[string]bool{
	"a": true, "an": true, "and": true, "are": true, "as": true, "at": true,
	"be": true, "by": true, "for": true, "from": true, "in": true, "is": true,
	"it": true, "of": true, "on": true, "or": true, "that": true, "the": true,
	"this": true, "to": true, "with": true,
}

var (
	camelLowerUpper = regexp.MustCompile(`([a-z0-9])([A-Z])`)
	camelAcronym    = regexp.MustCompile(`([A-Z]+)([A-Z][a-z])`)
	identNormRe     = regexp.MustCompile(`[^a-z0-9_$]`)
)

func stem(term string) string {
	n := len(term)
	if n > 4 && strings.HasSuffix(term, "ies") {
		return term[:n-3] + "y"
	}
	if n > 4 && (strings.HasSuffix(term, "ches") || strings.HasSuffix(term, "shes") ||
		strings.HasSuffix(term, "sses") || strings.HasSuffix(term, "xes") || strings.HasSuffix(term, "zes")) {
		return term[:n-2]
	}
	if n > 3 && strings.HasSuffix(term, "s") && !strings.HasSuffix(term, "ss") {
		return term[:n-1]
	}
	return term
}

func isASCIIAlphaNum(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
			return false
		}
	}
	return len(s) > 0
}

func isCJKRune(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul)
}

// Tokenize splits camelCase and non-word characters, segments spaceless CJK runes,
// drops English stop words, and stems ASCII terms (matching pi-codemode v1.9.0 tokenize).
func Tokenize(text string) []string {
	s := camelLowerUpper.ReplaceAllString(text, "$1 $2")
	s = camelAcronym.ReplaceAllString(s, "$1 $2")
	s = strings.ToLower(s)

	var rawWords []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			rawWords = append(rawWords, cur.String())
			cur.Reset()
		}
	}
	for _, r := range s {
		if isCJKRune(r) {
			flush()
			rawWords = append(rawWords, string(r))
			continue
		}
		if unicode.IsLetter(r) || unicode.IsNumber(r) || unicode.IsMark(r) {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()

	var out []string
	for _, w := range rawWords {
		if w == "" || stopWords[w] {
			continue
		}
		if isASCIIAlphaNum(w) {
			out = append(out, stem(w))
		} else {
			out = append(out, w)
		}
	}
	return out
}

func appendSchemaText(schema, root any, parts *[]string, seen map[string]bool) {
	m, ok := schema.(map[string]any)
	if !ok || m == nil {
		return
	}
	if ref, ok := m["$ref"].(string); ok && ref != "" {
		if !seen[ref] {
			seen[ref] = true
			if target := ai.ResolveSchemaRef(ref, root); target != nil {
				appendSchemaText(target, root, parts, seen)
			}
		}
	}
	if desc, ok := m["description"].(string); ok && desc != "" {
		*parts = append(*parts, desc)
	}
	if props, ok := m["properties"].(map[string]any); ok {
		keys := make([]string, 0, len(props))
		for k := range props {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			*parts = append(*parts, k)
			appendSchemaText(props[k], root, parts, seen)
		}
	}
	appendSchemaText(m["items"], root, parts, seen)
	for _, k := range []string{"anyOf", "oneOf", "allOf"} {
		if arr, ok := m[k].([]any); ok {
			for _, item := range arr {
				appendSchemaText(item, root, parts, seen)
			}
		}
	}
}

// ToolSearchText builds the searchable text of a tool's description and parameters (following local $refs).
func ToolSearchText(description string, inputSchema map[string]any) string {
	parts := []string{description}
	appendSchemaText(inputSchema, inputSchema, &parts, make(map[string]bool))
	var nonEmpty []string
	for _, p := range parts {
		if strings.TrimSpace(p) != "" {
			nonEmpty = append(nonEmpty, p)
		}
	}
	return strings.Join(nonEmpty, " ")
}

// Document represents searchable metadata for a single tool.
// NamespaceText should be omitted when searching within a single namespace so shared namespace words
// do not match every candidate equally (matching pi-codemode v1.9.0 searchCatalog).
type Document struct {
	Name          string
	Text          string
	NamespaceText string
}

// CreateDocument constructs a searchable Document from tool metadata and its namespace.
func CreateDocument(tool agent.Tool) Document {
	return CreateDocumentWithNamespace(tool, true)
}

// CreateDocumentWithNamespace constructs a searchable Document, optionally omitting NamespaceText
// when ranking within a specific namespace.
func CreateDocumentWithNamespace(tool agent.Tool, includeNamespace bool) Document {
	nsText := ""
	if includeNamespace && tool.Namespace != nil {
		nsParts := []string{tool.Namespace.Name, tool.Namespace.Description, tool.Namespace.Instructions}
		nsText = strings.TrimSpace(strings.Join(nsParts, " "))
	}
	return Document{
		Name:          tool.Name,
		Text:          ToolSearchText(tool.Description, tool.Parameters),
		NamespaceText: nsText,
	}
}

func normalizeExactName(name string) string {
	return identNormRe.ReplaceAllString(strings.ToLower(strings.TrimSpace(name)), "_")
}

func isExactNameQuery(exactQuery, docName string) bool {
	if exactQuery == "" {
		return false
	}
	norm := normalizeExactName(docName)
	return norm == exactQuery || strings.HasSuffix(norm, "__"+exactQuery)
}

// Match holds a ranked BM25 result.
type Match struct {
	Name    string
	Score   float64
	Covered int
	Exact   bool
}

// Ranker implements Pi 1.9.0's field-weighted Okapi BM25 ranking over tool documents.
type Ranker struct {
	K1 float64
	B  float64
}

// NewRanker creates a Ranker with Pi's default parameters (k1=1.2, b=0.75).
func NewRanker() *Ranker {
	return &Ranker{K1: 1.2, B: 0.75}
}

type indexedDoc struct {
	name           string
	nameTerms      map[string]bool
	localNameTerms []string
	textCounts     map[string]int
	textLength     int
	namespaceTerms map[string]bool
}

func indexDocument(d Document) indexedDoc {
	textCounts := make(map[string]int)
	textLen := 0
	for _, t := range Tokenize(d.Text) {
		textCounts[t]++
		textLen++
	}
	nameTerms := make(map[string]bool)
	for _, t := range Tokenize(d.Name) {
		nameTerms[t] = true
	}
	segs := strings.Split(d.Name, "__")
	lastSeg := segs[len(segs)-1]
	seenLocal := make(map[string]bool)
	var localTerms []string
	for _, t := range Tokenize(lastSeg) {
		if !seenLocal[t] {
			seenLocal[t] = true
			localTerms = append(localTerms, t)
		}
	}
	nsTerms := make(map[string]bool)
	if d.NamespaceText != "" {
		for _, t := range Tokenize(d.NamespaceText) {
			nsTerms[t] = true
		}
	}
	return indexedDoc{
		name:           d.Name,
		nameTerms:      nameTerms,
		localNameTerms: localTerms,
		textCounts:     textCounts,
		textLength:     textLen,
		namespaceTerms: nsTerms,
	}
}

// Rank scores documents against query and returns up to limit positive matches (exact -> covered -> score -> doc order).
func (r *Ranker) Rank(query string, docs []Document, limit int) []Match {
	rawTerms := Tokenize(query)
	var queryTerms []string
	querySet := make(map[string]bool, len(rawTerms))
	for _, t := range rawTerms {
		if !querySet[t] {
			querySet[t] = true
			queryTerms = append(queryTerms, t)
		}
	}
	if len(queryTerms) == 0 || len(docs) == 0 || limit <= 0 {
		return nil
	}

	indexed := make([]indexedDoc, len(docs))
	totalLen := 0
	for i, d := range docs {
		indexed[i] = indexDocument(d)
		totalLen += indexed[i].textLength
	}
	avgLen := float64(totalLen) / float64(len(indexed))
	if avgLen == 0 {
		avgLen = 1
	}

	idf := make(map[string]float64, len(queryTerms))
	nDocs := float64(len(indexed))
	fullNameBonus := 0.0
	for _, term := range queryTerms {
		freq := 0.0
		for i := range indexed {
			if indexed[i].nameTerms[term] || indexed[i].textCounts[term] > 0 || indexed[i].namespaceTerms[term] {
				freq++
			}
		}
		val := math.Log(1.0 + (nDocs-freq+0.5)/(freq+0.5))
		idf[term] = val
		fullNameBonus += val
	}

	exactQuery := normalizeExactName(query)
	var matches []Match
	for _, doc := range indexed {
		norm := r.K1 * (1.0 - r.B + r.B*(float64(doc.textLength)/avgLen))
		score := 0.0
		covered := 0
		for _, term := range queryTerms {
			count := float64(doc.textCounts[term])
			weight := 0.0
			if doc.nameTerms[term] {
				weight += nameWeight
			}
			if doc.namespaceTerms[term] {
				weight += namespaceWeight
			}
			if count > 0 {
				weight += (count * (r.K1 + 1.0)) / (count + norm)
			}
			if weight > 0 {
				covered++
			}
			score += idf[term] * weight
		}
		if score == 0 {
			continue
		}
		if len(doc.localNameTerms) > 0 {
			allLocal := true
			for _, lt := range doc.localNameTerms {
				if !querySet[lt] {
					allLocal = false
					break
				}
			}
			if allLocal {
				score += fullNameBonus
			}
		}
		matches = append(matches, Match{
			Name:    doc.name,
			Score:   score,
			Covered: covered,
			Exact:   isExactNameQuery(exactQuery, doc.name),
		})
	}

	sort.SliceStable(matches, func(i, j int) bool {
		if matches[i].Exact != matches[j].Exact {
			return matches[i].Exact
		}
		if matches[i].Covered != matches[j].Covered {
			return matches[i].Covered > matches[j].Covered
		}
		return matches[i].Score > matches[j].Score
	})
	if len(matches) > limit {
		matches = matches[:limit]
	}
	return matches
}

// RegistryAccess abstracts reading all tools and activating matched tools on the session.
type RegistryAccess struct {
	GetAllTools    func() []agent.Tool
	GetActiveNames func() []string
	ActivateTools  func(names []string)
}

// IsSearchable reports whether a tool's exposure makes it discoverable via tool_search.
func IsSearchable(exp agent.ToolExposure) bool {
	return exp == agent.ExposureCodemode || exp == agent.ExposureDeferred
}

// NewTool creates the "tool_search" agent.Tool wired to reg.
func NewTool(reg RegistryAccess) agent.Tool {
	return agent.Tool{
		Name:          ToolName,
		Label:         ToolName,
		Description:   Description,
		PromptSnippet: "Search for tools that are not loaded yet and load the matches",
		Exposure:      agent.ExposureModelOnly,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{"type": "string", "description": "Search query for deferred tools."},
				"limit": map[string]any{"type": "number", "description": fmt.Sprintf("Maximum number of tools to return. Defaults to %d.", DefaultLimit)},
			},
			"required": []any{"query"},
		},
		Execute: func(_ context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			query, _ := params["query"].(string)
			if strings.TrimSpace(query) == "" {
				return agent.ToolResult{}, errors.New("query must not be empty")
			}
			limit := DefaultLimit
			if rawLim, ok := params["limit"]; ok && rawLim != nil {
				switch lv := rawLim.(type) {
				case float64:
					if lv != math.Trunc(lv) || lv <= 0 {
						return agent.ToolResult{}, errors.New("limit must be a positive integer")
					}
					limit = int(lv)
				case int:
					if lv <= 0 {
						return agent.ToolResult{}, errors.New("limit must be a positive integer")
					}
					limit = lv
				}
			}

			var candidates []agent.Tool
			byName := make(map[string]agent.Tool)
			if reg.GetAllTools != nil && reg.GetActiveNames != nil {
				active := reg.GetActiveNames()
				for _, t := range reg.GetAllTools() {
					// Skip tools whose parameter names providers reject (e.g. MCP tools demoted off direct).
					if IsSearchable(t.Exposure) && !slices.Contains(active, t.Name) && ai.IsToolSchemaDeclarable(t.Parameters) {
						candidates = append(candidates, t)
						byName[t.Name] = t
					}
				}
			}

			docs := make([]Document, len(candidates))
			for i, c := range candidates {
				docs[i] = CreateDocument(c)
			}
			matches := NewRanker().Rank(query, docs, limit)
			if len(matches) == 0 {
				return agent.ToolResult{
					Content: []ai.ContentBlock{ai.TextBlock("No matching tools found.")},
					Details: map[string]any{"loaded": []string{}},
				}, nil
			}

			loadedNames := make([]string, len(matches))
			var lines []string
			for i, m := range matches {
				loadedNames[i] = m.Name
				firstLine := strings.Split(strings.TrimSpace(byName[m.Name].Description), "\n")[0]
				firstLine = strings.TrimRight(firstLine, "\r")
				lines = append(lines, fmt.Sprintf("- %s: %s", m.Name, firstLine))
			}
			if reg.ActivateTools != nil {
				reg.ActivateTools(loadedNames)
			}
			plural := "s"
			if len(matches) == 1 {
				plural = ""
			}
			text := fmt.Sprintf("Loaded %d tool%s. They are available from your next call:\n%s",
				len(matches), plural, strings.Join(lines, "\n"))
			return agent.ToolResult{
				Content: []ai.ContentBlock{ai.TextBlock(text)},
				Details: map[string]any{"loaded": loadedNames},
			}, nil
		},
	}
}

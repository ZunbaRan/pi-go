// Package toolsearch implements Pi's Okapi BM25 tool discovery ranker and the
// "tool_search" dynamic loader for deferred/codemode tools
// (matching @earendil-works/pi-coding-agent/extensions/tool-search v1.7.0).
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

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
)

const (
	ToolName     = "tool_search"
	DefaultLimit = 8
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
	nonAlphaNum     = regexp.MustCompile(`[^a-z0-9]+`)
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

// Tokenize splits camelCase and non-alphanumerics, drops stop words, and stems terms.
func Tokenize(text string) []string {
	s := camelLowerUpper.ReplaceAllString(text, "$1 $2")
	s = camelAcronym.ReplaceAllString(s, "$1 $2")
	s = strings.ToLower(s)
	parts := nonAlphaNum.Split(s, -1)
	var out []string
	for _, p := range parts {
		if p == "" || stopWords[p] {
			continue
		}
		out = append(out, stem(p))
	}
	return out
}

func appendSchemaText(schema any, parts *[]string) {
	m, ok := schema.(map[string]any)
	if !ok || m == nil {
		return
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
			appendSchemaText(props[k], parts)
		}
	}
	appendSchemaText(m["items"], parts)
	for _, k := range []string{"anyOf", "oneOf", "allOf"} {
		if arr, ok := m[k].([]any); ok {
			for _, item := range arr {
				appendSchemaText(item, parts)
			}
		}
	}
}

// Document represents searchable metadata for a single tool.
type Document struct {
	Name string
	Text string
}

// CreateDocument constructs a searchable Document from tool metadata and namespace.
func CreateDocument(tool agent.Tool) Document {
	parts := []string{
		tool.Name,
		strings.ReplaceAll(tool.Name, "_", " "),
		tool.Description,
	}
	appendSchemaText(tool.Parameters, &parts)
	if tool.Namespace != nil {
		parts = append(parts, tool.Namespace.Name, tool.Namespace.Description, tool.Namespace.Instructions)
	}
	var nonEmpty []string
	for _, p := range parts {
		if strings.TrimSpace(p) != "" {
			nonEmpty = append(nonEmpty, p)
		}
	}
	return Document{
		Name: tool.Name,
		Text: strings.Join(nonEmpty, " "),
	}
}

// Match holds a ranked BM25 result.
type Match struct {
	Name  string
	Score float64
}

// Ranker implements Okapi BM25 ranking over tool documents.
type Ranker struct {
	K1 float64
	B  float64
}

// NewRanker creates a Ranker with Pi's default parameters (k1=1.2, b=0.75).
func NewRanker() *Ranker {
	return &Ranker{K1: 1.2, B: 0.75}
}

// Rank scores documents against query and returns up to limit positive matches.
func (r *Ranker) Rank(query string, docs []Document, limit int) []Match {
	rawTerms := Tokenize(query)
	var queryTerms []string
	seen := make(map[string]bool, len(rawTerms))
	for _, t := range rawTerms {
		if !seen[t] {
			seen[t] = true
			queryTerms = append(queryTerms, t)
		}
	}
	if len(queryTerms) == 0 || len(docs) == 0 || limit <= 0 {
		return nil
	}

	termCounts := make([]map[string]int, len(docs))
	lengths := make([]int, len(docs))
	totalLen := 0
	for i, doc := range docs {
		counts := make(map[string]int)
		toks := Tokenize(doc.Text)
		for _, tok := range toks {
			counts[tok]++
		}
		termCounts[i] = counts
		lengths[i] = len(toks)
		totalLen += len(toks)
	}
	avgLen := float64(totalLen) / float64(len(docs))
	if avgLen == 0 {
		avgLen = 1
	}

	idf := make(map[string]float64, len(queryTerms))
	nDocs := float64(len(docs))
	for _, term := range queryTerms {
		freq := 0.0
		for _, counts := range termCounts {
			if counts[term] > 0 {
				freq++
			}
		}
		idf[term] = math.Log(1.0 + (nDocs-freq+0.5)/(freq+0.5))
	}

	var matches []Match
	for i, doc := range docs {
		score := 0.0
		for _, term := range queryTerms {
			c := termCounts[i][term]
			if c == 0 {
				continue
			}
			fc := float64(c)
			norm := r.K1 * (1.0 - r.B + r.B*(float64(lengths[i])/avgLen))
			score += idf[term] * ((fc * (r.K1 + 1.0)) / (fc + norm))
		}
		if score > 0 {
			matches = append(matches, Match{Name: doc.Name, Score: score})
		}
	}

	sort.SliceStable(matches, func(i, j int) bool {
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
					if IsSearchable(t.Exposure) && !slices.Contains(active, t.Name) {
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

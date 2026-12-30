package codemode

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/toolsearch"
)

// CodemodeDescription is Pi's static, prefix-cache-stable CODEMODE_DESCRIPTION. Since Pi 1.11.0 it
// says that scripts have no Node or browser APIs, so models stop calling them in scripts.
// Dynamic tool and namespace listings live in the `codemode` system prompt section via CreateCodemodeSection.
const CodemodeDescription = "Run JavaScript in a sandbox: the input is the raw body of an async function (not JSON, no code fence). Tools are `await tools.<name>(args)`: the tools you are offered, and the tools and namespaces in the `codemode` section. Calls resolve to JSON values, or text for tools without an output type, and reject on failure, unless a tool with an output type resolves with a value reporting it (check its fields). Only what you `return` or `text()` comes back, so filter, join and count inside the script. Scripts have no Node or browser APIs (no `process`, `require`, `fs`, `fetch` or timers): reach files, commands and the network through tools.\n" +
	"Before first use, `return await api(...)` shows APIs: a namespace (signatures, or its tool names when it is large), tools by name (with their whole documentation), or `{ query: \"what you want to do\", namespace? }` to search. Ask for everything you need in one call; \"…\" marks text cut short.\n" +
	"Also: `console.log()`, `image(dataUrlOrImageBlock)`, `exit()`, `store(key, value)`/`load(key)` across calls, an optional first line `// @options: {\"max_output_tokens\": 10000, \"timeout_ms\": 60000}` (scripts stop after 120000 ms by default)."

const (
	charsPerToken        = 4
	namespaceLinesChars  = 4096
	apiSearchLimit       = 6
	fullSearchHits       = 2
	namespaceBudgetChars = 6000
	instructionsMaxChars = 400
	hitDescriptionChars  = 600
	noteSummaryChars     = 120
	outlineDepthLimit    = 2
	maxNameMatches       = 5
)

var (
	discoveryGlobalsScriptRe = regexp.MustCompile(`\b(api\s*\(|(searchTools|describeNamespace|describeTool|ALL_TOOLS)\b)`)
	dottedChainRe            = regexp.MustCompile(`\w+(?:\s*\.\s*\w+)*`)
	dottedSepRe              = regexp.MustCompile(`\s*\.\s*`)
	multiSpaceRe             = regexp.MustCompile(`\s+`)
)

// BuildDescription returns the static model-facing `codemode` tool description.
// Kept with the historical signature for backward compatibility; dynamic listings now render via CreateCodemodeSection.
func BuildDescription(_ []agent.Tool, _ int) string {
	return CodemodeDescription
}

// CatalogTool describes one tool entry inside a Codemode discovery Catalog.
type CatalogTool struct {
	Name         string
	Description  string
	InputSchema  map[string]any
	OutputSchema map[string]any
	Namespace    string
}

// Catalog holds the tools and namespaces queried by `api()`, `searchTools()`, `describeTool()`,
// `describeNamespace()`, and `CodemodeSection()`.
type Catalog struct {
	Tools      []CatalogTool
	Namespaces []agent.ToolNamespace
}

// BuildCatalog constructs a Catalog from a slice of callable agent.Tools.
func BuildCatalog(tools []agent.Tool) Catalog {
	var cat Catalog
	nsSeen := make(map[string]bool)
	for _, t := range tools {
		if t.Name == ToolName {
			continue
		}
		outSchema := t.OutputSchema
		if len(outSchema) == 0 {
			outSchema = map[string]any{"type": "string"}
		}
		nsName := ""
		if t.Namespace != nil && t.Namespace.Name != "" {
			nsName = t.Namespace.Name
			if !nsSeen[nsName] {
				nsSeen[nsName] = true
				cat.Namespaces = append(cat.Namespaces, *t.Namespace)
			}
		}
		cat.Tools = append(cat.Tools, CatalogTool{
			Name:         t.Name,
			Description:  toolDescriptionWithGuidelines(t.Description, t.PromptGuidelines),
			InputSchema:  t.Parameters,
			OutputSchema: outSchema,
			Namespace:    nsName,
		})
	}
	return cat
}

type sectionEntry struct {
	name string
	text string
	cost int
}

// CodemodeSection renders the `codemode` system prompt section matching pi-codemode v1.9.0 codemodeSection.
func CodemodeSection(catalog Catalog, budget int, inline map[string]bool) string {
	if len(catalog.Tools) == 0 && len(catalog.Namespaces) == 0 {
		return ""
	}
	namespaces := append([]agent.ToolNamespace(nil), catalog.Namespaces...)
	sort.Slice(namespaces, func(i, j int) bool { return namespaces[i].Name < namespaces[j].Name })

	var ungrouped []sectionEntry
	groups := make(map[string][]sectionEntry, len(namespaces))
	hasNS := make(map[string]bool, len(namespaces))
	for _, ns := range namespaces {
		hasNS[ns.Name] = true
	}

	for _, ct := range catalog.Tools {
		id := ToIdentifier(ct.Name)
		heading := fmt.Sprintf("### `%s`", id)
		if id != ct.Name {
			heading = fmt.Sprintf("### `%s` (`%s`)", id, ct.Name)
		}
		sample := RenderToolSample(agent.Tool{
			Name:         ct.Name,
			Description:  ct.Description,
			Parameters:   ct.InputSchema,
			OutputSchema: ct.OutputSchema,
		})
		txt := heading + "\n" + strings.TrimSpace(sample)
		entry := sectionEntry{
			name: ct.Name,
			text: txt,
			cost: int(math.Ceil(float64(len(txt)) / float64(charsPerToken))),
		}
		if ct.Namespace != "" && hasNS[ct.Namespace] {
			groups[ct.Namespace] = append(groups[ct.Namespace], entry)
		} else {
			ungrouped = append(ungrouped, entry)
		}
	}

	filterNonInline := func(entries []sectionEntry) []sectionEntry {
		var out []sectionEntry
		for _, e := range entries {
			if !inline[e.name] {
				out = append(out, e)
			}
		}
		return out
	}

	budgetedGroups := make([][]sectionEntry, 0, 1+len(namespaces))
	budgetedGroups = append(budgetedGroups, filterNonInline(ungrouped))
	for _, ns := range namespaces {
		budgetedGroups = append(budgetedGroups, filterNonInline(groups[ns.Name]))
	}
	shown := selectDeclarations(budgetedGroups, budget)
	for k, v := range inline {
		if v {
			shown[k] = true
		}
	}

	declarationsOf := func(entries []sectionEntry) []string {
		var out []string
		for _, e := range entries {
			if shown[e.name] {
				out = append(out, "\n"+e.text+"\n")
			}
		}
		return out
	}

	lines := declarationsOf(ungrouped)
	var unlisted []string
	for _, e := range ungrouped {
		if !shown[e.name] {
			unlisted = append(unlisted, ToIdentifier(e.name))
		}
	}
	if len(unlisted) > 0 {
		lines = append(lines, "Tools scripts can call: "+strings.Join(unlisted, ", "))
	}
	if len(namespaces) > 0 {
		lines = append(lines, `Namespaces of tools scripts can call; a namespace is not a tool, api("<namespace>") shows its tools:`)
	}

	namesChars := 0
	for _, ns := range namespaces {
		namesChars += len(ns.Name) + 3
	}
	denom := max(1, len(namespaces))
	perLine := (namespaceLinesChars-namesChars)/denom - 2

	for _, ns := range namespaces {
		whole := strings.TrimSpace(multiSpaceRe.ReplaceAllString(ns.Description, " "))
		summary := ""
		if utf8.RuneCountInString(whole) <= perLine {
			summary = whole
		} else if perLine > 1 {
			runes := []rune(whole)
			summary = strings.TrimRight(string(runes[:perLine-1]), " \t") + "…"
		}
		head := "- " + ns.Name
		if summary != "" {
			head += ": " + summary
		}
		lines = append(lines, head)
		lines = append(lines, declarationsOf(groups[ns.Name])...)
	}
	return strings.Join(lines, "\n")
}

func selectDeclarations(groups [][]sectionEntry, budget int) map[string]bool {
	shown := make(map[string]bool)
	if budget <= 0 {
		return shown
	}
	queues := make([][]sectionEntry, 0, len(groups))
	for _, g := range groups {
		if len(g) == 0 {
			continue
		}
		q := append([]sectionEntry(nil), g...)
		sort.SliceStable(q, func(i, j int) bool { return q[i].cost < q[j].cost })
		queues = append(queues, q)
	}
	remaining := budget
	for len(queues) > 0 {
		var nextQueues [][]sectionEntry
		for _, q := range queues {
			if len(q) == 0 || q[0].cost > remaining {
				continue
			}
			remaining -= q[0].cost
			shown[q[0].name] = true
			if len(q) > 1 {
				nextQueues = append(nextQueues, q[1:])
			}
		}
		queues = nextQueues
	}
	return shown
}

// CreateCodemodeSection builds the `codemode` prompt section for allTools given active tool names,
// mode ("on" or "only"), and inlineBudget (matching extensions/codemode v1.9.0 createCodemodeSection).
func CreateCodemodeSection(allTools []agent.Tool, active map[string]bool, mode string, budget int) string {
	isHiddenDirect := func(t agent.Tool) bool {
		exp := t.Exposure
		if exp == "" {
			exp = agent.ExposureDirect
		}
		return mode == "only" && exp == agent.ExposureDirect && active[t.Name]
	}

	var listed []agent.Tool
	for _, t := range allTools {
		if t.Name == ToolName {
			continue
		}
		if t.Exposure == agent.ExposureCodemode || t.Exposure == agent.ExposureDeferred || isHiddenDirect(t) {
			listed = append(listed, t)
		}
	}
	if len(listed) == 0 {
		return ""
	}

	var cat Catalog
	nsSeen := make(map[string]bool)
	inline := make(map[string]bool)
	for _, t := range listed {
		if t.Namespace != nil && t.Namespace.Name != "" && !nsSeen[t.Namespace.Name] {
			nsSeen[t.Namespace.Name] = true
			cat.Namespaces = append(cat.Namespaces, *t.Namespace)
		}
		if t.Exposure == agent.ExposureDeferred {
			continue
		}
		outSchema := t.OutputSchema
		if len(outSchema) == 0 {
			outSchema = map[string]any{"type": "string"}
		}
		nsName := ""
		if t.Namespace != nil {
			nsName = t.Namespace.Name
		}
		cat.Tools = append(cat.Tools, CatalogTool{
			Name:         t.Name,
			Description:  toolDescriptionWithGuidelines(t.Description, t.PromptGuidelines),
			InputSchema:  t.Parameters,
			OutputSchema: outSchema,
			Namespace:    nsName,
		})
		if isHiddenDirect(t) {
			inline[t.Name] = true
		}
	}
	return CodemodeSection(cat, budget, inline)
}

// OfferedToolsLine builds a one-line summary of non-text return types for offered tools.
func OfferedToolsLine(tools []agent.Tool) string {
	var shapes []string
	byShape := make(map[string][]string)
	for _, t := range tools {
		shape := DescribeToolOutput(t.Name, t.OutputSchema)
		if shape == "" {
			continue
		}
		if _, exists := byShape[shape]; !exists {
			shapes = append(shapes, shape)
		}
		byShape[shape] = append(byShape[shape], fmt.Sprintf("`tools.%s()`", ToIdentifier(t.Name)))
	}
	if len(shapes) == 0 {
		return ""
	}
	parts := make([]string, len(shapes))
	for i, s := range shapes {
		parts[i] = fmt.Sprintf("%s to %s", strings.Join(byShape[s], ", "), s)
	}
	return fmt.Sprintf("In scripts, the tools you are offered resolve to text, except: %s.", strings.Join(parts, "; "))
}

// GetScriptReach inspects raw JS code to determine which tools/namespaces the script may call
// (matching extensions/codemode v1.9.0 getScriptReach).
func GetScriptReach(code string) (reachAll bool, tokens []string) {
	if code == "" {
		return false, nil
	}
	if discoveryGlobalsScriptRe.MatchString(code) {
		return true, nil
	}
	chains := dottedChainRe.FindAllString(code, -1)
	out := make([]string, len(chains))
	for i, ch := range chains {
		out[i] = dottedSepRe.ReplaceAllString(ch, "__")
	}
	return false, out
}

func looseName(name string) string {
	replaced := strings.NewReplacer(".", "__", "/", "__").Replace(strings.TrimSpace(name))
	low := strings.ToLower(ToIdentifier(replaced))
	return strings.TrimPrefix(low, "mcp__")
}

func findNamespaces(catalog Catalog, name string) []agent.ToolNamespace {
	wanted := looseName(name)
	if wanted == "" {
		return nil
	}
	var out []agent.ToolNamespace
	for _, ns := range catalog.Namespaces {
		matched := looseName(ns.Name) == wanted
		if !matched {
			for _, alias := range ns.Aliases {
				if looseName(alias) == wanted {
					matched = true
					break
				}
			}
		}
		if matched {
			out = append(out, ns)
		}
	}
	return out
}

func findCatalogTools(catalog Catalog, name string) []CatalogTool {
	wanted := looseName(name)
	if wanted == "" {
		return nil
	}
	var named []CatalogTool
	for _, t := range catalog.Tools {
		if looseName(t.Name) == wanted {
			named = append(named, t)
		}
	}
	if len(named) > 0 {
		return named
	}
	var prefixed []CatalogTool
	for _, t := range catalog.Tools {
		if t.Namespace != "" && wanted == looseName(t.Namespace)+"__"+looseName(t.Name) {
			prefixed = append(prefixed, t)
		}
	}
	if len(prefixed) > 0 {
		return prefixed
	}
	var suffixed []CatalogTool
	for _, t := range catalog.Tools {
		if strings.HasSuffix(looseName(t.Name), "__"+wanted) {
			suffixed = append(suffixed, t)
			if len(suffixed) >= maxNameMatches {
				break
			}
		}
	}
	return suffixed
}

// SearchCatalog ranks catalog tools against query using Pi 1.9.0's field-weighted BM25 ranker.
// When within is non-empty, NamespaceText is omitted so shared namespace terms do not dilute scores.
func SearchCatalog(catalog Catalog, query string, limit int, within []agent.ToolNamespace) []CatalogTool {
	nsByName := make(map[string]agent.ToolNamespace, len(catalog.Namespaces))
	for _, ns := range catalog.Namespaces {
		nsByName[ns.Name] = ns
	}
	var pool []CatalogTool
	if within == nil {
		pool = catalog.Tools
	} else {
		allowed := make(map[string]bool, len(within))
		for _, ns := range within {
			allowed[ns.Name] = true
		}
		for _, t := range catalog.Tools {
			if allowed[t.Namespace] {
				pool = append(pool, t)
			}
		}
	}

	docs := make([]toolsearch.Document, len(pool))
	byName := make(map[string]CatalogTool, len(pool))
	for i, t := range pool {
		byName[t.Name] = t
		nsText := ""
		if within == nil && t.Namespace != "" {
			if ns, ok := nsByName[t.Namespace]; ok {
				nsText = strings.TrimSpace(strings.Join([]string{ns.Name, ns.Description, ns.Instructions}, " "))
			}
		}
		docs[i] = toolsearch.Document{
			Name:          t.Name,
			Text:          toolsearch.ToolSearchText(t.Description, t.InputSchema),
			NamespaceText: nsText,
		}
	}
	ranked := toolsearch.NewRanker().Rank(query, docs, limit)
	out := make([]CatalogTool, 0, len(ranked))
	for _, m := range ranked {
		if ct, ok := byName[m.Name]; ok {
			out = append(out, ct)
		}
	}
	return out
}

func flattenSpreadArgs(args []any) []any {
	var out []any
	for _, a := range args {
		if sub, ok := a.([]any); ok {
			out = append(out, sub...)
		} else {
			out = append(out, a)
		}
	}
	return out
}

// AnswerAPI answers a script's `await api(...args)` call with compact TypeScript signatures,
// namespace views, or ranked search hits (matching pi-codemode v1.9.0 answerApi).
func AnswerAPI(catalog Catalog, rawArgs []any) string {
	args := flattenSpreadArgs(rawArgs)
	ans := newAPIAnswer(catalog)
	for _, arg := range args {
		if m, ok := arg.(map[string]any); ok && m != nil {
			query, _ := m["query"].(string)
			query = strings.TrimSpace(query)
			nsName, hasNS := m["namespace"].(string)
			limit := apiSearchLimit
			if lNum, ok := asNumber(m["limit"]); ok && lNum > 0 {
				limit = int(math.Ceil(lNum))
			}
			switch {
			case query != "":
				var nsPtr *string
				if hasNS {
					nsPtr = &nsName
				}
				ans.search(query, nsPtr, limit)
			case hasNS:
				ans.namespace(nsName)
			default:
				ans.line("// api() takes tool and namespace names, { query, namespace?, limit? } and { namespace }")
			}
			continue
		}
		if arg == nil {
			continue
		}
		name := fmt.Sprintf("%v", arg)
		namespaces := findNamespaces(catalog, name)
		if len(namespaces) > 0 {
			for _, ns := range namespaces {
				ans.namespaceView(ns)
			}
			continue
		}
		tools := findCatalogTools(catalog, name)
		if len(tools) > 0 {
			ans.tools(tools)
		} else {
			ans.line(fmt.Sprintf(`// no namespace or tool named %q; searching instead`, name))
			ans.search(name, nil, apiSearchLimit)
		}
	}
	return ans.text()
}

type apiAnswer struct {
	catalog Catalog
	blocks  []string
	headers map[string]bool
	types   *apiTypeWriter
}

func newAPIAnswer(cat Catalog) *apiAnswer {
	return &apiAnswer{
		catalog: cat,
		headers: make(map[string]bool),
		types:   newAPITypeWriter(),
	}
}

func (a *apiAnswer) line(txt string) {
	a.blocks = append(a.blocks, txt)
}

func (a *apiAnswer) toolsOf(ns agent.ToolNamespace) []CatalogTool {
	var out []CatalogTool
	for _, t := range a.catalog.Tools {
		if t.Namespace == ns.Name {
			out = append(out, t)
		}
	}
	return out
}

func (a *apiAnswer) namespace(name string) {
	namespaces := findNamespaces(a.catalog, name)
	if len(namespaces) == 0 {
		a.line(fmt.Sprintf(`// no namespace named %q`, name))
	}
	for _, ns := range namespaces {
		a.namespaceView(ns)
	}
}

func (a *apiAnswer) namespaceView(ns agent.ToolNamespace) {
	if a.fitting(ns, "full") || a.fitting(ns, "summary") {
		return
	}
	tools := a.toolsOf(ns)
	hdr := a.header(ns.Name)
	prefix := ns.Name + "__"
	names := make([]string, len(tools))
	allPrefixed := len(tools) > 0
	for i, t := range tools {
		if strings.HasPrefix(t.Name, prefix) {
			names[i] = t.Name[len(prefix):]
		} else {
			names[i] = t.Name
			allPrefixed = false
		}
	}
	called := ""
	if allPrefixed {
		called = fmt.Sprintf(", called as tools.%s<name>(args)", ToIdentifier(prefix))
	}
	var examples []string
	for i := 0; i < len(names) && i < 2; i++ {
		examples = append(examples, marshalJSONLiteral(names[i]))
	}
	var parts []string
	if hdr != "" {
		parts = append(parts, hdr)
	}
	parts = append(parts, fmt.Sprintf(`// %d tools%s. Signatures, several names at once: api(%s); search: api({ query: "what you want to do", namespace: %q }).`,
		len(tools), called, strings.Join(examples, ", "), ns.Name))
	parts = append(parts, strings.Join(names, ", "))
	a.blocks = append(a.blocks, strings.Join(parts, "\n"))
}

func (a *apiAnswer) fitting(ns agent.ToolNamespace, detail string) bool {
	forked := a.types.fork()
	wasShown := a.headers[ns.Name]
	tools := a.toolsOf(ns)
	var parts []string
	if hdr := a.header(ns.Name); hdr != "" {
		parts = append(parts, hdr)
	}
	for _, t := range tools {
		parts = append(parts, renderAPISignature(t, detail, forked))
	}
	txt := strings.Join(parts, "\n")
	if len(txt) > namespaceBudgetChars {
		if !wasShown {
			delete(a.headers, ns.Name)
		}
		return false
	}
	a.types.adopt(forked)
	a.blocks = append(a.blocks, txt)
	return true
}

func (a *apiAnswer) tools(tools []CatalogTool) {
	var rendered []string
	for _, t := range tools {
		var parts []string
		if hdr := a.header(t.Namespace); hdr != "" {
			parts = append(parts, hdr)
		}
		parts = append(parts, renderAPISignature(t, "full", a.types))
		rendered = append(rendered, strings.Join(parts, "\n"))
	}
	a.blocks = append(a.blocks, strings.Join(rendered, "\n"))
}

func (a *apiAnswer) search(query string, nsName *string, limit int) {
	var within []agent.ToolNamespace
	if nsName != nil {
		within = findNamespaces(a.catalog, *nsName)
		if len(within) > 0 {
			probe := newAPIAnswer(a.catalog)
			allFit := true
			for _, cand := range within {
				if !probe.fitting(cand, "full") {
					allFit = false
					break
				}
			}
			if allFit {
				for _, cand := range within {
					a.fitting(cand, "full")
				}
				return
			}
		}
	}
	where := ""
	if nsName != nil {
		where = " in " + *nsName
	}
	var found []CatalogTool
	if !(nsName != nil && len(within) == 0) && query != "" {
		found = SearchCatalog(a.catalog, query, limit, within)
	}
	if len(found) == 0 {
		if nsName != nil && len(within) == 0 {
			a.line(fmt.Sprintf(`// no namespace named %q`, *nsName))
		} else {
			a.line(fmt.Sprintf(`// nothing matches %q%s`, query, where))
		}
		return
	}
	lines := []string{fmt.Sprintf(`// best matches for %q%s`, query, where)}
	for idx, t := range found {
		if idx < fullSearchHits {
			if hdr := a.header(t.Namespace); hdr != "" {
				lines = append(lines, hdr)
			}
			lines = append(lines, renderAPISignature(t, "hit", a.types))
		} else {
			lines = append(lines, renderAPIBrief(t))
		}
	}
	if len(found) > fullSearchHits {
		lines = append(lines, `// full signatures: api("<name>")`)
	}
	a.blocks = append(a.blocks, strings.Join(lines, "\n"))
}

func (a *apiAnswer) header(nsName string) string {
	if nsName == "" || a.headers[nsName] {
		return ""
	}
	a.headers[nsName] = true
	var instructions string
	for _, ns := range a.catalog.Namespaces {
		if ns.Name == nsName {
			instructions = strings.TrimSpace(multiSpaceRe.ReplaceAllString(ns.Instructions, " "))
			break
		}
	}
	if instructions == "" {
		return "// " + nsName
	}
	if len(instructions) > instructionsMaxChars {
		return fmt.Sprintf(`// %s (instructions: describeNamespace(%q))`, nsName, nsName)
	}
	return "// " + nsName + "\n// " + sanitizeComment(instructions)
}

func (a *apiAnswer) text() string {
	all := append(a.types.declarations(), a.blocks...)
	return strings.Join(all, "\n\n")
}

func sanitizeComment(s string) string {
	return strings.ReplaceAll(s, "*/", `*\/`)
}

// firstSentence returns up to the first period followed by whitespace (or newline), keeping "e.g. foo" intact.
func firstSentence(text string) string {
	if nl := strings.IndexByte(text, '\n'); nl >= 0 {
		text = text[:nl]
	}
	text = strings.TrimRight(text, "\r")
	for i := 0; i < len(text); i++ {
		if text[i] == '.' {
			if i+1 == len(text) {
				return strings.TrimSpace(text)
			}
			next, _ := utf8.DecodeRuneInString(text[i+1:])
			if next == ' ' || next == '\t' || next == '\r' || next == '\n' {
				return strings.TrimSpace(text[:i+1])
			}
		}
	}
	return strings.TrimSpace(text)
}

func renderAPISignature(tool CatalogTool, detail string, tw *apiTypeWriter) string {
	desc := strings.TrimSpace(tool.Description)
	first := firstSentence(desc)
	whole := detail == "full" || (detail == "hit" && len(desc) <= hitDescriptionChars)
	var rawLines []string
	if whole {
		for _, l := range strings.Split(desc, "\n") {
			rawLines = append(rawLines, strings.TrimRight(l, "\r"))
		}
	} else {
		if len(first) < len(desc) {
			rawLines = []string{first + " …"}
		} else {
			rawLines = []string{first}
		}
	}

	typeDetail := "summary"
	if detail == "full" {
		typeDetail = "full"
	}
	input := "unknown"
	if len(tool.InputSchema) > 0 {
		input = tw.render(tool.InputSchema, typeDetail, "input")
	}
	output := "unknown"
	if len(tool.OutputSchema) > 0 {
		output = tw.render(tool.OutputSchema, typeDetail, "output")
	}

	var out []string
	for _, l := range rawLines {
		if strings.TrimSpace(l) != "" {
			out = append(out, "// "+sanitizeComment(l))
		}
	}
	out = append(out, fmt.Sprintf("tools.%s(args: %s): Promise<%s>;", ToIdentifier(tool.Name), input, output))
	return strings.Join(out, "\n")
}

func renderAPIBrief(tool CatalogTool) string {
	reqSet := extractRequiredSet(tool.InputSchema["required"])
	props, _ := tool.InputSchema["properties"].(map[string]any)
	names := make([]string, 0, len(props))
	for k := range props {
		names = append(names, k)
	}
	sort.Strings(names)
	params := make([]string, len(names))
	for i, name := range names {
		if reqSet[name] {
			params[i] = name
		} else {
			params[i] = name + "?"
		}
	}
	return fmt.Sprintf("%s(%s) — %s", ToIdentifier(tool.Name), strings.Join(params, ", "), firstSentence(strings.TrimSpace(tool.Description)))
}

type declaredNamedType struct {
	notes string
	text  string
}

type apiTypeWriter struct {
	order []string
	named map[string]declaredNamedType
}

func newAPITypeWriter() *apiTypeWriter {
	return &apiTypeWriter{
		named: make(map[string]declaredNamedType),
	}
}

func (tw *apiTypeWriter) fork() *apiTypeWriter {
	cp := &apiTypeWriter{
		order: append([]string(nil), tw.order...),
		named: make(map[string]declaredNamedType, len(tw.named)),
	}
	for k, v := range tw.named {
		cp.named[k] = v
	}
	return cp
}

func (tw *apiTypeWriter) adopt(other *apiTypeWriter) {
	tw.order = other.order
	tw.named = other.named
}

func (tw *apiTypeWriter) declarations() []string {
	out := make([]string, len(tw.order))
	for i, name := range tw.order {
		out[i] = fmt.Sprintf("type %s = %s;", name, tw.named[name].text)
	}
	return out
}

type apiRenderCtx struct {
	root       any
	resolving  map[string]bool
	expansions int
	notes      string // "whole", "short", "none"
	depthLimit int    // 0 means unlimited
}

func (tw *apiTypeWriter) render(schema map[string]any, detail, role string) string {
	notes := "none"
	if role == "input" {
		if detail == "full" {
			notes = "whole"
		} else {
			notes = "short"
		}
	} else if detail == "full" {
		notes = "whole"
	}
	depthLim := 0
	if role == "output" && detail == "summary" {
		depthLim = outlineDepthLimit
	}
	ctx := &apiRenderCtx{
		root:       schema,
		resolving:  make(map[string]bool),
		notes:      notes,
		depthLimit: depthLim,
	}
	return tw.renderType(schema, 0, ctx)
}

func (tw *apiTypeWriter) renderType(schema any, depth int, ctx *apiRenderCtx) string {
	if schema == nil {
		return "unknown"
	}
	if b, isBool := schema.(bool); isBool {
		if b {
			return "unknown"
		}
		return "never"
	}
	m, ok := schema.(map[string]any)
	if !ok || m == nil {
		return "unknown"
	}
	if ref, ok := m["$ref"].(string); ok && ref != "" {
		if ctx.resolving[ref] || ctx.expansions >= maxRefExpansions {
			return "unknown"
		}
		target := ai.ResolveSchemaRef(ref, ctx.root)
		if target == nil {
			return "unknown"
		}
		ctx.expansions++
		ctx.resolving[ref] = true
		defer delete(ctx.resolving, ref)
		return tw.renderType(target, depth, ctx)
	}
	if c, hasConst := m["const"]; hasConst {
		return marshalJSONLiteral(c)
	}
	if enumSlice, ok := m["enum"].([]any); ok {
		parts := make([]string, 0, len(enumSlice))
		for _, v := range enumSlice {
			parts = append(parts, marshalJSONLiteral(v))
		}
		return unionTypes(parts)
	}
	if enumStrs, ok := m["enum"].([]string); ok {
		parts := make([]string, 0, len(enumStrs))
		for _, v := range enumStrs {
			parts = append(parts, marshalJSONLiteral(v))
		}
		return unionTypes(parts)
	}
	for _, combKey := range []string{"anyOf", "oneOf"} {
		if arr, ok := m[combKey].([]any); ok {
			parts := make([]string, 0, len(arr))
			for _, v := range arr {
				parts = append(parts, tw.renderType(v, depth, ctx))
			}
			return unionTypes(parts)
		}
	}
	if allArr, ok := m["allOf"].([]any); ok {
		var parts []string
		for _, v := range allArr {
			p := tw.renderType(v, depth, ctx)
			if p != "unknown" {
				if strings.Contains(p, " | ") {
					p = "(" + p + ")"
				}
				parts = append(parts, p)
			}
		}
		if len(parts) == 0 {
			return "unknown"
		}
		return strings.Join(parts, " & ")
	}
	if typeArr, ok := m["type"].([]any); ok {
		parts := make([]string, 0, len(typeArr))
		for _, entry := range typeArr {
			cp := make(map[string]any, len(m))
			for k, v := range m {
				cp[k] = v
			}
			cp["type"] = entry
			parts = append(parts, tw.renderType(cp, depth, ctx))
		}
		return unionTypes(parts)
	}

	typ, hasType := m["type"].(string)
	switch {
	case typ == "string":
		return "string"
	case typ == "number" || typ == "integer":
		return "number"
	case typ == "boolean":
		return "boolean"
	case typ == "null":
		return "null"
	case typ == "array":
		var itemSchema any
		if it, exists := m["items"]; exists {
			if _, isArr := it.([]any); !isArr {
				itemSchema = it
			}
		}
		item := tw.renderType(itemSchema, depth, ctx)
		if isCompoundTSType(item) {
			return "(" + item + ")[]"
		}
		return item + "[]"
	case typ == "object":
		return tw.renderObject(m, depth, ctx)
	case !hasType || typ == "":
		_, hasProps := m["properties"].(map[string]any)
		_, hasAdd := m["additionalProperties"]
		if hasProps || hasAdd {
			return tw.renderObject(m, depth, ctx)
		}
		if _, hasItems := m["items"]; hasItems {
			cp := make(map[string]any, len(m)+1)
			for k, v := range m {
				cp[k] = v
			}
			cp["type"] = "array"
			return tw.renderType(cp, depth, ctx)
		}
		return "unknown"
	default:
		return "unknown"
	}
}

func (tw *apiTypeWriter) renderObject(m map[string]any, depth int, ctx *apiRenderCtx) string {
	props, hasPropsMap := m["properties"].(map[string]any)
	if len(props) == 0 {
		add := m["additionalProperties"]
		if addMap, ok := add.(map[string]any); ok && addMap != nil {
			return fmt.Sprintf("Record<string, %s>", tw.renderType(addMap, depth+1, ctx))
		}
		if hasPropsMap && add != true {
			return "{}"
		}
		return "object"
	}
	if ctx.depthLimit > 0 && depth >= ctx.depthLimit {
		return "{…}"
	}

	title := ""
	if depth > 0 && ctx.depthLimit == 0 {
		if tStr, ok := m["title"].(string); ok && validIdentRe.MatchString(tStr) {
			title = tStr
		}
	}

	reqSet := extractRequiredSet(m["required"])
	names := make([]string, 0, len(props))
	for k := range props {
		names = append(names, k)
	}
	sort.Strings(names)

	members := make([]string, len(names))
	for i, name := range names {
		opt := "?"
		if reqSet[name] {
			opt = ""
		}
		propVal := props[name]
		members[i] = fmt.Sprintf("%s%s: %s%s", propertyKey(name), opt, tw.renderType(propVal, depth+1, ctx), renderParamNote(propVal, ctx))
	}
	text := "{ " + strings.Join(members, "; ") + " }"

	if title == "" {
		return text
	}
	if declared, exists := tw.named[title]; exists {
		if declared.notes == ctx.notes && declared.text == text {
			return title
		}
		return text
	}
	tw.order = append(tw.order, title)
	tw.named[title] = declaredNamedType{notes: ctx.notes, text: text}
	return title
}

func renderParamNote(prop any, ctx *apiRenderCtx) string {
	if ctx.notes == "none" {
		return ""
	}
	pm, ok := prop.(map[string]any)
	if !ok || pm == nil {
		return ""
	}
	desc, ok := pm["description"].(string)
	if !ok {
		return ""
	}
	txt := strings.TrimSuffix(strings.TrimSpace(multiSpaceRe.ReplaceAllString(desc, " ")), ".")
	if txt == "" {
		return ""
	}
	if ctx.notes == "short" && utf8.RuneCountInString(txt) > noteSummaryChars {
		runes := []rune(txt)
		txt = strings.TrimRight(string(runes[:noteSummaryChars-1]), " \t") + "…"
	}
	return " /* " + sanitizeComment(txt) + " */"
}

func isCompoundTSType(t string) bool {
	depth := 0
	for i := 0; i < len(t); i++ {
		c := t[i]
		if c == '"' {
			for i++; i < len(t) && t[i] != '"'; i++ {
				if t[i] == '\\' {
					i++
				}
			}
			continue
		}
		switch c {
		case '{', '(', '[', '<':
			depth++
		case '}', ')', ']', '>':
			depth--
		case '|', '&':
			if depth == 0 {
				return true
			}
		}
	}
	return false
}

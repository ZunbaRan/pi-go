package codemode

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"

	"pi-go/pkg/agent"
)

var validIdentRe = regexp.MustCompile(`^[A-Za-z_$][A-Za-z0-9_$]*$`)

// ToIdentifier converts a tool name into a valid JavaScript identifier (`my-tool` -> `my_tool`).
func ToIdentifier(name string) string {
	var b strings.Builder
	b.Grow(len(name))
	for i := 0; i < len(name); i++ {
		c := name[i]
		var valid bool
		if i == 0 {
			valid = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_' || c == '$'
		} else {
			valid = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '$'
		}
		if valid {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "_"
	}
	return b.String()
}

// MCPTypeScriptPreamble defines shared CallToolResult<T> types for MCP tools in Codemode descriptions.
const MCPTypeScriptPreamble = `type TextContent = { type: "text"; text: string };
type ImageContent = { type: "image"; data: string; mimeType: string };
type CallToolResult<T = unknown> = {
  content: Array<TextContent | ImageContent | Record<string, unknown>>;
  structuredContent?: T;
  isError?: boolean;
};`

// SchemaToType renders a JSON Schema map as a compact TypeScript type expression.
func SchemaToType(schema any) string {
	m, ok := schema.(map[string]any)
	if !ok || m == nil {
		return "unknown"
	}
	if c, hasConst := m["const"]; hasConst {
		b, _ := json.Marshal(c)
		return string(b)
	}
	if enumSlice, ok := m["enum"].([]any); ok && len(enumSlice) > 0 {
		parts := make([]string, 0, len(enumSlice))
		for _, v := range enumSlice {
			b, _ := json.Marshal(v)
			parts = append(parts, string(b))
		}
		return strings.Join(parts, " | ")
	}
	for _, combKey := range []string{"anyOf", "oneOf"} {
		if arr, ok := m[combKey].([]any); ok && len(arr) > 0 {
			var parts []string
			seen := make(map[string]bool)
			for _, item := range arr {
				t := SchemaToType(item)
				if t == "unknown" {
					return "unknown"
				}
				if !seen[t] {
					seen[t] = true
					parts = append(parts, t)
				}
			}
			return strings.Join(parts, " | ")
		}
	}

	typ, _ := m["type"].(string)
	switch typ {
	case "string":
		return "string"
	case "number", "integer":
		return "number"
	case "boolean":
		return "boolean"
	case "null":
		return "null"
	case "array":
		if items, ok := m["items"].(map[string]any); ok {
			return fmt.Sprintf("Array<%s>", SchemaToType(items))
		}
		return "unknown[]"
	case "object", "":
		props, hasProps := m["properties"].(map[string]any)
		if !hasProps && typ == "" {
			return "unknown"
		}
		reqSet := make(map[string]bool)
		switch req := m["required"].(type) {
		case []any:
			for _, r := range req {
				if s, ok := r.(string); ok {
					reqSet[s] = true
				}
			}
		case []string:
			for _, s := range req {
				reqSet[s] = true
			}
		}
		if len(props) == 0 {
			if add, ok := m["additionalProperties"]; ok && add == false {
				return "{}"
			}
			return "{ [key: string]: unknown }"
		}
		names := make([]string, 0, len(props))
		for k := range props {
			names = append(names, k)
		}
		sort.Strings(names)
		members := make([]string, 0, len(names))
		for _, name := range names {
			key := name
			if !validIdentRe.MatchString(name) {
				b, _ := json.Marshal(name)
				key = string(b)
			}
			opt := "?"
			if reqSet[name] {
				opt = ""
			}
			members = append(members, fmt.Sprintf("%s%s: %s;", key, opt, SchemaToType(props[name])))
		}
		return "{ " + strings.Join(members, " ") + " }"
	default:
		return "unknown"
	}
}

func isMCPResultSchema(schema map[string]any) bool {
	if schema == nil {
		return false
	}
	props, ok := schema["properties"].(map[string]any)
	if !ok {
		return false
	}
	_, hasContent := props["content"]
	_, hasIsErr := props["isError"]
	return hasContent && hasIsErr
}

// RenderToolOutputType renders a tool's resolved return type for Codemode signatures.
func RenderToolOutputType(outSchema map[string]any) string {
	if len(outSchema) == 0 {
		return "string"
	}
	if isMCPResultSchema(outSchema) {
		props, _ := outSchema["properties"].(map[string]any)
		if sc, ok := props["structuredContent"]; ok && sc != nil {
			return fmt.Sprintf("CallToolResult<%s>", SchemaToType(sc))
		}
		return "CallToolResult"
	}
	return SchemaToType(outSchema)
}

// RenderToolSignature renders `name(args: T): Promise<R>;`.
func RenderToolSignature(t agent.Tool) string {
	input := "unknown"
	if len(t.Parameters) > 0 {
		input = SchemaToType(t.Parameters)
		if len(input) > 16000 {
			input = "unknown"
		}
	}
	return fmt.Sprintf("%s(args: %s): Promise<%s>;", ToIdentifier(t.Name), input, RenderToolOutputType(t.OutputSchema))
}

// RenderToolSample renders a tool's description + TypeScript declaration block.
func RenderToolSample(t agent.Tool) string {
	decl := fmt.Sprintf("declare const tools: { %s };", RenderToolSignature(t))
	desc := strings.TrimSpace(t.Description)
	if len(t.PromptGuidelines) > 0 {
		var bullets []string
		for _, g := range t.PromptGuidelines {
			if strings.TrimSpace(g) != "" {
				bullets = append(bullets, "- "+strings.TrimSpace(g))
			}
		}
		if len(bullets) > 0 {
			desc += "\n\n" + strings.Join(bullets, "\n")
		}
	}
	return fmt.Sprintf("%s\n\ncodemode tool declaration:\n```ts\n%s\n```", desc, decl)
}

const descriptionIntro = "Run JavaScript that calls other tools. The input is raw JavaScript (not JSON, no code fence), run as an async function body in a QuickJS sandbox: top-level `await` and `return` work. No Node, file system, network, or timers.\n" +
	"- `await tools.<name>({ ...args })` resolves to a string, or an object if the tool's declaration says so, and rejects with an Error on failure. Calls still running when the script ends are cancelled.\n" +
	"- Optional first line: `// @options: {\"max_output_tokens\": 10000, \"timeout_ms\": 60000}`\n\n" +
	"Globals:\n" +
	"- `text(value)`, `image(dataUrlOrImageBlock)`, `console.log(...)`, and top-level `return` add output; `exit()` ends the script. With several text items, each starts with a `==> text N/M <==` line, and `console` lines follow the other output in one `<console_output>` block. `image()` also saves the image to a temp file and the result names its path.\n" +
	"- `store(key, value)` and `load(key)` keep JSON values across codemode calls.\n" +
	"- `ALL_TOOLS`, `await searchTools(query, { limit?, namespace? })`, `await describeTool(name)`, `await describeNamespace(name)`: find unlisted tools, such as MCP tools."

// BuildDescription builds the model-facing `codemode` tool description, budgeting inline tool declarations.
func BuildDescription(listedTools []agent.Tool, inlineBudget int) string {
	if inlineBudget <= 0 {
		inlineBudget = DefaultInlineBudget
	}
	type catalogEntry struct {
		name    string
		section string
		cost    int
		isMCP   bool
	}
	type nsGroup struct {
		ns      *agent.ToolNamespace
		entries []catalogEntry
	}

	groupsByKey := map[string]*nsGroup{
		"": {ns: nil},
	}
	for _, tl := range listedTools {
		if tl.Name == ToolName || tl.Exposure == agent.ExposureDeferred || tl.Exposure == agent.ExposureModelOnly || tl.Exposure == agent.ExposureHidden {
			continue
		}
		key := ""
		if tl.Namespace != nil {
			key = "ns:" + tl.Namespace.Name
		}
		grp, ok := groupsByKey[key]
		if !ok {
			grp = &nsGroup{ns: tl.Namespace}
			groupsByKey[key] = grp
		}
		id := ToIdentifier(tl.Name)
		heading := fmt.Sprintf("### `%s`", id)
		if id != tl.Name {
			heading = fmt.Sprintf("### `%s` (`%s`)", id, tl.Name)
		}
		sec := heading + "\n" + strings.TrimSpace(RenderToolSample(tl))
		cost := int(math.Ceil(float64(len(sec)) / 4.0))
		grp.entries = append(grp.entries, catalogEntry{
			name:    tl.Name,
			section: sec,
			cost:    cost,
			isMCP:   isMCPResultSchema(tl.OutputSchema),
		})
	}

	var ordered []*nsGroup
	for _, g := range groupsByKey {
		ordered = append(ordered, g)
	}
	sort.Slice(ordered, func(i, j int) bool {
		if ordered[i].ns == nil {
			return true
		}
		if ordered[j].ns == nil {
			return false
		}
		return ordered[i].ns.Name < ordered[j].ns.Name
	})

	// Round-robin budget allocation across namespaces (cheapest first per namespace)
	queues := make([][]catalogEntry, len(ordered))
	for i, g := range ordered {
		q := append([]catalogEntry(nil), g.entries...)
		sort.Slice(q, func(a, b int) bool { return q[a].cost < q[b].cost })
		queues[i] = q
	}
	shown := make(map[string]bool)
	remaining := inlineBudget
	for {
		progressed := false
		for qi := range queues {
			if len(queues[qi]) == 0 {
				continue
			}
			next := queues[qi][0]
			if next.cost > remaining {
				queues[qi] = nil
				continue
			}
			remaining -= next.cost
			shown[next.name] = true
			queues[qi] = queues[qi][1:]
			progressed = true
		}
		if !progressed {
			break
		}
	}

	sections := []string{descriptionIntro}
	needMCPPreamble := false
	totalEntries := 0
	for _, g := range ordered {
		totalEntries += len(g.entries)
		for _, e := range g.entries {
			if shown[e.name] && e.isMCP {
				needMCPPreamble = true
			}
		}
	}
	if needMCPPreamble {
		sections = append(sections, "Shared MCP Types:\n```ts\n"+MCPTypeScriptPreamble+"\n```")
	}
	if totalEntries == 0 {
		return strings.Join(sections, "\n\n")
	}

	toolSections := []string{"Nested tools:"}
	for _, g := range ordered {
		var visible []catalogEntry
		for _, e := range g.entries {
			if shown[e.name] {
				visible = append(visible, e)
			}
		}
		if g.ns != nil {
			listing := ""
			if len(visible) == 0 && len(g.entries) > 0 {
				listing = " (tools not listed)"
			} else if len(visible) < len(g.entries) {
				listing = " (some tools not listed)"
			}
			desc := strings.TrimSpace(g.ns.Description)
			hdr := fmt.Sprintf("## %s%s", g.ns.Name, listing)
			if desc != "" {
				hdr += "\n" + desc
			}
			toolSections = append(toolSections, hdr)
		}
		for _, e := range visible {
			toolSections = append(toolSections, e.section)
		}
	}
	sections = append(sections, strings.Join(toolSections, "\n\n"))
	return strings.Join(sections, "\n\n")
}

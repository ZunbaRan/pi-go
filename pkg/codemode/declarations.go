package codemode

import (
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
)

const (
	DefaultInputSchemaMaxChars = 16_000
	maxRefExpansions           = 32
	maxTagChars                = 80
	declIndent                 = "  "
)

var (
	validIdentRe      = regexp.MustCompile(`^[A-Za-z_$][A-Za-z0-9_$]*$`)
	lineTerminatorsRe = regexp.MustCompile(`[\r\n\x{2028}\x{2029}]`)
	tagKeywords       = []string{
		"minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum",
		"multipleOf", "minLength", "maxLength", "pattern", "format",
		"minItems", "maxItems",
	}
	lowerBoundTags = map[string]bool{
		"minimum": true, "exclusiveMinimum": true, "minLength": true, "minItems": true,
	}
	upperBoundTags = map[string]bool{
		"maximum": true, "exclusiveMaximum": true, "maxLength": true, "maxItems": true,
	}
)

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

type schemaTypeContext struct {
	root       any
	resolving  map[string]bool
	expansions int
	tags       bool
}

func unionTypes(types []string) string {
	var uniq []string
	seen := make(map[string]bool, len(types))
	for _, t := range types {
		if t == "unknown" {
			return "unknown"
		}
		if !seen[t] {
			seen[t] = true
			uniq = append(uniq, t)
		}
	}
	if len(uniq) == 0 {
		return "never"
	}
	return strings.Join(uniq, " | ")
}

func marshalJSONLiteral(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return "unknown"
	}
	return string(b)
}

func propertyKey(name string) string {
	if validIdentRe.MatchString(name) {
		return name
	}
	return marshalJSONLiteral(name)
}

// SchemaToType renders a JSON Schema value as a TypeScript type expression (following local $refs,
// supporting constraint tags and falling back without tags / to "unknown" past DefaultInputSchemaMaxChars).
func SchemaToType(schema any) string {
	return SchemaToTypeWithMax(schema, 0)
}

// SchemaToTypeWithMax renders schema to a TypeScript type capped at maxChars (0 = unlimited).
func SchemaToTypeWithMax(schema any, maxChars int) string {
	render := func(tags bool) string {
		ctx := &schemaTypeContext{
			root:      schema,
			resolving: make(map[string]bool),
			tags:      tags,
		}
		return toTSType(schema, ctx)
	}
	typed := render(true)
	if maxChars <= 0 || len(typed) <= maxChars {
		return typed
	}
	untagged := render(false)
	if len(untagged) <= maxChars {
		return untagged
	}
	return "unknown"
}

func toTSType(schema any, ctx *schemaTypeContext) string {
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
		return toTSType(target, ctx)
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
	for _, combKey := range []string{"anyOf", "oneOf"} {
		if arr, ok := m[combKey].([]any); ok {
			parts := make([]string, 0, len(arr))
			for _, item := range arr {
				parts = append(parts, toTSType(item, ctx))
			}
			return unionTypes(parts)
		}
	}
	if allArr, ok := m["allOf"].([]any); ok {
		var parts []string
		for _, item := range allArr {
			p := toTSType(item, ctx)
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
			parts = append(parts, toTSType(cp, ctx))
		}
		return unionTypes(parts)
	}
	if typeSlice, ok := m["type"].([]string); ok {
		parts := make([]string, 0, len(typeSlice))
		for _, entry := range typeSlice {
			cp := make(map[string]any, len(m))
			for k, v := range m {
				cp[k] = v
			}
			cp["type"] = entry
			parts = append(parts, toTSType(cp, ctx))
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
		return arrayTSType(m, ctx)
	case typ == "object":
		return objectTSType(m, ctx)
	case !hasType || typ == "":
		_, hasProps := m["properties"]
		_, hasAdd := m["additionalProperties"]
		_, hasReq := m["required"]
		if hasProps || hasAdd || hasReq {
			return objectTSType(m, ctx)
		}
		_, hasItems := m["items"]
		_, hasPrefix := m["prefixItems"]
		if hasItems || hasPrefix {
			return arrayTSType(m, ctx)
		}
		return "unknown"
	default:
		return "unknown"
	}
}

func arrayTSType(m map[string]any, ctx *schemaTypeContext) string {
	if items, exists := m["items"]; exists && items != nil {
		if _, isArr := items.([]any); !isArr {
			return fmt.Sprintf("Array<%s>", toTSType(items, ctx))
		}
	}
	var tuple []any
	if p, ok := m["prefixItems"].([]any); ok {
		tuple = p
	} else if it, ok := m["items"].([]any); ok {
		tuple = it
	}
	if len(tuple) > 0 {
		parts := make([]string, len(tuple))
		for i, item := range tuple {
			parts[i] = toTSType(item, ctx)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	}
	return "unknown[]"
}

func extractRequiredSet(raw any) map[string]bool {
	out := make(map[string]bool)
	switch req := raw.(type) {
	case []any:
		for _, r := range req {
			if s, ok := r.(string); ok {
				out[s] = true
			}
		}
	case []string:
		for _, s := range req {
			out[s] = true
		}
	}
	return out
}

func asNumber(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	default:
		return 0, false
	}
}

func formatSchemaNumber(f float64) string {
	if f == float64(int64(f)) {
		return fmt.Sprintf("%d", int64(f))
	}
	return fmt.Sprintf("%g", f)
}

func constraintTags(raw any) string {
	prop, ok := raw.(map[string]any)
	if !ok || prop == nil {
		return ""
	}
	var variants []any
	if a, ok := prop["anyOf"].([]any); ok {
		variants = a
	} else if o, ok := prop["oneOf"].([]any); ok {
		variants = o
	}
	var nonNull []map[string]any
	for _, v := range variants {
		if vm, ok := v.(map[string]any); ok && vm != nil {
			if t, _ := vm["type"].(string); t != "null" {
				nonNull = append(nonNull, vm)
			}
		}
	}
	branches := []map[string]any{prop}
	if len(nonNull) == 1 {
		branches = append(branches, nonNull[0])
	}

	normBranches := make([]map[string]any, len(branches))
	for i, b := range branches {
		cp := make(map[string]any, len(b))
		for k, v := range b {
			cp[k] = v
		}
		if exMin, ok := cp["exclusiveMinimum"].(bool); ok && exMin {
			cp["exclusiveMinimum"] = cp["minimum"]
			delete(cp, "minimum")
		}
		if exMax, ok := cp["exclusiveMaximum"].(bool); ok && exMax {
			cp["exclusiveMaximum"] = cp["maximum"]
			delete(cp, "maximum")
		}
		normBranches[i] = cp
	}

	var tags []string
	isInt := false
	for _, b := range normBranches {
		switch tv := b["type"].(type) {
		case string:
			if tv == "integer" {
				isInt = true
			}
		case []any:
			for _, item := range tv {
				if item == "integer" {
					isInt = true
				}
			}
		case []string:
			for _, item := range tv {
				if item == "integer" {
					isInt = true
				}
			}
		}
	}
	if isInt {
		tags = append(tags, "@integer")
	}

	for _, kw := range tagKeywords {
		if lowerBoundTags[kw] || upperBoundTags[kw] {
			var nums []float64
			for _, b := range normBranches {
				if n, ok := asNumber(b[kw]); ok {
					nums = append(nums, n)
				}
			}
			if len(nums) == 0 {
				continue
			}
			chosen := nums[0]
			for _, n := range nums[1:] {
				if lowerBoundTags[kw] && n > chosen {
					chosen = n
				} else if upperBoundTags[kw] && n < chosen {
					chosen = n
				}
			}
			tags = append(tags, fmt.Sprintf("@%s %s", kw, formatSchemaNumber(chosen)))
			continue
		}
		seenVals := make(map[string]bool)
		for _, b := range normBranches {
			var rendered string
			if n, ok := asNumber(b[kw]); ok {
				rendered = formatSchemaNumber(n)
			} else if s, ok := b[kw].(string); ok {
				rendered = s
			} else {
				continue
			}
			if !seenVals[rendered] {
				seenVals[rendered] = true
				tags = append(tags, fmt.Sprintf("@%s %s", kw, rendered))
			}
		}
	}

	for _, b := range normBranches {
		if u, ok := b["uniqueItems"].(bool); ok && u {
			tags = append(tags, "@uniqueItems")
			break
		}
	}
	if defVal, hasDef := prop["default"]; hasDef && defVal != nil {
		tags = append(tags, "@default "+marshalJSONLiteral(defVal))
	}
	if dep, ok := prop["deprecated"].(bool); ok && dep {
		tags = append(tags, "@deprecated")
	}

	var kept []string
	for _, tg := range tags {
		if len(tg) > maxTagChars {
			continue
		}
		escaped := lineTerminatorsRe.ReplaceAllStringFunc(tg, func(ch string) string {
			r := []rune(ch)[0]
			return fmt.Sprintf(`\u%04x`, r)
		})
		kept = append(kept, escaped)
	}
	return strings.Join(kept, " ")
}

func objectTSType(m map[string]any, ctx *schemaTypeContext) string {
	props, _ := m["properties"].(map[string]any)
	reqSet := extractRequiredSet(m["required"])

	names := make([]string, 0, len(props))
	for k := range props {
		names = append(names, k)
	}
	sort.Strings(names)

	members := make([]string, 0, len(names)+1)
	for _, name := range names {
		opt := "?"
		if reqSet[name] {
			opt = ""
		}
		members = append(members, fmt.Sprintf("%s%s: %s;", propertyKey(name), opt, toTSType(props[name], ctx)))
	}

	add, hasAdd := m["additionalProperties"]
	if hasAdd && add != nil && add != false {
		t := "unknown"
		if add != true {
			t = toTSType(add, ctx)
		}
		members = append(members, fmt.Sprintf("[key: string]: %s;", t))
	} else if !hasAdd && len(names) == 0 {
		members = append(members, "[key: string]: unknown;")
	}

	if len(members) == 0 {
		return "{}"
	}

	comments := make([][]string, len(names))
	hasAnyComment := false
	for i, name := range names {
		var lines []string
		if pm, ok := props[name].(map[string]any); ok && pm != nil {
			if desc, ok := pm["description"].(string); ok && strings.TrimSpace(desc) != "" {
				for _, l := range lineTerminatorsRe.Split(strings.TrimSpace(desc), -1) {
					if tl := strings.TrimSpace(l); tl != "" {
						lines = append(lines, tl)
					}
				}
			}
		}
		if ctx.tags {
			if tg := constraintTags(props[name]); tg != "" {
				lines = append(lines, tg)
			}
		}
		if len(lines) > 0 {
			hasAnyComment = true
		}
		comments[i] = lines
	}

	if !hasAnyComment {
		return "{ " + strings.Join(members, " ") + " }"
	}

	outLines := []string{"{"}
	for i, cm := range comments {
		for _, cl := range cm {
			outLines = append(outLines, declIndent+"// "+cl)
		}
		outLines = append(outLines, declIndent+strings.ReplaceAll(members[i], "\n", "\n"+declIndent))
	}
	for _, extra := range members[len(names):] {
		outLines = append(outLines, declIndent+extra)
	}
	outLines = append(outLines, "}")
	return strings.Join(outLines, "\n")
}

func followSchemaRef(schema, root any) map[string]any {
	seen := make(map[string]bool)
	cur := schema
	for {
		m, ok := cur.(map[string]any)
		if !ok || m == nil {
			return nil
		}
		ref, ok := m["$ref"].(string)
		if !ok || ref == "" || seen[ref] {
			return m
		}
		target := ai.ResolveSchemaRef(ref, root)
		tm, ok := target.(map[string]any)
		if !ok || tm == nil {
			return m
		}
		seen[ref] = true
		cur = tm
	}
}

func describeFields(schema, root any, depth int) string {
	resolved := followSchemaRef(schema, root)
	if resolved == nil {
		return ""
	}
	typ, _ := resolved["type"].(string)
	props, hasProps := resolved["properties"].(map[string]any)
	if typ != "object" || !hasProps || props == nil {
		return ""
	}
	reqSet := extractRequiredSet(resolved["required"])
	names := make([]string, 0, len(props))
	for k := range props {
		names = append(names, k)
	}
	sort.Strings(names)

	fields := make([]string, 0, len(names))
	for _, name := range names {
		field := props[name]
		resolvedField := followSchemaRef(field, root)
		nested := ""
		if resolvedField != nil {
			if c, hasConst := resolvedField["const"]; hasConst {
				nested = marshalJSONLiteral(c)
			} else if depth > 0 {
				nested = describeFields(field, root, depth-1)
			}
		}
		opt := "?"
		if reqSet[name] {
			opt = ""
		}
		entry := name + opt
		if nested != "" {
			entry += ": " + nested
		}
		fields = append(fields, entry)
	}
	return "{ " + strings.Join(fields, ", ") + " }"
}

func describeUnionFields(schema, root any) string {
	resolved := followSchemaRef(schema, root)
	if resolved == nil {
		return ""
	}
	var variants []any
	if a, ok := resolved["anyOf"].([]any); ok {
		variants = a
	} else if o, ok := resolved["oneOf"].([]any); ok {
		variants = o
	}
	if len(variants) == 0 {
		return ""
	}
	parts := make([]string, 0, len(variants))
	for _, v := range variants {
		d := describeFields(v, root, 0)
		if d == "" {
			return ""
		}
		parts = append(parts, d)
	}
	return strings.Join(parts, " | ")
}

// RenderToolOutputType renders a tool's resolved return type for Codemode signatures.
func RenderToolOutputType(outSchema map[string]any) string {
	if len(outSchema) == 0 {
		return "string"
	}
	return SchemaToType(outSchema)
}

// DescribeToolOutput summarizes what `tools.<name>(args)` resolves to in one line, or returns ""
// when the tool resolves to a plain string (matching pi-codemode v1.9.0 describeToolOutput).
func DescribeToolOutput(name string, outSchema map[string]any) string {
	typ := RenderToolOutputType(outSchema)
	if typ == "string" {
		return ""
	}
	if len(outSchema) > 0 {
		fields := describeFields(outSchema, outSchema, 1)
		if fields == "" {
			fields = describeUnionFields(outSchema, outSchema)
		}
		if fields != "" {
			return "`" + fields + "`"
		}
	}
	if !strings.Contains(typ, "\n") {
		return "`" + typ + "`"
	}
	return fmt.Sprintf("a value; `await api(%s)` shows its type", marshalJSONLiteral(name))
}

// DescribeScriptCall returns a declared tool's description augmented with its Codemode return value,
// or "" when the tool resolves to plain text (matching extensions/codemode v1.9.0 describeScriptCall).
func DescribeScriptCall(t agent.Tool) string {
	out := DescribeToolOutput(t.Name, t.OutputSchema)
	if out == "" {
		return ""
	}
	return fmt.Sprintf("%s\n\nCodemode: `tools.%s(args)` resolves to %s.", strings.TrimSpace(t.Description), ToIdentifier(t.Name), out)
}

// RenderToolSignature renders `name(args: T): Promise<R>;`.
func RenderToolSignature(t agent.Tool) string {
	input := "unknown"
	if len(t.Parameters) > 0 {
		input = SchemaToTypeWithMax(t.Parameters, DefaultInputSchemaMaxChars)
	}
	return fmt.Sprintf("%s(args: %s): Promise<%s>;", ToIdentifier(t.Name), input, RenderToolOutputType(t.OutputSchema))
}

func toolDescriptionWithGuidelines(desc string, guidelines []string) string {
	d := strings.TrimSpace(desc)
	if len(guidelines) == 0 {
		return d
	}
	var bullets []string
	for _, g := range guidelines {
		if tg := strings.TrimSpace(g); tg != "" {
			bullets = append(bullets, "- "+tg)
		}
	}
	if len(bullets) == 0 {
		return d
	}
	if d == "" {
		return strings.Join(bullets, "\n")
	}
	return d + "\n\n" + strings.Join(bullets, "\n")
}

// RenderToolSample renders a tool's description + TypeScript declaration block.
func RenderToolSample(t agent.Tool) string {
	decl := fmt.Sprintf("declare const tools: { %s };", RenderToolSignature(t))
	desc := toolDescriptionWithGuidelines(t.Description, t.PromptGuidelines)
	return fmt.Sprintf("%s\n\ncodemode tool declaration:\n```ts\n%s\n```", desc, decl)
}

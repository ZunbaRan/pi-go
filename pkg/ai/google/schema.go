package google

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

const maxSchemaDepth = 32

// sanitizeSchema converts JSON Schema to the OpenAPI subset that Gemini function declarations
// accept, dropping what it has no equivalent for (additionalProperties, $schema, patterns and
// so on). It returns nil for a schema that describes no parameters.
func sanitizeSchema(root map[string]any) map[string]any {
	c := schemaConverter{root: root}
	out := c.convert(root, 0)
	if props, _ := out["properties"].(map[string]any); len(props) == 0 && out["anyOf"] == nil {
		return nil
	}
	if out["type"] == nil && out["anyOf"] == nil {
		out["type"] = "object"
	}
	return out
}

type schemaConverter struct{ root map[string]any }

// resolve follows a "#/..." reference within the document.
func (c schemaConverter) resolve(ref string) map[string]any {
	path, ok := strings.CutPrefix(ref, "#/")
	if !ok {
		return nil
	}
	var cur any = c.root
	for _, part := range strings.Split(path, "/") {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil
		}
		cur = m[strings.NewReplacer("~1", "/", "~0", "~").Replace(part)]
	}
	m, _ := cur.(map[string]any)
	return m
}

func (c schemaConverter) convert(v any, depth int) map[string]any {
	in, ok := v.(map[string]any)
	if !ok || depth > maxSchemaDepth {
		return map[string]any{"type": "object"} // "true", or a recursive type
	}
	if ref, ok := in["$ref"].(string); ok {
		merged := map[string]any{}
		for k, v := range c.resolve(ref) {
			merged[k] = v
		}
		for k, v := range in {
			if k != "$ref" {
				merged[k] = v
			}
		}
		return c.convert(merged, depth+1)
	}

	out := map[string]any{}
	description, _ := in["description"].(string)
	nullable := in["nullable"] == true

	switch t := in["type"].(type) {
	case string:
		out["type"] = t
	default:
		var types []string
		for _, x := range list(t) {
			if s, ok := x.(string); ok && s != "null" {
				types = append(types, s)
			} else if ok {
				nullable = true
			}
		}
		if len(types) == 1 {
			out["type"] = types[0]
		} else if len(types) > 1 {
			var alts []any
			for _, s := range types {
				alt := map[string]any{"type": s}
				if s == "array" {
					alt["items"] = c.items(in, depth)
				}
				alts = append(alts, alt)
			}
			out["anyOf"] = alts
		}
	}

	enum := list(in["enum"])
	if v, ok := in["const"]; ok {
		enum = []any{v}
	}
	if len(enum) > 0 {
		var names []any
		for _, e := range enum {
			if s, ok := e.(string); ok {
				names = append(names, s)
			} else if e == nil {
				nullable = true
			}
		}
		switch {
		case len(names) > 0 && (out["type"] == nil || out["type"] == "string"):
			out["type"], out["enum"] = "string", names
		default:
			// Only strings can be enumerated; describe other values instead.
			b, _ := json.Marshal(enum)
			description = strings.TrimSpace(fmt.Sprintf("%s Allowed values: %s", description, b))
		}
	}

	if props, ok := in["properties"].(map[string]any); ok {
		conv := make(map[string]any, len(props))
		for k, p := range props {
			conv[k] = c.convert(p, depth+1)
		}
		out["properties"] = conv
	}
	required := list(in["required"])
	for _, part := range list(in["allOf"]) {
		sub := c.convert(part, depth+1)
		for k, v := range sub {
			switch k {
			case "properties":
				props, _ := out["properties"].(map[string]any)
				if props == nil {
					props = map[string]any{}
				}
				for name, p := range v.(map[string]any) {
					props[name] = p
				}
				out["properties"] = props
			case "required":
				required = append(slices.Clip(required), v.([]any)...)
			case "description":
				if description == "" {
					description = v.(string)
				}
			case "nullable":
			default:
				if _, set := out[k]; !set {
					out[k] = v
				}
			}
		}
	}

	alternatives := list(in["anyOf"])
	if alternatives == nil {
		alternatives = list(in["oneOf"])
	}
	var alts []any
	for _, a := range alternatives {
		if m, ok := a.(map[string]any); ok && m["type"] == "null" {
			nullable = true
			continue
		}
		alts = append(alts, c.convert(a, depth+1))
	}
	if len(alts) == 1 {
		for k, v := range alts[0].(map[string]any) {
			if _, set := out[k]; !set {
				out[k] = v
			}
		}
	} else if len(alts) > 1 {
		out["anyOf"] = alts
	}

	if out["type"] == "array" && out["items"] == nil {
		out["items"] = c.items(in, depth)
	}
	if props, ok := out["properties"].(map[string]any); ok {
		if out["type"] == nil {
			out["type"] = "object"
		}
		var known []any // Gemini rejects required names that are not properties
		for _, r := range required {
			if s, ok := r.(string); ok && props[s] != nil && !slices.Contains(known, r) {
				known = append(known, r)
			}
		}
		if len(known) > 0 {
			out["required"] = known
		}
	}
	if f, ok := in["format"].(string); ok && formatAllowed(out["type"], f) {
		out["format"] = f
	}
	for _, k := range []string{"minLength", "maxLength", "minimum", "maximum", "minItems", "maxItems"} {
		if v, ok := in[k]; ok {
			out[k] = v
		}
	}
	if d, ok := out["description"].(string); ok && description == "" {
		description = d
	}
	if description != "" {
		out["description"] = description
	}
	if nullable {
		out["nullable"] = true
	}
	return out
}

// items converts the item schema of an array, which Gemini requires.
func (c schemaConverter) items(in map[string]any, depth int) map[string]any {
	switch it := in["items"].(type) {
	case map[string]any:
		return c.convert(it, depth+1)
	case []any: // a tuple
		var alts []any
		for _, x := range it {
			alts = append(alts, c.convert(x, depth+1))
		}
		if len(alts) == 1 {
			return alts[0].(map[string]any)
		}
		if len(alts) > 1 {
			return map[string]any{"anyOf": alts}
		}
	}
	return map[string]any{"type": "string"}
}

func formatAllowed(typ any, format string) bool {
	switch typ {
	case "string":
		return format == "date-time" || format == "enum"
	case "number":
		return format == "float" || format == "double"
	case "integer":
		return format == "int32" || format == "int64"
	}
	return false
}

// list accepts both decoded JSON arrays and Go string slices from tools declared in code.
func list(v any) []any {
	switch l := v.(type) {
	case []any:
		return l
	case []string:
		out := make([]any, len(l))
		for i, s := range l {
			out[i] = s
		}
		return out
	case []map[string]any:
		out := make([]any, len(l))
		for i, m := range l {
			out[i] = m
		}
		return out
	}
	return nil
}

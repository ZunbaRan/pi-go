package ai

import (
	"encoding/json"
	"fmt"
	"net/url"
	"regexp"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
)

// ValidateToolArguments validates a ToolCall's arguments against a JSON Schema map.
// If tc.ArgumentsError is non-empty, it returns that error directly so the model
// receives the exact JSON parse diagnostic.
func ValidateToolArguments(toolName string, schemaMap map[string]any, tc ContentBlock) (map[string]any, error) {
	if tc.ArgumentsError != "" {
		return nil, fmt.Errorf("Invalid arguments for tool %q: %s", toolName, tc.ArgumentsError)
	}
	args := tc.Arguments
	if args == nil {
		args = map[string]any{}
	}
	if len(schemaMap) == 0 {
		return args, nil
	}

	rawSchema, err := json.Marshal(schemaMap)
	if err != nil {
		return args, nil
	}
	var s jsonschema.Schema
	if err := json.Unmarshal(rawSchema, &s); err != nil {
		return args, nil
	}
	resolved, err := s.Resolve(nil)
	if err != nil {
		return args, nil
	}
	if err := resolved.Validate(args); err != nil {
		return nil, fmt.Errorf("Validation failed for tool %q: %w", toolName, err)
	}
	return args, nil
}

var declarablePropertyNameRe = regexp.MustCompile(`^[a-zA-Z0-9_.-]{1,64}$`)

// IsToolSchemaDeclarable reports whether every property name in schema, at any depth,
// matches ^[a-zA-Z0-9_.-]{1,64}$ (matching pi-mcp v1.9.0 isMcpInputSchemaDeclarable).
// Tools failing this check (e.g. "$vectorSearch") cannot be declared to LLM tool APIs
// and must only be reached through codemode scripts.
func IsToolSchemaDeclarable(schema any) bool {
	switch v := schema.(type) {
	case []any:
		for _, item := range v {
			if !IsToolSchemaDeclarable(item) {
				return false
			}
		}
		return true
	case map[string]any:
		for k, val := range v {
			if k == "properties" {
				if props, ok := val.(map[string]any); ok {
					for propName, propSchema := range props {
						if !declarablePropertyNameRe.MatchString(propName) || !IsToolSchemaDeclarable(propSchema) {
							return false
						}
					}
					continue
				}
			}
			if k == "const" || k == "enum" || k == "default" || k == "examples" {
				continue
			}
			if !IsToolSchemaDeclarable(val) {
				return false
			}
		}
		return true
	default:
		return true
	}
}

// ResolveSchemaRef resolves a local JSON Pointer $ref ("#" or "#/$defs/Item") against root,
// returning nil for remote, malformed, or missing references (matching pi-codemode v1.9.0 resolveSchemaRef).
func ResolveSchemaRef(ref string, root any) any {
	if ref != "#" && !strings.HasPrefix(ref, "#/") {
		return nil
	}
	cur := root
	if ref == "#" {
		switch cur.(type) {
		case bool, map[string]any:
			return cur
		default:
			return nil
		}
	}
	for _, seg := range strings.Split(ref[2:], "/") {
		if seg == "" {
			continue
		}
		decoded, err := url.PathUnescape(seg)
		if err != nil {
			return nil
		}
		key := strings.ReplaceAll(strings.ReplaceAll(decoded, "~1", "/"), "~0", "~")
		obj, ok := cur.(map[string]any)
		if !ok || obj == nil {
			return nil
		}
		next, exists := obj[key]
		if !exists {
			return nil
		}
		cur = next
	}
	switch cur.(type) {
	case bool, map[string]any:
		return cur
	default:
		return nil
	}
}

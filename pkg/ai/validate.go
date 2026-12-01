package ai

import (
	"encoding/json"
	"fmt"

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

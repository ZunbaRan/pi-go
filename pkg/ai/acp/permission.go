package acp

import (
	"encoding/json"
	"strings"
)

const (
	// DefaultMode is the ACP permission mode used when none is configured:
	// the agent asks before edits and commands. A desktop host that
	// configures nothing never has file edits or commands approved silently.
	DefaultMode = "default"
	// ModeAuto approves the agent's own edits and commands. It is only ever
	// sent when DriverConfig.Mode (or its header / env override) says so.
	ModeAuto = "auto"
)

// PermissionOption describes one choice in an ACP `session/request_permission` prompt.
type PermissionOption struct {
	OptionID string `json:"optionId"`
	Name     string `json:"name"`
	Kind     string `json:"kind"` // "allow_once", "allow_always", "reject_once", "reject_always"
}

// PermissionToolCall summarizes the tool invocation requesting permission from the client.
type PermissionToolCall struct {
	ToolCallID string         `json:"toolCallId"`
	Name       string         `json:"name"`
	ToolName   string         `json:"toolName"`
	Kind       string         `json:"kind"` // "read", "edit", "delete", "move", "search", "execute", "think", "fetch", "other"
	Title      string         `json:"title"`
	Status     string         `json:"status"`
	Args       map[string]any `json:"args"`
	// RawInput is the tool input exactly as the agent sent it: usually an
	// object, but ACP allows any JSON value.
	RawInput any            `json:"rawInput"`
	Meta     map[string]any `json:"_meta"`
}

// UnmarshalJSON decodes a tool call leniently: a field of an unexpected JSON
// type is left empty instead of failing the whole permission request (which
// would leave the agent waiting on an answer that never comes).
func (c *PermissionToolCall) UnmarshalJSON(data []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	str := func(key string) string {
		var s string
		if v, ok := raw[key]; ok && json.Unmarshal(v, &s) == nil {
			return s
		}
		return ""
	}
	obj := func(key string) map[string]any {
		var m map[string]any
		if v, ok := raw[key]; ok && json.Unmarshal(v, &m) == nil {
			return m
		}
		return nil
	}
	*c = PermissionToolCall{
		ToolCallID: str("toolCallId"),
		Name:       str("name"),
		ToolName:   str("toolName"),
		Kind:       str("kind"),
		Title:      str("title"),
		Status:     str("status"),
		Args:       obj("args"),
		Meta:       obj("_meta"),
	}
	if v, ok := raw["rawInput"]; ok {
		var anyVal any
		if json.Unmarshal(v, &anyVal) == nil {
			c.RawInput = anyVal
		}
	}
	return nil
}

// PermissionRequest is passed to DriverConfig.PermissionHandler when `agy acp` requests tool approval.
type PermissionRequest struct {
	SessionID string
	Mode      string
	ToolCall  PermissionToolCall
	Options   []PermissionOption
}

// sessionAllowOptionIDs are "allow always" answers that end with the agent's
// session rather than being written to disk for good.
var sessionAllowOptionIDs = map[string]bool{
	"allow_for_session":         true,
	"allow_session":             true,
	"allow_permissions_session": true,
}

// SelectPermissionOption picks the optionId that answers a permission request.
//
// To allow, the one-shot answer always wins: an option of kind "allow_once",
// then one whose optionId is "allow_once" or "allow". Only an agent that
// offers no one-shot answer gets a session-long one, and only without that
// its permanent "allow_always" (which agents persist to disk, far wider than
// one approval). To reject: "reject_once", then optionId "reject_once" /
// "deny" / "reject", then "reject_always". "" means no fitting option.
// (Order adapted from Alma's updates.go allowOption, MIT, Copyright (c)
// 2025-2026 yetone.)
func SelectPermissionOption(options []PermissionOption, allow bool) string {
	byKind := func(kind string) string {
		for _, o := range options {
			if o.Kind == kind && o.OptionID != "" {
				return o.OptionID
			}
		}
		return ""
	}
	if allow {
		if id := byKind("allow_once"); id != "" {
			return id
		}
		for _, o := range options {
			if (strings.EqualFold(o.OptionID, "allow_once") || strings.EqualFold(o.OptionID, "allow")) &&
				!strings.HasPrefix(o.Kind, "reject") && o.Kind != "allow_always" {
				return o.OptionID
			}
		}
		for _, o := range options {
			if o.Kind == "allow_always" && sessionAllowOptionIDs[o.OptionID] {
				return o.OptionID
			}
		}
		if id := byKind("allow_always"); id != "" {
			return id
		}
		for _, o := range options {
			if strings.HasPrefix(o.Kind, "allow") && o.OptionID != "" {
				return o.OptionID
			}
		}
		return ""
	}
	if id := byKind("reject_once"); id != "" {
		return id
	}
	for _, o := range options {
		if strings.HasPrefix(o.Kind, "allow") {
			continue
		}
		if strings.EqualFold(o.OptionID, "reject_once") || strings.EqualFold(o.OptionID, "deny") || strings.EqualFold(o.OptionID, "reject") {
			return o.OptionID
		}
	}
	if id := byKind("reject_always"); id != "" {
		return id
	}
	for _, o := range options {
		if strings.HasPrefix(o.Kind, "reject") && o.OptionID != "" {
			return o.OptionID
		}
	}
	return ""
}

// isSideEffectKind reports the tool kinds that change files or run commands.
func isSideEffectKind(kind string) bool {
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "edit", "write", "delete", "move", "execute":
		return true
	}
	return false
}

func isReadOnlyKind(kind string) bool {
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "read", "search", "think":
		return true
	}
	return false
}

// isOwnMCPToolCall reports whether a permission request is for a tool served
// by this session's own loopback MCP bridge (which pi-go executes and gates
// itself, so the agent-side prompt is redundant).
//
// The decision rests only on what the agent, not the model, controls: the
// tool name the agent derived from the MCP server name it was given
// (`mcp_<server>_<tool>`), where <server> carries this session's random
// suffix and <tool> must be a tool the bridge really serves; or the agent's
// own `_meta`. Tool arguments are never consulted: a model can put
// `"ServerName": "pi"` into the arguments of a native command. A tool the
// agent classifies as an edit, delete, move or command is never the bridge.
func isOwnMCPToolCall(call PermissionToolCall, serverName string, hasTool func(string) bool) bool {
	serverName = strings.TrimSpace(serverName)
	if serverName == "" || isSideEffectKind(call.Kind) {
		return false
	}
	name := strings.TrimSpace(call.Name)
	if name == "" {
		name = strings.TrimSpace(call.ToolName)
	}
	for _, pfx := range []string{
		"mcp_" + serverName + "_",
		"mcp__" + serverName + "__",
		serverName + "__",
		serverName + ":",
		serverName + "/",
	} {
		rest, ok := strings.CutPrefix(name, pfx)
		if !ok || rest == "" {
			continue
		}
		if hasTool == nil || hasTool(rest) {
			return true
		}
	}
	if call.Meta != nil {
		for _, k := range []string{"providerIdentifier", "serverName", "mcpServer"} {
			if v, ok := call.Meta[k].(string); ok && v == serverName {
				return true
			}
		}
	}
	return false
}

// permissionPolicy is what the built-in (no PermissionHandler) decision reads.
type permissionPolicy struct {
	// Mode is the mode the host configured (DefaultMode when it configured
	// none). The agent's self-reported current mode is not consulted: only
	// an explicit host choice of "auto" unlocks side effects.
	Mode        string
	HasMCP      bool
	NativeTools bool
}

// defaultPermissionAllow is the decision when no PermissionHandler is set.
// Reads, searches and thinking are allowed. Everything else, notably
// write/edit/delete/move/execute, is denied unless the host explicitly
// configured Mode "auto"; and while pi-go's own tools are bridged without
// NativeTools, the agent's duplicate native side-effect tools are denied in
// every mode so all side effects go through pi-go's tools.
func defaultPermissionAllow(p permissionPolicy, call PermissionToolCall) bool {
	if isReadOnlyKind(call.Kind) {
		return true
	}
	if p.HasMCP && !p.NativeTools {
		return false
	}
	return strings.TrimSpace(p.Mode) == ModeAuto
}

func permissionSelected(optionID string) map[string]any {
	return map[string]any{
		"outcome": map[string]any{
			"outcome":  "selected",
			"optionId": optionID,
		},
	}
}

func permissionCancelled() map[string]any {
	return map[string]any{"outcome": map[string]any{"outcome": "cancelled"}}
}

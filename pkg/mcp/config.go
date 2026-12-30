// Package mcp implements Pi's MCP server configuration, connection manager,
// tool adaptation (direct / codemode / deferred), >20KB middle truncation,
// resource tools, and zero-copy InMemory Server embedding
// (matching @earendil-works/pi-coding-agent/extensions/mcp v1.9.0).
package mcp

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
)

const (
	OutputMaxBytes          = 20 * 1024
	MaxToolNameLength       = 64
	DefaultTimeoutSeconds   = 60
	ListResourcesTool       = "list_mcp_resources"
	ListResourceTmplsTool   = "list_mcp_resource_templates"
	ReadResourceTool        = "read_mcp_resource"
)

// ServerConfig describes one server entry in mcp.json or registered programmatically.
type ServerConfig struct {
	Type         string                        `json:"type,omitempty"` // "stdio", "http", "streamable-http", "in-memory"
	Protocol     string                        `json:"protocol,omitempty"` // "auto" or "2026-07-28"
	Command      string                        `json:"command,omitempty"`
	Args         []string                      `json:"args,omitempty"`
	Env          map[string]string             `json:"env,omitempty"`
	Cwd          string                        `json:"cwd,omitempty"`
	URL          string                        `json:"url,omitempty"`
	Headers      map[string]string             `json:"headers,omitempty"`
	Exposure     agent.ToolExposure            `json:"exposure,omitempty"` // "codemode" (default), "deferred", "direct", "hidden"
	ToolExposure map[string]agent.ToolExposure `json:"toolExposure,omitempty"`
	Enabled      *bool                         `json:"enabled,omitempty"`
	Timeout      float64                       `json:"timeout,omitempty"` // seconds
	Description  string                        `json:"description,omitempty"`

	// InMemoryServer allows embedding hosts (like agent-lite) to attach a *mcp.Server
	// directly in-process with zero TCP/HTTP/IPC overhead.
	InMemoryServer *gomcp.Server `json:"-"`
}

// IsEnabled reports whether this server entry is enabled (default true).
func (c ServerConfig) IsEnabled() bool {
	return c.Enabled == nil || *c.Enabled
}

// ToolExposureFor resolves the effective exposure for toolName on this server.
func (c ServerConfig) ToolExposureFor(toolName string) agent.ToolExposure {
	if len(c.ToolExposure) > 0 {
		if exp, ok := c.ToolExposure[toolName]; ok {
			return normalizeExposure(exp)
		}
		for pat, exp := range c.ToolExposure {
			if strings.Contains(pat, "*") && matchWildcard(pat, toolName) {
				return normalizeExposure(exp)
			}
		}
	}
	if c.Exposure != "" {
		return normalizeExposure(c.Exposure)
	}
	return agent.ExposureCodemode
}

func normalizeExposure(e agent.ToolExposure) agent.ToolExposure {
	if string(e) == "codemode-deferred" || e == "" {
		return agent.ExposureCodemode
	}
	return e
}

func matchWildcard(pattern, s string) bool {
	parts := strings.Split(pattern, "*")
	var re strings.Builder
	re.WriteByte('^')
	for i, p := range parts {
		if i > 0 {
			re.WriteString(".*")
		}
		re.WriteString(regexp.QuoteMeta(p))
	}
	re.WriteByte('$')
	ok, _ := regexp.MatchString(re.String(), s)
	return ok
}

// ServerEntry pairs a server name with its configuration and origin.
type ServerEntry struct {
	Name   string
	Config ServerConfig
	Source string
}

// LoadedConfig holds the merged global + project MCP configuration.
type LoadedConfig struct {
	Servers            []ServerEntry
	AutoEnableCodemode bool
	Errors             []string
}

type rawMCPFile struct {
	Schema             string                     `json:"$schema,omitempty"`
	AutoEnableCodemode *bool                      `json:"autoEnableCodemode"`
	MCPServers         map[string]json.RawMessage `json:"mcpServers"`
}

// LoadConfig reads global <agentDir>/mcp.json and (when projectTrusted) <cwd>/.pi/mcp.json.
func LoadConfig(agentDir, cwd string, projectTrusted bool) LoadedConfig {
	out := LoadedConfig{
		AutoEnableCodemode: true,
	}
	byName := make(map[string]ServerEntry)
	var order []string

	loadFile := func(path string, isProject bool) {
		data, err := os.ReadFile(path)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				out.Errors = append(out.Errors, fmt.Sprintf("%s: %v", path, err))
			}
			return
		}
		var parsed rawMCPFile
		if err := json.Unmarshal(ai.StripJSONComments(data), &parsed); err != nil {
			out.Errors = append(out.Errors, fmt.Sprintf("%s: %v", path, err))
			return
		}
		if parsed.AutoEnableCodemode != nil {
			out.AutoEnableCodemode = *parsed.AutoEnableCodemode
		}
		names := make([]string, 0, len(parsed.MCPServers))
		for n := range parsed.MCPServers {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, name := range names {
			var sc ServerConfig
			if err := json.Unmarshal(parsed.MCPServers[name], &sc); err != nil {
				out.Errors = append(out.Errors, fmt.Sprintf("%s server %q: %v", path, name, err))
				continue
			}
			// Project override without command/url/type patches enabled/exposure/toolExposure on global entry.
			if isProject && sc.Command == "" && sc.URL == "" && sc.Type == "" {
				if prev, exists := byName[name]; exists {
					if sc.Enabled != nil {
						prev.Config.Enabled = sc.Enabled
					}
					if sc.Exposure != "" {
						prev.Config.Exposure = sc.Exposure
					}
					if sc.ToolExposure != nil {
						prev.Config.ToolExposure = sc.ToolExposure
					}
					byName[name] = prev
					continue
				}
			}
			if sc.Protocol != "" && sc.Protocol != "auto" && sc.Protocol != "2026-07-28" {
				out.Errors = append(out.Errors, fmt.Sprintf("%s server %q: unsupported protocol %q (expected \"auto\" or \"2026-07-28\")", path, name, sc.Protocol))
				continue
			}
			// Names that differ only in `-` and `_` share a namespace.
			nsConflict := ""
			for other := range byName {
				if other != name && Namespace(other) == Namespace(name) {
					nsConflict = other
					break
				}
			}
			if nsConflict != "" {
				out.Errors = append(out.Errors, fmt.Sprintf("%s server %q conflicts with %q", path, name, nsConflict))
				continue
			}
			if _, exists := byName[name]; !exists {
				order = append(order, name)
			}
			byName[name] = ServerEntry{
				Name:   name,
				Config: sc,
				Source: path,
			}
		}
	}

	if agentDir != "" {
		loadFile(filepath.Join(agentDir, "mcp.json"), false)
	}
	if projectTrusted && cwd != "" {
		loadFile(filepath.Join(cwd, ".pi", "mcp.json"), true)
	}

	for _, name := range order {
		if entry, ok := byName[name]; ok {
			out.Servers = append(out.Servers, entry)
		}
	}
	return out
}

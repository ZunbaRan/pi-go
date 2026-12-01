package mcp

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/tools"
)

// Namespace returns Pi's canonical MCP namespace for server: mcp__<server>.
func Namespace(server string) string {
	return "mcp__" + strings.ReplaceAll(server, "-", "_")
}

// CreateToolName builds mcp__<server>__<tool>, sanitizing non-[A-Za-z0-9_] to '_'
// and shortening with an 8-char SHA-256 suffix when >64 chars or colliding.
func CreateToolName(server, tool string, isTaken func(string) bool) string {
	raw := fmt.Sprintf("mcp__%s__%s", server, tool)
	var sb strings.Builder
	sb.Grow(len(raw))
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' {
			sb.WriteByte(c)
		} else {
			sb.WriteByte('_')
		}
	}
	sanitized := sb.String()
	taken := isTaken != nil && isTaken(sanitized)
	if len(sanitized) <= MaxToolNameLength && !taken {
		return sanitized
	}
	sum := sha256.Sum256([]byte(server + "\x00" + tool))
	hash := hex.EncodeToString(sum[:])[:8]
	prefixLen := MaxToolNameLength - len(hash) - 1
	if prefixLen > len(sanitized) {
		prefixLen = len(sanitized)
	}
	return sanitized[:prefixLen] + "_" + hash
}

type headerRoundTripper struct {
	base    http.RoundTripper
	headers map[string]string
}

func (rt *headerRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	clone := req.Clone(req.Context())
	for k, v := range rt.headers {
		clone.Header.Set(k, v)
	}
	base := rt.base
	if base == nil {
		base = http.DefaultTransport
	}
	return base.RoundTrip(clone)
}

func expandHome(p string) string {
	if p == "~" {
		if h, err := os.UserHomeDir(); err == nil {
			return h
		}
	}
	if strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if h, err := os.UserHomeDir(); err == nil {
			return filepath.Join(h, p[2:])
		}
	}
	return p
}

// Connection manages a single MCP server connection and its discovered tools/resources.
type Connection struct {
	Entry ServerEntry
	Cwd   string
	Env   map[string]string

	mu           sync.Mutex
	session      *gomcp.ClientSession
	serverSess   *gomcp.ServerSession
	tools        []*gomcp.Tool
	hasResources bool
	instructions string
	closed       bool
}

func (c *Connection) timeout() time.Duration {
	secs := c.Entry.Config.Timeout
	if secs <= 0 {
		secs = DefaultTimeoutSeconds
	}
	return time.Duration(secs * float64(time.Second))
}

// Connect establishes (or returns an active) MCP ClientSession.
func (c *Connection) Connect(ctx context.Context) (*gomcp.ClientSession, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, fmt.Errorf("MCP server %q is closed", c.Entry.Name)
	}
	if c.session != nil {
		return c.session, nil
	}
	return c.connectLocked(ctx)
}

func (c *Connection) connectLocked(ctx context.Context) (*gomcp.ClientSession, error) {
	cfg := c.Entry.Config
	client := gomcp.NewClient(&gomcp.Implementation{
		Name:    "pi-go",
		Version: "1.7.0",
	}, nil)

	var transport gomcp.Transport
	switch {
	case cfg.InMemoryServer != nil:
		srvTrans, cliTrans := gomcp.NewInMemoryTransports()
		srvSess, err := cfg.InMemoryServer.Connect(context.Background(), srvTrans, nil)
		if err != nil {
			return nil, fmt.Errorf("MCP in-memory server %q connect: %w", c.Entry.Name, err)
		}
		c.serverSess = srvSess
		transport = cliTrans

	case cfg.URL != "":
		resolvedHeaders := make(map[string]string, len(cfg.Headers))
		for k, v := range cfg.Headers {
			resolvedHeaders[k] = ai.ResolveConfigValue(v, c.Env)
		}
		httpCli := &http.Client{
			Transport: &headerRoundTripper{
				base:    http.DefaultTransport,
				headers: resolvedHeaders,
			},
		}
		transport = &gomcp.StreamableClientTransport{
			Endpoint:             ai.ExpandEnvPlaceholders(cfg.URL, c.Env),
			HTTPClient:           httpCli,
			DisableStandaloneSSE: true,
		}

	case cfg.Command != "":
		cmdBin := expandHome(cfg.Command)
		args := make([]string, len(cfg.Args))
		for i, a := range cfg.Args {
			args[i] = expandHome(a)
		}
		cmd := exec.Command(cmdBin, args...)
		dir := c.Cwd
		if cfg.Cwd != "" {
			dir = tools.ResolvePath(cfg.Cwd, c.Cwd)
		}
		cmd.Dir = dir
		envSlice := os.Environ()
		for k, v := range c.Env {
			envSlice = append(envSlice, k+"="+v)
		}
		for k, v := range cfg.Env {
			envSlice = append(envSlice, k+"="+ai.ResolveConfigValue(v, c.Env))
		}
		cmd.Env = envSlice
		transport = &gomcp.CommandTransport{Command: cmd}

	default:
		return nil, fmt.Errorf("MCP server %q requires url, command, or InMemoryServer", c.Entry.Name)
	}

	connCtx, cancel := context.WithTimeout(ctx, c.timeout())
	defer cancel()

	cs, err := client.Connect(connCtx, transport, nil)
	if err != nil {
		return nil, fmt.Errorf("MCP server %q failed to connect: %w", c.Entry.Name, err)
	}

	if initRes := cs.InitializeResult(); initRes != nil {
		c.instructions = strings.TrimSpace(initRes.Instructions)
		if initRes.Capabilities != nil && initRes.Capabilities.Resources != nil {
			c.hasResources = true
		}
	}

	// Discover tools (paginate via ListTools)
	var discovered []*gomcp.Tool
	var cursor string
	for {
		res, lErr := cs.ListTools(connCtx, &gomcp.ListToolsParams{Cursor: cursor})
		if lErr != nil {
			// Server may offer resources/prompts only without tools capability.
			break
		}
		discovered = append(discovered, res.Tools...)
		if res.NextCursor == "" {
			break
		}
		cursor = res.NextCursor
	}
	c.tools = discovered
	c.session = cs
	return cs, nil
}

// CallTool invokes a tool on this MCP server with timeout + context cancellation.
func (c *Connection) CallTool(ctx context.Context, toolName string, args map[string]any) (*gomcp.CallToolResult, error) {
	cs, err := c.Connect(ctx)
	if err != nil {
		return nil, err
	}
	if args == nil {
		args = map[string]any{}
	}
	callCtx, cancel := context.WithTimeout(ctx, c.timeout())
	defer cancel()

	res, err := cs.CallTool(callCtx, &gomcp.CallToolParams{
		Name:      toolName,
		Arguments: args,
	})
	if err != nil && ctx.Err() == nil {
		// Reconnect once if transport dropped / session expired.
		c.mu.Lock()
		if c.session == cs {
			_ = cs.Close()
			c.session = nil
		}
		c.mu.Unlock()
		cs2, rErr := c.Connect(ctx)
		if rErr == nil {
			callCtx2, cancel2 := context.WithTimeout(ctx, c.timeout())
			defer cancel2()
			return cs2.CallTool(callCtx2, &gomcp.CallToolParams{
				Name:      toolName,
				Arguments: args,
			})
		}
	}
	return res, err
}

// Close shuts down the connection cleanly.
func (c *Connection) Close() error {
	c.mu.Lock()
	c.closed = true
	cs := c.session
	ss := c.serverSess
	c.session = nil
	c.serverSess = nil
	c.mu.Unlock()
	if cs != nil {
		_ = cs.Close()
	}
	if ss != nil {
		_ = ss.Close()
	}
	return nil
}

// Manager coordinates multiple MCP servers and synthesizes Pi-compatible AgentTools.
type Manager struct {
	mu                 sync.Mutex
	connections        []*Connection
	byName             map[string]*Connection
	autoEnableCodemode bool
	hasCodemodeTools   bool
	hasDeferredTools   bool
}

// Options configures a new MCP Manager.
type Options struct {
	Entries            []ServerEntry
	Cwd                string
	Env                map[string]string
	AutoEnableCodemode bool
}

// NewManager creates an MCP Manager from configured entries.
func NewManager(opts Options) *Manager {
	m := &Manager{
		byName:             make(map[string]*Connection),
		autoEnableCodemode: opts.AutoEnableCodemode,
	}
	for _, entry := range opts.Entries {
		if !entry.Config.IsEnabled() {
			continue
		}
		conn := &Connection{
			Entry: entry,
			Cwd:   opts.Cwd,
			Env:   opts.Env,
		}
		m.connections = append(m.connections, conn)
		m.byName[entry.Name] = conn
	}
	return m
}

// ConnectAll connects all configured MCP servers concurrently and builds their AgentTools.
func (m *Manager) ConnectAll(ctx context.Context) ([]agent.Tool, []error) {
	m.mu.Lock()
	conns := append([]*Connection(nil), m.connections...)
	m.mu.Unlock()

	var wg sync.WaitGroup
	errs := make([]error, len(conns))
	for i, conn := range conns {
		wg.Add(1)
		go func(idx int, c *Connection) {
			defer wg.Done()
			_, errs[idx] = c.Connect(ctx)
		}(i, conn)
	}
	wg.Wait()

	var nonNilErrs []error
	for _, e := range errs {
		if e != nil {
			nonNilErrs = append(nonNilErrs, e)
		}
	}

	taken := make(map[string]bool)
	var adapted []agent.Tool
	anyResources := false
	hasCodemode := false
	hasDeferred := false

	for _, conn := range conns {
		conn.mu.Lock()
		srvTools := append([]*gomcp.Tool(nil), conn.tools...)
		hasRes := conn.hasResources
		instructions := conn.instructions
		conn.mu.Unlock()

		if hasRes {
			anyResources = true
		}
		ns := &agent.ToolNamespace{
			Name:         Namespace(conn.Entry.Name),
			Description:  conn.Entry.Config.Description,
			Instructions: instructions,
		}

		for _, mt := range srvTools {
			rawExp := conn.Entry.Config.ToolExposureFor(mt.Name)
			if rawExp == agent.ExposureHidden {
				continue
			}
			if rawExp == agent.ExposureCodemode {
				hasCodemode = true
			}
			if rawExp == agent.ExposureDeferred {
				hasDeferred = true
			}
			name := CreateToolName(conn.Entry.Name, mt.Name, func(cand string) bool {
				return taken[cand]
			})
			taken[name] = true
			adapted = append(adapted, adaptMCPTool(conn, mt, name, rawExp, ns, func() bool { return anyResources }))
		}
	}

	if anyResources {
		adapted = append(adapted, m.buildResourceTools()...)
	}

	m.mu.Lock()
	m.hasCodemodeTools = hasCodemode
	m.hasDeferredTools = hasDeferred
	m.mu.Unlock()

	return adapted, nonNilErrs
}

// ShouldAutoEnableCodemode reports whether codemode should be auto-activated.
func (m *Manager) ShouldAutoEnableCodemode() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.autoEnableCodemode && m.hasCodemodeTools
}

// HasDeferredTools reports whether any MCP tool uses deferred exposure (requiring tool_search).
func (m *Manager) HasDeferredTools() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.hasDeferredTools
}

// Close closes all server connections.
func (m *Manager) Close() error {
	m.mu.Lock()
	conns := append([]*Connection(nil), m.connections...)
	m.mu.Unlock()
	for _, c := range conns {
		_ = c.Close()
	}
	return nil
}

func adaptMCPTool(
	conn *Connection,
	mt *gomcp.Tool,
	adaptedName string,
	exposure agent.ToolExposure,
	ns *agent.ToolNamespace,
	readableResources func() bool,
) agent.Tool {
	serverName := conn.Entry.Name
	origName := mt.Name

	desc := strings.TrimSpace(mt.Description)
	if desc == "" {
		if mt.Title != "" {
			desc = mt.Title
		} else {
			desc = fmt.Sprintf("MCP tool %s from server %s", origName, serverName)
		}
	}

	params := normalizeInputSchema(mt.InputSchema)
	outSchema := createMCPResultSchema(mt.OutputSchema)

	return agent.Tool{
		Name:         adaptedName,
		Label:        fmt.Sprintf("%s/%s", serverName, origName),
		Description:  desc,
		Parameters:   params,
		OutputSchema: outSchema,
		Exposure:     exposure,
		Namespace:    ns,
		Execute: func(ctx context.Context, _ string, callParams map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			res, err := conn.CallTool(ctx, origName, callParams)
			if err != nil {
				return agent.ToolResult{}, err
			}
			return convertMCPResult(serverName, origName, res, readableResources != nil && readableResources()), nil
		},
	}
}

func normalizeInputSchema(raw any) map[string]any {
	var m map[string]any
	switch v := raw.(type) {
	case map[string]any:
		m = make(map[string]any, len(v)+2)
		for k, val := range v {
			m[k] = val
		}
	default:
		if raw != nil {
			if b, err := json.Marshal(raw); err == nil {
				_ = json.Unmarshal(b, &m)
			}
		}
	}
	if m == nil {
		m = map[string]any{}
	}
	if _, ok := m["type"]; !ok {
		m["type"] = "object"
	}
	if _, ok := m["properties"]; !ok {
		m["properties"] = map[string]any{}
	}
	return m
}

func createMCPResultSchema(structuredSchema any) map[string]any {
	props := map[string]any{
		"content": map[string]any{
			"type":  "array",
			"items": map[string]any{"type": "object"},
		},
		"isError": map[string]any{"type": "boolean"},
	}
	if structuredSchema != nil {
		props["structuredContent"] = structuredSchema
	}
	return map[string]any{
		"type":       "object",
		"properties": props,
		"required":   []any{"content"},
	}
}

func convertMCPResult(server, tool string, res *gomcp.CallToolResult, readableResources bool) agent.ToolResult {
	var blocks []ai.ContentBlock
	var scriptBlocks []any

	for _, c := range res.Content {
		if b, err := c.MarshalJSON(); err == nil {
			var generic any
			if json.Unmarshal(b, &generic) == nil {
				scriptBlocks = append(scriptBlocks, generic)
			}
		}
		switch item := c.(type) {
		case *gomcp.TextContent:
			blocks = append(blocks, ai.TextBlock(item.Text))
		case *gomcp.ImageContent:
			blocks = append(blocks, ai.ImageBlock(base64.StdEncoding.EncodeToString(item.Data), item.MIMEType))
		case *gomcp.ResourceLink:
			var details []string
			if item.MIMEType != "" {
				details = append(details, item.MIMEType)
			}
			if item.Size != nil {
				details = append(details, tools.FormatSize(int(*item.Size)))
			}
			title := item.Title
			if title == "" {
				title = item.Name
			}
			readHint := ""
			if readableResources {
				readHint = fmt.Sprintf(". Read it with %s (server %q)", ReadResourceTool, server)
			}
			descSuffix := ""
			if item.Description != "" {
				descSuffix = ": " + item.Description
			}
			detStr := ""
			if len(details) > 0 {
				detStr = fmt.Sprintf(" (%s)", strings.Join(details, ", "))
			}
			blocks = append(blocks, ai.TextBlock(fmt.Sprintf("[Resource %s %q%s%s%s]", item.URI, title, detStr, descSuffix, readHint)))
		case *gomcp.EmbeddedResource:
			if item.Resource != nil {
				if item.Resource.Text != "" {
					blocks = append(blocks, ai.TextBlock(item.Resource.Text))
				} else if len(item.Resource.Blob) > 0 {
					if strings.HasPrefix(item.Resource.MIMEType, "image/") {
						blocks = append(blocks, ai.ImageBlock(base64.StdEncoding.EncodeToString(item.Resource.Blob), item.Resource.MIMEType))
					} else {
						p, err := tools.WriteOutputTempFile("pi-mcp", filepath.Ext(item.Resource.URI), item.Resource.Blob)
						if err == nil {
							blocks = append(blocks, ai.TextBlock(fmt.Sprintf("[Binary resource %s saved to %s]", item.Resource.URI, p)))
						}
					}
				}
			}
		}
	}

	if len(blocks) == 0 && res.StructuredContent != nil {
		if b, err := json.Marshal(res.StructuredContent); err == nil {
			blocks = append(blocks, ai.TextBlock(string(b)))
		}
	}
	if res.IsError && textOfBlocks(blocks) == "" {
		blocks = append(blocks, ai.TextBlock(fmt.Sprintf("MCP tool %s/%s returned an error", server, tool)))
	}

	limitedBlocks, fullPath := limitMCPContent(blocks)
	details := map[string]any{
		"server": server,
		"tool":   tool,
	}
	if fullPath != "" {
		details["fullOutputPath"] = fullPath
	}

	if scriptBlocks == nil {
		scriptBlocks = []any{}
	}
	scriptResult := map[string]any{
		"content": scriptBlocks,
		"isError": res.IsError,
	}
	if res.StructuredContent != nil {
		scriptResult["structuredContent"] = res.StructuredContent
	}

	return agent.ToolResult{
		Content:           limitedBlocks,
		Details:           details,
		StructuredContent: scriptResult,
		IsError:           res.IsError,
	}
}

func textOfBlocks(blocks []ai.ContentBlock) string {
	var parts []string
	for _, b := range blocks {
		if b.Type == ai.ContentText {
			parts = append(parts, b.Text)
		}
	}
	return strings.Join(parts, "\n")
}

func limitMCPContent(blocks []ai.ContentBlock) ([]ai.ContentBlock, string) {
	combined := textOfBlocks(blocks)
	trunc := tools.TruncateMiddle(combined, OutputMaxBytes)
	if !trunc.Truncated {
		return blocks, ""
	}
	fullPath, err := tools.WriteOutputTempFile("pi-mcp", ".txt", []byte(combined))
	where := ""
	if err == nil {
		where = fmt.Sprintf("[Full output: %s (read it with offset/limit)]", fullPath)
	} else {
		where = fmt.Sprintf("[Could not save the full output: %v]", err)
	}
	tokens := int(math.Ceil(float64(trunc.TotalBytes) / 4.0))
	txt := fmt.Sprintf("Warning: truncated output (original token count: %d)\nTotal output lines: %d\n\n%s\n\n%s",
		tokens, trunc.TotalLines, trunc.Content, where)
	out := []ai.ContentBlock{ai.TextBlock(txt)}
	for _, b := range blocks {
		if b.Type == ai.ContentImage {
			out = append(out, b)
		}
	}
	return out, fullPath
}

func (m *Manager) buildResourceTools() []agent.Tool {
	listRes := agent.Tool{
		Name:        ListResourcesTool,
		Label:       ListResourcesTool,
		Description: "List resources offered by connected MCP servers.",
		Exposure:    agent.ExposureDeferred,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"server": map[string]any{"type": "string", "description": "Optional MCP server name filter"},
			},
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			srvFilter, _ := params["server"].(string)
			m.mu.Lock()
			conns := append([]*Connection(nil), m.connections...)
			m.mu.Unlock()

			var items []map[string]any
			for _, conn := range conns {
				if srvFilter != "" && conn.Entry.Name != srvFilter {
					continue
				}
				cs, err := conn.Connect(ctx)
				if err != nil {
					continue
				}
				res, err := cs.ListResources(ctx, nil)
				if err != nil {
					continue
				}
				for _, r := range res.Resources {
					items = append(items, map[string]any{
						"server":      conn.Entry.Name,
						"uri":         r.URI,
						"name":        r.Name,
						"description": r.Description,
						"mimeType":    r.MIMEType,
					})
				}
			}
			b, _ := json.MarshalIndent(items, "", "  ")
			return agent.TextToolResult(string(b)), nil
		},
	}

	readRes := agent.Tool{
		Name:        ReadResourceTool,
		Label:       ReadResourceTool,
		Description: "Read a resource by URI from a connected MCP server.",
		Exposure:    agent.ExposureDeferred,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"server": map[string]any{"type": "string", "description": "MCP server name"},
				"uri":    map[string]any{"type": "string", "description": "Resource URI to read"},
			},
			"required": []any{"server", "uri"},
		},
		Execute: func(ctx context.Context, _ string, params map[string]any, _ agent.ToolUpdateCallback, _ *agent.ToolCallContext) (agent.ToolResult, error) {
			srv, _ := params["server"].(string)
			uri, _ := params["uri"].(string)
			m.mu.Lock()
			conn, ok := m.byName[srv]
			m.mu.Unlock()
			if !ok {
				return agent.ToolResult{}, fmt.Errorf("Unknown MCP server %q", srv)
			}
			cs, err := conn.Connect(ctx)
			if err != nil {
				return agent.ToolResult{}, err
			}
			res, err := cs.ReadResource(ctx, &gomcp.ReadResourceParams{URI: uri})
			if err != nil {
				return agent.ToolResult{}, err
			}
			var texts []string
			for _, c := range res.Contents {
				if c.Text != "" {
					texts = append(texts, c.Text)
				}
			}
			if len(texts) == 0 {
				return agent.TextToolResult("(empty resource)"), nil
			}
			return agent.TextToolResult(strings.Join(texts, "\n")), nil
		},
	}

	return []agent.Tool{listRes, readRes}
}

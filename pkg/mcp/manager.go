package mcp

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/tools"
)

const StatelessProtocolVersion = "2026-07-28"

// CloseTimeout bounds how long closing a server connection waits for its session to shut down.
// A stdio server whose launcher exited and left a process holding its output open never reports
// end of stream, which used to hang exit, reload and disabling the server (Pi 1.9.1 #12749).
const CloseTimeout = 2500 * time.Millisecond

// runBounded runs fn on its own goroutine and reports whether it returned within d.
func runBounded(d time.Duration, fn func()) bool {
	done := make(chan struct{})
	go func() {
		defer close(done)
		fn()
	}()
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-done:
		return true
	case <-timer.C:
		return false
	}
}

// IsInputSchemaDeclarable reports whether every property name in schema matches ^[a-zA-Z0-9_.-]{1,64}$
// (matching pi-mcp v1.9.0 isMcpInputSchemaDeclarable).
func IsInputSchemaDeclarable(schema any) bool {
	return ai.IsToolSchemaDeclarable(schema)
}

// ServerSummary extracts a server's one-line summary for system prompts from configured description
// or server instructions, skipping heading lines ending in ':' when a non-empty line follows
// (matching pi-mcp v1.9.0 mcpServerSummary).
func ServerSummary(description, instructions string) string {
	src := strings.TrimSpace(description)
	if src == "" {
		src = strings.TrimSpace(instructions)
	}
	if src == "" {
		return ""
	}
	rawLines := strings.Split(src, "\n")
	lines := make([]string, 0, len(rawLines))
	for _, l := range rawLines {
		lines = append(lines, strings.TrimSpace(l))
	}
	for _, l := range lines {
		if l != "" && !strings.HasSuffix(l, ":") {
			return l
		}
	}
	for _, l := range lines {
		if l != "" {
			return l
		}
	}
	return ""
}

func comparableIdent(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'A' && c <= 'Z':
			b.WriteByte(c + ('a' - 'A'))
		case (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'):
			b.WriteByte(c)
		}
	}
	return b.String()
}

// ReachesServer reports whether a script reach set (from codemode.GetScriptReach) touches server,
// comparing case- and punctuation-insensitively (`tools.MCP__Docs__search` or `tools.mcp.docs.search`).
func ReachesServer(reachAll bool, tokens []string, server string) bool {
	if reachAll {
		return true
	}
	ns := comparableIdent(Namespace(server))
	if ns == "" {
		return false
	}
	for _, tok := range tokens {
		if strings.Contains(comparableIdent(tok), ns) {
			return true
		}
	}
	return false
}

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

// statelessHTTPClient implements MCP 2026-07-28 stateless JSON-RPC over HTTP (`server/discover` + `_meta`).
type statelessHTTPClient struct {
	endpoint string
	client   *http.Client
	nextID   atomic.Int64
}

func (s *statelessHTTPClient) call(ctx context.Context, method string, params map[string]any) (map[string]any, error) {
	reqParams := make(map[string]any, len(params)+1)
	for k, v := range params {
		reqParams[k] = v
	}
	meta := map[string]any{
		"io.modelcontextprotocol/protocolVersion":    StatelessProtocolVersion,
		"io.modelcontextprotocol/clientInfo":         map[string]any{"name": "pi-go", "version": "1.9.0"},
		"io.modelcontextprotocol/clientCapabilities": map[string]any{},
	}
	if existingMeta, ok := reqParams["_meta"].(map[string]any); ok {
		for k, v := range existingMeta {
			if _, reserved := meta[k]; !reserved {
				meta[k] = v
			}
		}
	}
	reqParams["_meta"] = meta

	rpcReq := map[string]any{
		"jsonrpc": "2.0",
		"id":      s.nextID.Add(1),
		"method":  method,
		"params":  reqParams,
	}
	bodyBytes, err := json.Marshal(rpcReq)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, s.endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "application/json, text/event-stream")

	resp, err := s.client.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 16*1024*1024))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBody)))
	}

	var rpcResp struct {
		Result map[string]any `json:"result"`
		Error  *struct {
			Code    int    `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(respBody, &rpcResp); err != nil {
		return nil, err
	}
	if rpcResp.Error != nil {
		return nil, fmt.Errorf("MCP error (%d): %s", rpcResp.Error.Code, rpcResp.Error.Message)
	}
	return rpcResp.Result, nil
}

// Connection manages a single MCP server connection and its discovered tools/resources.
type Connection struct {
	Entry ServerEntry
	Cwd   string
	Env   map[string]string

	mu           sync.Mutex
	session      *gomcp.ClientSession
	serverSess   *gomcp.ServerSession
	stateless    *statelessHTTPClient
	stdioCmd     *exec.Cmd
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

// Connect establishes (or returns an active) MCP ClientSession (or stateless 2026-07-28 session).
func (c *Connection) Connect(ctx context.Context) (*gomcp.ClientSession, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, fmt.Errorf("MCP server %q is closed", c.Entry.Name)
	}
	if c.session != nil || c.stateless != nil {
		return c.session, nil
	}
	return c.connectLocked(ctx)
}

func (c *Connection) connectStatelessLocked(ctx context.Context, endpoint string, httpCli *http.Client) error {
	sc := &statelessHTTPClient{endpoint: endpoint, client: httpCli}
	disc, err := sc.call(ctx, "server/discover", nil)
	if err != nil {
		return err
	}
	if inst, ok := disc["instructions"].(string); ok {
		c.instructions = strings.TrimSpace(inst)
	}
	if caps, ok := disc["capabilities"].(map[string]any); ok {
		if _, hasRes := caps["resources"]; hasRes {
			c.hasResources = true
		}
	}
	var discovered []*gomcp.Tool
	var cursor string
	for page := 0; page < 1000; page++ {
		var p map[string]any
		if cursor != "" {
			p = map[string]any{"cursor": cursor}
		}
		resMap, lErr := sc.call(ctx, "tools/list", p)
		if lErr != nil {
			break
		}
		if rawTools, ok := resMap["tools"]; ok {
			if b, err := json.Marshal(rawTools); err == nil {
				var pageTools []*gomcp.Tool
				if json.Unmarshal(b, &pageTools) == nil {
					discovered = append(discovered, pageTools...)
				}
			}
		}
		nextCur, _ := resMap["nextCursor"].(string)
		if nextCur == "" {
			break
		}
		cursor = nextCur
	}
	c.tools = discovered
	c.stateless = sc
	return nil
}

func (c *Connection) connectLocked(ctx context.Context) (*gomcp.ClientSession, error) {
	cfg := c.Entry.Config
	client := gomcp.NewClient(&gomcp.Implementation{
		Name:    "pi-go",
		Version: "1.9.0",
	}, nil)

	connCtx, cancel := context.WithTimeout(ctx, c.timeout())
	defer cancel()

	var transport gomcp.Transport
	var httpEndpoint string
	var httpCli *http.Client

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
		httpCli = &http.Client{
			Transport: &headerRoundTripper{
				base:    http.DefaultTransport,
				headers: resolvedHeaders,
			},
		}
		httpEndpoint = ai.ExpandEnvPlaceholders(cfg.URL, c.Env)
		if cfg.Protocol == StatelessProtocolVersion {
			if err := c.connectStatelessLocked(connCtx, httpEndpoint, httpCli); err != nil {
				return nil, fmt.Errorf("MCP server %q failed stateless discover: %w", c.Entry.Name, err)
			}
			return nil, nil
		}
		transport = &gomcp.StreamableClientTransport{
			Endpoint:             httpEndpoint,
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
		// Put stdio MCP child into its own process group so wrapper children exit with the server.
		tools.ConfigureProcessGroup(cmd)
		c.stdioCmd = cmd
		transport = &gomcp.CommandTransport{Command: cmd}

	default:
		return nil, fmt.Errorf("MCP server %q requires url, command, or InMemoryServer", c.Entry.Name)
	}

	cs, err := client.Connect(connCtx, transport, nil)
	if err != nil {
		// Auto-fallback to stateless MCP 2026-07-28 (`server/discover`) when an HTTP server rejects `initialize`.
		if httpCli != nil && httpEndpoint != "" && cfg.Protocol != "legacy" {
			discCtx, discCancel := context.WithTimeout(connCtx, min(c.timeout(), 10*time.Second))
			discErr := c.connectStatelessLocked(discCtx, httpEndpoint, httpCli)
			discCancel()
			if discErr == nil {
				return nil, nil
			}
		}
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

	c.mu.Lock()
	sc := c.stateless
	c.mu.Unlock()
	if sc != nil {
		resMap, sErr := sc.call(callCtx, "tools/call", map[string]any{
			"name":      toolName,
			"arguments": args,
		})
		if sErr != nil {
			return nil, sErr
		}
		b, err := json.Marshal(resMap)
		if err != nil {
			return nil, err
		}
		var out gomcp.CallToolResult
		if err := json.Unmarshal(b, &out); err != nil {
			return nil, err
		}
		return &out, nil
	}

	res, err := cs.CallTool(callCtx, &gomcp.CallToolParams{
		Name:      toolName,
		Arguments: args,
	})
	if err != nil && ctx.Err() == nil {
		// Reconnect once if transport dropped / session expired.
		c.mu.Lock()
		if c.session == cs {
			runBounded(CloseTimeout, func() { _ = cs.Close() })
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

// Close shuts down the connection cleanly (terminating the full process group for stdio servers).
func (c *Connection) Close() error {
	c.mu.Lock()
	c.closed = true
	cs := c.session
	ss := c.serverSess
	cmd := c.stdioCmd
	c.session = nil
	c.serverSess = nil
	c.stateless = nil
	c.stdioCmd = nil
	c.mu.Unlock()
	// Closing the session waits for the transport: for a stdio server that is its process exiting
	// and its pipes reaching end of stream. Give up after CloseTimeout, then terminate the whole
	// process group, which also ends lingering children that kept the pipes open.
	if cs != nil || ss != nil {
		runBounded(CloseTimeout, func() {
			if cs != nil {
				_ = cs.Close()
			}
			if ss != nil {
				_ = ss.Close()
			}
		})
	}
	if cmd != nil {
		tools.TerminateProcessGroup(cmd, nil, 150*time.Millisecond)
	}
	return nil
}

// Instructions returns the server's initialize/discover instructions (if connected).
func (c *Connection) Instructions() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.instructions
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
		summary := ServerSummary(conn.Entry.Config.Description, instructions)
		if utf8.RuneCountInString(summary) > 250 {
			r := []rune(summary)
			summary = strings.TrimRight(string(r[:249]), " \t") + "…"
		}
		ns := &agent.ToolNamespace{
			Name:         Namespace(conn.Entry.Name),
			Aliases:      []string{conn.Entry.Name},
			Description:  summary,
			Instructions: instructions,
		}

		// Like Codex & Pi 1.9.0, all tools on the same server whose names sanitize to the same identifier
		// receive hash suffixes so neither depends on list order.
		plainCounts := make(map[string]int, len(srvTools))
		seenOrig := make(map[string]bool, len(srvTools))
		for _, mt := range srvTools {
			if seenOrig[mt.Name] {
				continue
			}
			seenOrig[mt.Name] = true
			plainCounts[CreateToolName(conn.Entry.Name, mt.Name, nil)]++
		}

		for _, mt := range srvTools {
			rawExp := conn.Entry.Config.ToolExposureFor(mt.Name)
			if rawExp == agent.ExposureHidden {
				continue
			}
			// Auto-demote direct MCP tools with provider-rejected parameter names (e.g. "$vectorSearch")
			// to codemode exposure so they never break LLM tool declarations.
			if rawExp == agent.ExposureDirect && !IsInputSchemaDeclarable(mt.InputSchema) {
				rawExp = agent.ExposureCodemode
			}
			if rawExp == agent.ExposureCodemode {
				hasCodemode = true
			}
			if rawExp == agent.ExposureDeferred {
				hasDeferred = true
			}
			name := CreateToolName(conn.Entry.Name, mt.Name, func(cand string) bool {
				return taken[cand] || plainCounts[cand] > 1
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
	// Close servers concurrently so one slow server does not add its wait to every other one.
	var wg sync.WaitGroup
	for _, c := range conns {
		wg.Add(1)
		go func(conn *Connection) {
			defer wg.Done()
			_ = conn.Close()
		}(c)
	}
	wg.Wait()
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

var (
	mcpSchemaDataKeywords = map[string]bool{
		"const": true, "enum": true, "default": true, "examples": true,
	}
	mcpSchemaMapKeywords = map[string]bool{
		"properties": true, "patternProperties": true, "dependentSchemas": true,
		"dependencies": true, "$defs": true, "definitions": true,
	}
)

func relocateMCPSchema(schema any, pointer string) any {
	switch v := schema.(type) {
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = relocateMCPSchema(item, pointer)
		}
		return out
	case map[string]any:
		relocated := make(map[string]any, len(v))
		for k, val := range v {
			if k == "$ref" {
				if s, ok := val.(string); ok && (s == "#" || strings.HasPrefix(s, "#/")) {
					relocated[k] = pointer + s[1:]
					continue
				}
			}
			if mcpSchemaDataKeywords[k] {
				relocated[k] = val
				continue
			}
			if mcpSchemaMapKeywords[k] {
				if subMap, ok := val.(map[string]any); ok && subMap != nil {
					mCopy := make(map[string]any, len(subMap))
					for name, sub := range subMap {
						mCopy[name] = relocateMCPSchema(sub, pointer)
					}
					relocated[k] = mCopy
					continue
				}
			}
			relocated[k] = relocateMCPSchema(val, pointer)
		}
		return relocated
	default:
		if schema != nil {
			if b, err := json.Marshal(schema); err == nil {
				var asMap any
				if json.Unmarshal(b, &asMap) == nil {
					return relocateMCPSchema(asMap, pointer)
				}
			}
		}
		return schema
	}
}

func createMCPResultSchema(structuredSchema any) map[string]any {
	contentBlockSchema := map[string]any{
		"title": "McpContent",
		"type":  "object",
		"properties": map[string]any{
			"type":     map[string]any{"enum": []any{"text", "image", "audio", "resource_link", "resource"}},
			"text":     map[string]any{"type": "string"},
			"data":     map[string]any{"type": "string"},
			"mimeType": map[string]any{"type": "string"},
		},
		"required":             []any{"type"},
		"additionalProperties": true,
	}
	var sc any = map[string]any{}
	if structuredSchema != nil {
		sc = relocateMCPSchema(structuredSchema, "#/properties/structuredContent")
	}
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"content":           map[string]any{"type": "array", "items": contentBlockSchema},
			"structuredContent": sc,
			"isError":           map[string]any{"type": "boolean"},
		},
		"required":             []any{"content"},
		"additionalProperties": true,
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

// InstructionsFor returns the server instructions discovered for serverName, if connected.
func (m *Manager) InstructionsFor(serverName string) string {
	m.mu.Lock()
	conn := m.byName[serverName]
	m.mu.Unlock()
	if conn == nil {
		return ""
	}
	return conn.Instructions()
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

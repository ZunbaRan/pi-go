package acp

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"

	"pi-go/pkg/ai"
)

const (
	// DefaultMCPSchemaBudget matches Antigravity's dynamic MCP tool schema byte limit
	// (aligned with DS-Bot engines.js `mcpSchemaBudget: 13_500`).
	DefaultMCPSchemaBudget = 13_500
	defaultMCPNamespace    = "pi"
)

// MCPToolWire is the JSON-RPC MCP `tools/list` entry format.
type MCPToolWire struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	InputSchema map[string]any `json:"inputSchema"`
}

// PackedMCPToolset holds the exposed MCP tools (guaranteed <= budget when budget > 0)
// and the full underlying catalog for proxy lookup.
type PackedMCPToolset struct {
	Namespace string
	Exposed   []MCPToolWire
	All       []MCPToolWire
	ByName    map[string]MCPToolWire
	Proxied   bool
}

// schemaAnnotationKeys are JSON Schema annotation keywords that carry no
// validation meaning and may be dropped to fit the schema budget.
var schemaAnnotationKeys = map[string]bool{
	"description": true,
	"title":       true,
	"examples":    true,
	"$comment":    true,
}

// schemaNameMapKeys are keywords whose value maps a caller-chosen NAME to a
// subschema. The names are data, not keywords: a property called "title" or
// "description" must survive compaction.
var schemaNameMapKeys = map[string]bool{
	"properties":        true,
	"patternProperties": true,
	"$defs":             true,
	"definitions":       true,
	"dependentSchemas":  true,
}

// schemaSubschemaKeys are keywords whose value is a subschema or a list of
// subschemas.
var schemaSubschemaKeys = map[string]bool{
	"items":                 true,
	"prefixItems":           true,
	"additionalItems":       true,
	"additionalProperties":  true,
	"unevaluatedItems":      true,
	"unevaluatedProperties": true,
	"propertyNames":         true,
	"contains":              true,
	"not":                   true,
	"if":                    true,
	"then":                  true,
	"else":                  true,
	"allOf":                 true,
	"anyOf":                 true,
	"oneOf":                 true,
}

func deepCopyJSON(v any) any {
	switch tv := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(tv))
		for k, e := range tv {
			out[k] = deepCopyJSON(e)
		}
		return out
	case []any:
		out := make([]any, len(tv))
		for i, e := range tv {
			out[i] = deepCopyJSON(e)
		}
		return out
	case []map[string]any:
		out := make([]map[string]any, len(tv))
		for i, e := range tv {
			out[i], _ = deepCopyJSON(e).(map[string]any)
		}
		return out
	case []string:
		return append([]string(nil), tv...)
	default:
		return v
	}
}

// compactSchemaValue copies a subschema position (a schema, a boolean, or a
// list of schemas).
func compactSchemaValue(v any, strip bool) any {
	switch tv := v.(type) {
	case map[string]any:
		return cloneSchemaMap(tv, strip)
	case []any:
		out := make([]any, len(tv))
		for i, e := range tv {
			out[i] = compactSchemaValue(e, strip)
		}
		return out
	case []map[string]any:
		out := make([]map[string]any, len(tv))
		for i, e := range tv {
			out[i] = cloneSchemaMap(e, strip)
		}
		return out
	default:
		return v
	}
}

// cloneSchemaMap deep-copies a JSON Schema node. With stripDesc it drops the
// annotation keywords of the node itself and of every subschema, but only in
// keyword position: the keys of "properties", "patternProperties", "$defs",
// "definitions" and "dependentSchemas" are names and are always kept, and
// data-valued keywords ("enum", "const", "default", "required", ...) are
// copied verbatim.
func cloneSchemaMap(m map[string]any, stripDesc bool) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		if stripDesc && schemaAnnotationKeys[k] {
			continue
		}
		switch {
		case schemaNameMapKeys[k]:
			named, ok := v.(map[string]any)
			if !ok {
				out[k] = deepCopyJSON(v)
				continue
			}
			cp := make(map[string]any, len(named))
			for name, sub := range named {
				cp[name] = compactSchemaValue(sub, stripDesc)
			}
			out[k] = cp
		case schemaSubschemaKeys[k]:
			out[k] = compactSchemaValue(v, stripDesc)
		default:
			out[k] = deepCopyJSON(v)
		}
	}
	return out
}

func ensureMCPInputSchema(params map[string]any, stripDescriptions bool) map[string]any {
	if len(params) == 0 {
		return map[string]any{
			"type":       "object",
			"properties": map[string]any{},
		}
	}
	cp := cloneSchemaMap(params, stripDescriptions)
	if _, ok := cp["type"]; !ok {
		cp["type"] = "object"
	}
	if cp["type"] == "object" {
		if _, ok := cp["properties"]; !ok {
			cp["properties"] = map[string]any{}
		}
	}
	return cp
}

func clipRunes(s string, maxRunes int) string {
	r := []rune(strings.TrimSpace(s))
	if len(r) <= maxRunes {
		return string(r)
	}
	if maxRunes <= 1 {
		return string(r[:maxRunes])
	}
	return string(r[:maxRunes-1]) + "…"
}

func serializedToolsLen(tools []MCPToolWire) int {
	b, err := json.Marshal(tools)
	if err != nil {
		return 0
	}
	return len(b)
}

// PackMCPTools packs pi-go ToolDeclarations within Antigravity's 13,500-byte dynamic MCP schema budget.
// When the full schema exceeds budget, it first compacts nested schema descriptions and then
// falls back to exposing `<ns>_list_tools` + `<ns>_call_tool` proxy tools alongside as many
// direct tools as fit within budget (matching DS-Bot's packMcpTools).
// Declarations with a blank name, and repeats of a name, are left out.
func PackMCPTools(decls []ai.ToolDeclaration, namespace string, budget int) PackedMCPToolset {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = defaultMCPNamespace
	}
	// kept[i] is the declaration behind full[i]: the two stay index-aligned
	// however many declarations were skipped.
	kept := make([]ai.ToolDeclaration, 0, len(decls))
	full := make([]MCPToolWire, 0, len(decls))
	byName := make(map[string]MCPToolWire, len(decls))
	for _, d := range decls {
		if strings.TrimSpace(d.Name) == "" {
			continue
		}
		if _, dup := byName[d.Name]; dup {
			continue
		}
		w := MCPToolWire{
			Name:        d.Name,
			Description: d.Description,
			InputSchema: ensureMCPInputSchema(d.Parameters, false),
		}
		kept = append(kept, d)
		full = append(full, w)
		byName[d.Name] = w
	}

	if budget <= 0 || len(full) == 0 || serializedToolsLen(full) <= budget {
		return PackedMCPToolset{
			Namespace: ns,
			Exposed:   full,
			All:       full,
			ByName:    byName,
			Proxied:   false,
		}
	}

	// Pass 1: compact descriptions & strip nested schema annotation keywords.
	compact := make([]MCPToolWire, len(full))
	for i, d := range kept {
		compact[i] = MCPToolWire{
			Name:        full[i].Name,
			Description: clipRunes(d.Description, 140),
			InputSchema: ensureMCPInputSchema(d.Parameters, true),
		}
	}
	if serializedToolsLen(compact) <= budget {
		return PackedMCPToolset{
			Namespace: ns,
			Exposed:   compact,
			All:       full,
			ByName:    byName,
			Proxied:   false,
		}
	}

	// Pass 2: introduce `<ns>_list_tools` and `<ns>_call_tool` proxy tools and pack direct tools until budget.
	var overflowNames []string
	for _, t := range full {
		overflowNames = append(overflowNames, t.Name)
	}
	listTool := MCPToolWire{
		Name:        ns + "_list_tools",
		Description: fmt.Sprintf("List full parameter schemas for %s tools (%s)", ns, clipRunes(strings.Join(overflowNames, ", "), 200)),
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"names": map[string]any{
					"type":  "array",
					"items": map[string]any{"type": "string"},
				},
			},
		},
	}
	callTool := MCPToolWire{
		Name:        ns + "_call_tool",
		Description: fmt.Sprintf("Invoke any %s tool by name with JSON arguments", ns),
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"name":      map[string]any{"type": "string"},
				"arguments": map[string]any{"type": "object"},
			},
			"required": []string{"name"},
		},
	}

	exposed := make([]MCPToolWire, 0, len(compact)+2)
	for _, cand := range compact {
		trial := make([]MCPToolWire, 0, len(exposed)+3)
		trial = append(trial, exposed...)
		trial = append(trial, cand, listTool, callTool)
		if serializedToolsLen(trial) <= budget {
			exposed = append(exposed, cand)
		}
	}
	exposed = append(exposed, listTool, callTool)
	return PackedMCPToolset{
		Namespace: ns,
		Exposed:   exposed,
		All:       full,
		ByName:    byName,
		Proxied:   true,
	}
}

// MCPImageContent is one base64 image in a tool result.
type MCPImageContent struct {
	// Data is the base64 payload (no data: URL header).
	Data     string
	MimeType string
}

// MCPToolResult carries the tool execution output returned to `agy acp` over loopback HTTP MCP.
type MCPToolResult struct {
	Text string
	// Images are returned as real MCP image content blocks.
	Images  []MCPImageContent
	IsError bool
}

// contentBlocks renders the result as MCP `content`: a text block (always
// present when there is text or nothing else) followed by image blocks.
func (r MCPToolResult) contentBlocks() []map[string]any {
	blocks := make([]map[string]any, 0, 1+len(r.Images))
	var images []map[string]any
	for _, img := range r.Images {
		data := img.Data
		if strings.HasPrefix(data, "data:") {
			if i := strings.IndexByte(data, ','); i >= 0 {
				data = data[i+1:]
			}
		}
		if data == "" {
			continue
		}
		mime := img.MimeType
		if mime == "" {
			mime = "image/png"
		}
		images = append(images, map[string]any{"type": "image", "data": data, "mimeType": mime})
	}
	if r.Text != "" || len(images) == 0 {
		blocks = append(blocks, map[string]any{"type": "text", "text": r.Text})
	}
	return append(blocks, images...)
}

// MCPCallHandler handles an incoming `tools/call` from `agy acp`.
type MCPCallHandler func(ctx context.Context, name string, args map[string]any) (MCPToolResult, error)

// LoopbackMCPServer serves an ephemeral 127.0.0.1 Streamable HTTP MCP endpoint for one ACP session.
type LoopbackMCPServer struct {
	namespace string
	budget    int
	token     string
	port      int
	url       string
	ln        net.Listener
	srv       *http.Server
	closed    chan struct{}
	closeOnce sync.Once

	mu         sync.RWMutex
	serverName string
	packed     PackedMCPToolset
	toolsSig   string
	onCall     MCPCallHandler
	// listeners are the open server->client SSE streams (GET /mcp).
	listeners map[chan []byte]struct{}
	// inflight maps a tools/call request id to its cancel func, so a
	// `notifications/cancelled` from the client releases the pending call.
	inflight map[string]context.CancelFunc
}

// NewSessionMCPServerName returns prefix plus a random per-session suffix
// (e.g. "pi_3fa9c2d1"). The loopback MCP server is registered with the agent
// under this name, so a tool call is recognized as host-owned by a name the
// model cannot predict or put into an argument of some other tool.
func NewSessionMCPServerName(prefix string) (string, error) {
	p := strings.TrimSpace(prefix)
	if p == "" {
		p = defaultMCPNamespace
	}
	var b [4]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return p + "_" + hex.EncodeToString(b[:]), nil
}

// StartLoopbackMCPServer starts an authenticated loopback-only HTTP MCP server on 127.0.0.1:0.
func StartLoopbackMCPServer(namespace string, decls []ai.ToolDeclaration, budget int, onCall MCPCallHandler) (*LoopbackMCPServer, error) {
	if strings.TrimSpace(namespace) == "" {
		namespace = defaultMCPNamespace
	}
	if budget <= 0 {
		budget = DefaultMCPSchemaBudget
	}
	var tokBytes [32]byte
	if _, err := rand.Read(tokBytes[:]); err != nil {
		return nil, err
	}
	token := hex.EncodeToString(tokBytes[:])

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, fmt.Errorf("binding loopback MCP listener: %w", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port

	s := &LoopbackMCPServer{
		namespace:  namespace,
		serverName: namespace,
		budget:     budget,
		token:      token,
		port:       port,
		url:        fmt.Sprintf("http://127.0.0.1:%d/mcp", port),
		ln:         ln,
		closed:     make(chan struct{}),
		packed:     PackMCPTools(decls, namespace, budget),
		toolsSig:   ToolsSignature(decls),
		onCall:     onCall,
		listeners:  make(map[chan []byte]struct{}),
		inflight:   make(map[string]context.CancelFunc),
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/mcp", s.handleHTTP)
	s.srv = &http.Server{Handler: mux}
	go func() {
		if serveErr := s.srv.Serve(ln); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			_ = serveErr
		}
	}()
	return s, nil
}

// ToolsSignature is a stable hash of a tool list (names, descriptions and
// parameter schemas, in order).
func ToolsSignature(decls []ai.ToolDeclaration) string {
	h := sha256.New()
	for _, d := range decls {
		if strings.TrimSpace(d.Name) == "" {
			continue
		}
		h.Write([]byte(ai.CanonicalDeclarationJSON(d)))
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil)[:16])
}

// URL returns the loopback Streamable HTTP MCP URL (`http://127.0.0.1:<port>/mcp`).
func (s *LoopbackMCPServer) URL() string { return s.url }

// Token returns the per-session Bearer secret.
func (s *LoopbackMCPServer) Token() string { return s.token }

// Namespace returns the prefix of the proxy meta-tools (`<ns>_list_tools`, `<ns>_call_tool`; default `"pi"`).
func (s *LoopbackMCPServer) Namespace() string { return s.namespace }

// ServerName returns the MCP server name registered in `session/new`. It is
// the namespace unless SetServerName bound a per-session name.
func (s *LoopbackMCPServer) ServerName() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.serverName
}

// SetServerName binds the name the server is registered under with the agent
// (see NewSessionMCPServerName). Call it before ACPServerSpec.
func (s *LoopbackMCPServer) SetServerName(name string) {
	if strings.TrimSpace(name) == "" {
		return
	}
	s.mu.Lock()
	s.serverName = strings.TrimSpace(name)
	s.mu.Unlock()
}

// HasTool reports whether name is a tool this server currently answers for:
// one of the host's tools, or one of the two proxy meta-tools.
func (s *LoopbackMCPServer) HasTool(name string) bool {
	if name == "" {
		return false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if _, ok := s.packed.ByName[name]; ok {
		return true
	}
	return name == s.namespace+"_list_tools" || name == s.namespace+"_call_tool"
}

// UpdateTools updates the active tool declarations served by `tools/list`.
// When the list changed, every connected client is sent
// `notifications/tools/list_changed`. It reports whether the list changed and
// how many clients were told.
func (s *LoopbackMCPServer) UpdateTools(decls []ai.ToolDeclaration) (changed bool, notified int) {
	sig := ToolsSignature(decls)
	s.mu.Lock()
	if sig == s.toolsSig {
		s.mu.Unlock()
		return false, 0
	}
	s.toolsSig = sig
	s.packed = PackMCPTools(decls, s.namespace, s.budget)
	targets := make([]chan []byte, 0, len(s.listeners))
	for ch := range s.listeners {
		targets = append(targets, ch)
	}
	s.mu.Unlock()

	msg := []byte(`{"jsonrpc":"2.0","method":"notifications/tools/list_changed"}`)
	for _, ch := range targets {
		select {
		case ch <- msg:
			notified++
		default:
		}
	}
	return true, notified
}

// ListenerCount reports how many clients hold the server->client stream open
// (and so can be told about a changed tool list).
func (s *LoopbackMCPServer) ListenerCount() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.listeners)
}

// SetCallHandler updates the active turn's tool call handler.
func (s *LoopbackMCPServer) SetCallHandler(fn MCPCallHandler) {
	s.mu.Lock()
	s.onCall = fn
	s.mu.Unlock()
}

// ACPServerSpec returns the `session/new` `mcpServers` entry for `agy acp`.
func (s *LoopbackMCPServer) ACPServerSpec() map[string]any {
	return map[string]any{
		"type": "http",
		"name": s.ServerName(),
		"url":  s.url,
		"headers": []map[string]string{
			{"name": "Authorization", "value": "Bearer " + s.token},
		},
	}
}

// Close shuts down the loopback HTTP listener immediately and releases every
// pending tool call.
func (s *LoopbackMCPServer) Close() error {
	if s == nil {
		return nil
	}
	s.closeOnce.Do(func() { close(s.closed) })
	s.mu.Lock()
	for id, cancel := range s.inflight {
		cancel()
		delete(s.inflight, id)
	}
	s.mu.Unlock()
	_ = s.srv.Close()
	return s.ln.Close()
}

func (s *LoopbackMCPServer) isValidHostHeader(host string) bool {
	h := strings.ToLower(strings.TrimSpace(host))
	allowed1 := fmt.Sprintf("127.0.0.1:%d", s.port)
	allowed2 := fmt.Sprintf("localhost:%d", s.port)
	allowed3 := fmt.Sprintf("[::1]:%d", s.port)
	return h == allowed1 || h == allowed2 || h == allowed3
}

func (s *LoopbackMCPServer) isValidOriginHeader(origin string) bool {
	o := strings.TrimSpace(origin)
	if o == "" {
		return true
	}
	u, err := url.Parse(o)
	if err != nil || u.Host == "" {
		return false
	}
	return isStrictLoopbackHost(u.Hostname())
}

func (s *LoopbackMCPServer) isAuthorized(authHeader string) bool {
	want := "Bearer " + s.token
	if len(authHeader) != len(want) {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(authHeader), []byte(want)) == 1
}

var supportedMCPProtocolVersions = map[string]bool{
	"2024-11-05": true,
	"2025-03-26": true,
	"2025-06-18": true,
}

// serveEventStream is the Streamable HTTP server->client stream: it stays
// open and carries `notifications/tools/list_changed`.
func (s *LoopbackMCPServer) serveEventStream(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok || !strings.Contains(r.Header.Get("Accept"), "text/event-stream") {
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
		return
	}
	ch := make(chan []byte, 8)
	s.mu.Lock()
	s.listeners[ch] = struct{}{}
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		delete(s.listeners, ch)
		s.mu.Unlock()
	}()

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	flusher.Flush()
	for {
		select {
		case <-r.Context().Done():
			return
		case <-s.closed:
			return
		case msg := <-ch:
			if _, err := fmt.Fprintf(w, "event: message\ndata: %s\n\n", msg); err != nil {
				return
			}
			flusher.Flush()
		}
	}
}

func (s *LoopbackMCPServer) handleHTTP(w http.ResponseWriter, r *http.Request) {
	// 1. Strict DNS-rebinding & cross-origin browser request guards
	if !s.isValidHostHeader(r.Host) || !s.isValidOriginHeader(r.Header.Get("Origin")) {
		http.Error(w, "Forbidden", http.StatusForbidden)
		return
	}
	// 2. Per-session 256-bit Bearer token check
	if !s.isAuthorized(r.Header.Get("Authorization")) {
		http.Error(w, "Unauthorized", http.StatusUnauthorized)
		return
	}

	switch r.Method {
	case http.MethodDelete:
		w.WriteHeader(http.StatusOK)
		return
	case http.MethodGet:
		s.serveEventStream(w, r)
		return
	case http.MethodPost:
	default:
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
		return
	}

	body, err := io.ReadAll(io.LimitReader(r.Body, 8*1024*1024))
	if err != nil {
		http.Error(w, "Bad Request", http.StatusBadRequest)
		return
	}

	var req rpcEnvelope
	if err := json.Unmarshal(body, &req); err != nil {
		writeMCPRPCError(w, nil, -32700, "Parse error")
		return
	}
	hasID := len(req.ID) > 0 && string(req.ID) != "null"
	if !hasID {
		if req.Method == "notifications/cancelled" {
			s.cancelInflight(req.Params)
		}
		w.WriteHeader(http.StatusAccepted)
		return
	}

	switch req.Method {
	case "initialize":
		version := "2024-11-05"
		var initParams struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		if json.Unmarshal(req.Params, &initParams) == nil && supportedMCPProtocolVersions[initParams.ProtocolVersion] {
			version = initParams.ProtocolVersion
		}
		writeMCPRPCResult(w, req.ID, map[string]any{
			"protocolVersion": version,
			"capabilities": map[string]any{
				"tools": map[string]any{"listChanged": true},
			},
			"serverInfo": map[string]any{
				"name":    "pi-go-acp-mcp",
				"version": "1.9.2",
			},
		})

	case "ping":
		writeMCPRPCResult(w, req.ID, map[string]any{})

	case "tools/list":
		s.mu.RLock()
		exposed := s.packed.Exposed
		s.mu.RUnlock()
		if exposed == nil {
			exposed = []MCPToolWire{}
		}
		writeMCPRPCResult(w, req.ID, map[string]any{
			"tools": exposed,
		})

	case "tools/call":
		var callParams struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := json.Unmarshal(req.Params, &callParams); err != nil {
			writeMCPRPCError(w, req.ID, -32602, "Invalid tools/call params")
			return
		}
		// The call is released when the HTTP request goes away, when the
		// client sends notifications/cancelled for it, or when the server closes.
		callCtx, cancel := context.WithCancel(r.Context())
		idKey := normalizeRPCIDKey(req.ID)
		s.mu.Lock()
		s.inflight[idKey] = cancel
		s.mu.Unlock()
		defer func() {
			s.mu.Lock()
			delete(s.inflight, idKey)
			s.mu.Unlock()
			cancel()
		}()
		s.handleToolCall(callCtx, w, req.ID, callParams.Name, callParams.Arguments)

	default:
		writeMCPRPCError(w, req.ID, -32601, "Method not found: "+req.Method)
	}
}

// cancelInflight handles `notifications/cancelled`: the named request's
// pending tool call is released.
func (s *LoopbackMCPServer) cancelInflight(params json.RawMessage) {
	var p struct {
		RequestID json.RawMessage `json:"requestId"`
	}
	if json.Unmarshal(params, &p) != nil || len(p.RequestID) == 0 {
		return
	}
	idKey := normalizeRPCIDKey(p.RequestID)
	s.mu.Lock()
	cancel := s.inflight[idKey]
	delete(s.inflight, idKey)
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func mcpTextResult(text string, isError bool) map[string]any {
	return map[string]any{
		"content": []map[string]any{{"type": "text", "text": text}},
		"isError": isError,
	}
}

func (s *LoopbackMCPServer) handleToolCall(ctx context.Context, w http.ResponseWriter, id json.RawMessage, name string, args map[string]any) {
	s.mu.RLock()
	packed := s.packed
	handler := s.onCall
	s.mu.RUnlock()

	if args == nil {
		args = map[string]any{}
	}

	// Local proxy meta-tool 1: `<ns>_list_tools`
	if name == s.namespace+"_list_tools" {
		var filter map[string]bool
		if rawNames, ok := args["names"].([]any); ok && len(rawNames) > 0 {
			filter = make(map[string]bool, len(rawNames))
			for _, elem := range rawNames {
				if str, okStr := elem.(string); okStr && strings.TrimSpace(str) != "" {
					filter[strings.TrimSpace(str)] = true
				}
			}
		}
		list := []MCPToolWire{}
		for _, t := range packed.All {
			if len(filter) == 0 || filter[t.Name] {
				list = append(list, t)
			}
		}
		encoded, _ := json.MarshalIndent(list, "", "  ")
		writeMCPRPCResult(w, id, mcpTextResult(string(encoded), false))
		return
	}

	// Local proxy meta-tool 2: `<ns>_call_tool` -> unwrap to underlying tool
	targetName := strings.TrimSpace(name)
	targetArgs := args
	if targetName == s.namespace+"_call_tool" {
		unwrappedName, _ := args["name"].(string)
		targetName = strings.TrimSpace(unwrappedName)
		switch rawArgs := args["arguments"].(type) {
		case map[string]any:
			targetArgs = rawArgs
		case string:
			var parsed map[string]any
			if json.Unmarshal([]byte(rawArgs), &parsed) == nil && parsed != nil {
				targetArgs = parsed
			} else {
				targetArgs = map[string]any{}
			}
		default:
			targetArgs = map[string]any{}
		}
	}

	if _, exists := packed.ByName[targetName]; !exists {
		writeMCPRPCResult(w, id, mcpTextResult(fmt.Sprintf("Unknown tool %q", targetName), true))
		return
	}
	if handler == nil {
		writeMCPRPCResult(w, id, mcpTextResult("No active tool call handler", true))
		return
	}

	res, err := handler(ctx, targetName, targetArgs)
	if err != nil {
		writeMCPRPCResult(w, id, mcpTextResult(err.Error(), true))
		return
	}
	writeMCPRPCResult(w, id, map[string]any{
		"content": res.contentBlocks(),
		"isError": res.IsError,
	})
}

func writeMCPRPCResult(w http.ResponseWriter, id json.RawMessage, result any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"result":  result,
	})
}

func writeMCPRPCError(w http.ResponseWriter, id json.RawMessage, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"error": map[string]any{
			"code":    code,
			"message": msg,
		},
	})
}

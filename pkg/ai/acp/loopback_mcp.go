package acp

import (
	"context"
	"crypto/rand"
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

func cloneSchemaMap(m map[string]any, stripDesc bool) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		if stripDesc && (k == "description" || k == "title" || k == "examples" || k == "$comment") {
			continue
		}
		switch tv := v.(type) {
		case map[string]any:
			out[k] = cloneSchemaMap(tv, stripDesc)
		case []any:
			arr := make([]any, len(tv))
			for i, elem := range tv {
				if em, ok := elem.(map[string]any); ok {
					arr[i] = cloneSchemaMap(em, stripDesc)
				} else {
					arr[i] = elem
				}
			}
			out[k] = arr
		default:
			out[k] = v
		}
	}
	return out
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
func PackMCPTools(decls []ai.ToolDeclaration, namespace string, budget int) PackedMCPToolset {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = defaultMCPNamespace
	}
	full := make([]MCPToolWire, 0, len(decls))
	byName := make(map[string]MCPToolWire, len(decls))
	for _, d := range decls {
		if strings.TrimSpace(d.Name) == "" {
			continue
		}
		w := MCPToolWire{
			Name:        d.Name,
			Description: d.Description,
			InputSchema: ensureMCPInputSchema(d.Parameters, false),
		}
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

	// Pass 1: compact descriptions & strip nested schema property descriptions.
	compact := make([]MCPToolWire, len(full))
	for i, d := range decls {
		if i >= len(full) {
			break
		}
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

// MCPToolResult carries the tool execution output returned to `agy acp` over loopback HTTP MCP.
type MCPToolResult struct {
	Text    string
	IsError bool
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

	mu     sync.RWMutex
	packed PackedMCPToolset
	onCall MCPCallHandler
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
		namespace: namespace,
		budget:    budget,
		token:     token,
		port:      port,
		url:       fmt.Sprintf("http://127.0.0.1:%d/mcp", port),
		ln:        ln,
		packed:    PackMCPTools(decls, namespace, budget),
		onCall:    onCall,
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

// URL returns the loopback Streamable HTTP MCP URL (`http://127.0.0.1:<port>/mcp`).
func (s *LoopbackMCPServer) URL() string { return s.url }

// Token returns the per-session Bearer secret.
func (s *LoopbackMCPServer) Token() string { return s.token }

// Namespace returns the MCP server name registered in `session/new` (default `"pi"`).
func (s *LoopbackMCPServer) Namespace() string { return s.namespace }

// UpdateTools updates the active tool declarations served by `tools/list`.
func (s *LoopbackMCPServer) UpdateTools(decls []ai.ToolDeclaration) {
	s.mu.Lock()
	s.packed = PackMCPTools(decls, s.namespace, s.budget)
	s.mu.Unlock()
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
		"name": s.namespace,
		"url":  s.url,
		"headers": []map[string]string{
			{"name": "Authorization", "value": "Bearer " + s.token},
		},
	}
}

// Close shuts down the loopback HTTP listener immediately.
func (s *LoopbackMCPServer) Close() error {
	if s == nil {
		return nil
	}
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
		// Streamable HTTP MCP allows 405 when server-initiated SSE stream is not offered.
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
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
		w.WriteHeader(http.StatusAccepted)
		return
	}

	switch req.Method {
	case "initialize":
		writeMCPRPCResult(w, req.ID, map[string]any{
			"protocolVersion": "2024-11-05",
			"capabilities": map[string]any{
				"tools": map[string]any{"listChanged": false},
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
		s.handleToolCall(r.Context(), w, req.ID, callParams.Name, callParams.Arguments)

	default:
		writeMCPRPCError(w, req.ID, -32601, "Method not found: "+req.Method)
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
		var list []MCPToolWire
		for _, t := range packed.All {
			if len(filter) == 0 || filter[t.Name] {
				list = append(list, t)
			}
		}
		encoded, _ := json.MarshalIndent(list, "", "  ")
		writeMCPRPCResult(w, id, map[string]any{
			"content": []map[string]any{{"type": "text", "text": string(encoded)}},
			"isError": false,
		})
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
		writeMCPRPCResult(w, id, map[string]any{
			"content": []map[string]any{{"type": "text", "text": fmt.Sprintf("Unknown tool %q", targetName)}},
			"isError": true,
		})
		return
	}
	if handler == nil {
		writeMCPRPCResult(w, id, map[string]any{
			"content": []map[string]any{{"type": "text", "text": "No active tool call handler"}},
			"isError": true,
		})
		return
	}

	res, err := handler(ctx, targetName, targetArgs)
	if err != nil {
		writeMCPRPCResult(w, id, map[string]any{
			"content": []map[string]any{{"type": "text", "text": err.Error()}},
			"isError": true,
		})
		return
	}
	writeMCPRPCResult(w, id, map[string]any{
		"content": []map[string]any{{"type": "text", "text": res.Text}},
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

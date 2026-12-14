package acp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"pi-go/pkg/ai"
)

const (
	defaultInitializeTimeout = 30 * time.Second
	defaultSessionNewTimeout = 60 * time.Second
	defaultSetOptionTimeout  = 15 * time.Second
	defaultCancelAckGrace    = 2 * time.Second
	defaultIdleSessionTTL    = 10 * time.Minute
	mcpCoalesceWindow        = 20 * time.Millisecond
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
	RawInput   map[string]any `json:"rawInput"`
	Meta       map[string]any `json:"_meta"`
}

// PermissionRequest is passed to DriverConfig.PermissionHandler when `agy acp` requests tool approval.
type PermissionRequest struct {
	SessionID string
	Mode      string
	ToolCall  PermissionToolCall
	Options   []PermissionOption
}

// DriverConfig configures the Antigravity pure ACP APIDriver.
type DriverConfig struct {
	// BinaryPath overrides `agy` binary discovery when non-empty.
	BinaryPath string
	// Args overrides the initial CLI subcommand arguments (defaults to []string{"acp"}).
	Args []string
	// ExtraEnv supplies additional environment variables for test harnesses (merged before CleanChildEnv unless PreserveTestEnv is true).
	ExtraEnv []string
	// PreserveTestEnv skips stripping GO*/test variables (CleanChildEnv always preserves standard OS vars and strips third-party API keys).
	ProfileDir string
	// Cwd sets the workspace directory passed to `session/new` (defaults to os.Getwd()).
	Cwd string
	// Mode sets the default ACP permission mode ("default", "accept-edits", "auto", "plan"; default "auto" in headless pi-go).
	Mode string
	// NativeTools enables `agy`'s built-in tools alongside or instead of pi-go's loopback MCP bridge.
	NativeTools bool
	// MCPSchemaBudget overrides DefaultMCPSchemaBudget (13,500 bytes) when > 0.
	MCPSchemaBudget int
	// IdleSessionTTL controls how long idle multi-turn ACP sessions stay warm (default 10m).
	IdleSessionTTL time.Duration
	// ClientVersion reports pi-go's version string in `initialize.clientInfo` (default "1.9.2").
	ClientVersion string
	// PermissionHandler optionally decides `session/request_permission` for native `agy` tools.
	// Return the selected `optionId`, or "" to cancel.
	PermissionHandler func(ctx context.Context, req PermissionRequest) (string, error)
}

// Driver implements ai.APIDriver for "antigravity-acp" over official `agy acp` stdio JSON-RPC 2.0.
type Driver struct {
	cfg DriverConfig

	mu             sync.Mutex
	sessions       map[string]*acpSession
	byPendingCall  map[string]*acpSession
	discoveredOnce bool
	discovered     []ai.Model
}

// New creates a new Antigravity pure ACP APIDriver.
func New(cfg ...DriverConfig) *Driver {
	var c DriverConfig
	if len(cfg) > 0 {
		c = cfg[0]
	}
	if strings.TrimSpace(c.ClientVersion) == "" {
		c.ClientVersion = "1.9.2"
	}
	if c.MCPSchemaBudget <= 0 {
		c.MCPSchemaBudget = DefaultMCPSchemaBudget
	}
	if c.IdleSessionTTL <= 0 {
		c.IdleSessionTTL = defaultIdleSessionTTL
	}
	return &Driver{
		cfg:           c,
		sessions:      make(map[string]*acpSession),
		byPendingCall: make(map[string]*acpSession),
	}
}

// API returns "antigravity-acp".
func (d *Driver) API() string { return DriverName }

// CloseSession closes and evicts a single pooled ACP session by host sessionID without disturbing sibling sessions.
func (d *Driver) CloseSession(sessionID string) {
	key := strings.TrimSpace(sessionID)
	if key == "" {
		return
	}
	d.mu.Lock()
	sess := d.sessions[key]
	if sess != nil {
		delete(d.sessions, key)
		for cid, owner := range d.byPendingCall {
			if owner == sess {
				delete(d.byPendingCall, cid)
			}
		}
	}
	d.mu.Unlock()
	if sess != nil {
		sess.close()
	}
}

// Close terminates all active ACP child processes and loopback MCP servers managed by d.
func (d *Driver) Close() error {
	d.mu.Lock()
	list := make([]*acpSession, 0, len(d.sessions))
	seen := make(map[*acpSession]bool)
	for _, s := range d.sessions {
		if !seen[s] {
			seen[s] = true
			list = append(list, s)
		}
	}
	for _, s := range d.byPendingCall {
		if !seen[s] {
			seen[s] = true
			list = append(list, s)
		}
	}
	d.sessions = make(map[string]*acpSession)
	d.byPendingCall = make(map[string]*acpSession)
	d.mu.Unlock()

	for _, s := range list {
		s.close()
	}
	return nil
}

// DiscoveredModels returns any live model catalog observed from `session/new`, or nil if none yet.
func (d *Driver) DiscoveredModels() []ai.Model {
	d.mu.Lock()
	defer d.mu.Unlock()
	if len(d.discovered) == 0 {
		return nil
	}
	out := make([]ai.Model, len(d.discovered))
	copy(out, d.discovered)
	return out
}

// Provider returns the built-in "antigravity" ai.Provider definition backed by official `agy acp`.
func Provider(opts ...AuthOptions) ai.Provider {
	var authOpts AuthOptions
	if len(opts) > 0 {
		authOpts = opts[0]
	}
	return ai.Provider{
		ID:      ProviderID,
		Name:    "Google Antigravity (ACP)",
		BaseURL: DefaultBaseURL,
		API:     DriverName,
		Models:  BuiltinModels(),
		HasAuth: func(env map[string]string) bool {
			ao := authOpts
			if len(env) > 0 && len(ao.Env) == 0 {
				ao.Env = env
			}
			st := ProbeSignIn(ao)
			return st.BinaryFound && st.SignedIn
		},
	}
}

// Register installs the Antigravity pure ACP driver and built-in "antigravity" provider into r.
func Register(r *ai.Registry, cfg ...DriverConfig) *Driver {
	drv := New(cfg...)
	r.RegisterAPIDriver(drv)
	var authOpts AuthOptions
	if len(cfg) > 0 {
		authOpts.BinaryPath = cfg[0].BinaryPath
		authOpts.ProfileDir = cfg[0].ProfileDir
	}
	r.RegisterProvider(Provider(authOpts))
	return drv
}

type turnItemKind int

const (
	turnItemThought turnItemKind = iota + 1
	turnItemText
	turnItemMCPCall
	turnItemDone
	turnItemError
)

type acpTurnItem struct {
	kind       turnItemKind
	text       string
	callID     string
	toolName   string
	toolArgs   map[string]any
	resCh      chan MCPToolResult
	stopReason string
	usage      *ACPUsageWire
	err        error
}

// turnQueue is an unbounded FIFO queue so stdio JSON-RPC notifications never block Peer.readStdoutLoop.
type turnQueue struct {
	mu     sync.Mutex
	items  []acpTurnItem
	notify chan struct{}
	closed bool
}

func newTurnQueue() *turnQueue {
	return &turnQueue{
		notify: make(chan struct{}, 1),
	}
}

func (q *turnQueue) push(item acpTurnItem) {
	q.mu.Lock()
	if q.closed {
		q.mu.Unlock()
		return
	}
	q.items = append(q.items, item)
	select {
	case q.notify <- struct{}{}:
	default:
	}
	q.mu.Unlock()
}

func (q *turnQueue) tryPop() (acpTurnItem, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if len(q.items) == 0 {
		return acpTurnItem{}, false
	}
	it := q.items[0]
	q.items[0] = acpTurnItem{}
	q.items = q.items[1:]
	if len(q.items) > 0 {
		select {
		case q.notify <- struct{}{}:
		default:
		}
	}
	return it, true
}

type acpTurn struct {
	ctx          context.Context
	cancel       context.CancelFunc
	abortCh      chan struct{}
	abortOnce    sync.Once
	doneCh       chan struct{}
	queue        *turnQueue
	pendingMu    sync.Mutex
	pendingCalls map[string]chan MCPToolResult
	cancelled    atomic.Bool
}

func newACPTurn() *acpTurn {
	ctx, cancel := context.WithCancel(context.Background())
	return &acpTurn{
		ctx:          ctx,
		cancel:       cancel,
		abortCh:      make(chan struct{}),
		doneCh:       make(chan struct{}),
		queue:        newTurnQueue(),
		pendingCalls: make(map[string]chan MCPToolResult),
	}
}

func (t *acpTurn) abort() {
	t.cancelled.Store(true)
	t.abortOnce.Do(func() {
		close(t.abortCh)
	})
	t.cancel()
}

type acpSession struct {
	driver       *Driver
	key          string
	ephemeral    bool
	cwd          string
	profileDir   string
	nativeTools  bool
	mcp          *LoopbackMCPServer
	peer         *Peer
	acpSessionID string
	supportsImg  bool

	mu             sync.Mutex
	configOptions  []ACPConfigOption
	currentModel   string
	currentThought string
	currentMode    string
	systemSent     bool
	consumedNonSys int
	activeTurn     *acpTurn
	lastUsed       time.Time
	dead           bool
	nextCallSeq    atomic.Int64
}

func (s *acpSession) close() {
	s.mu.Lock()
	if s.dead {
		s.mu.Unlock()
		return
	}
	s.dead = true
	turn := s.activeTurn
	s.activeTurn = nil
	mcpSrv := s.mcp
	peer := s.peer
	s.mu.Unlock()

	if turn != nil {
		turn.abort()
	}
	if mcpSrv != nil {
		_ = mcpSrv.Close()
	}
	if peer != nil {
		_ = peer.Close(1200 * time.Millisecond)
	}
}

func (d *Driver) evictSession(s *acpSession) {
	if s == nil {
		return
	}
	d.mu.Lock()
	if s.key != "" && d.sessions[s.key] == s {
		delete(d.sessions, s.key)
	}
	for k, owner := range d.byPendingCall {
		if owner == s {
			delete(d.byPendingCall, k)
		}
	}
	d.mu.Unlock()
	s.close()
}

func (d *Driver) gcIdleSessionsLocked(now time.Time) []*acpSession {
	var expired []*acpSession
	for k, s := range d.sessions {
		s.mu.Lock()
		idle := s.activeTurn == nil && now.Sub(s.lastUsed) > d.cfg.IdleSessionTTL
		dead := s.dead || (s.peer != nil && s.peer.IsClosed())
		s.mu.Unlock()
		if idle || dead {
			delete(d.sessions, k)
			expired = append(expired, s)
		}
	}
	return expired
}

// Stream executes a turn against official `agy acp`, supporting multi-turn session reuse,
// model & thinking-level switching via `session/set_config_option`, and transparent
// client-tool round-tripping through `pi-go`'s AgentLoop via loopback Streamable HTTP MCP.
func (d *Driver) Stream(ctx context.Context, model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
	stream := ai.NewEventStream(256)
	normalized := ai.CollapseSystemMessages(transcript)

	go func() {
		output := ai.Message{
			Role:            ai.RoleAssistant,
			Content:         []ai.ContentBlock{},
			ContentIsBlocks: true,
			API:             DriverName,
			Provider:        model.Provider,
			Model:           model.ID,
			Usage:           &ai.Usage{},
			StopReason:      ai.StopPending,
			Timestamp:       ai.NowMillis(),
		}

		failStream := func(err error) {
			if ctx.Err() != nil {
				output.StopReason = ai.StopAborted
			} else {
				output.StopReason = ai.StopError
			}
			output.ErrorMessage = err.Error()
			final := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:   ai.AssistantEventError,
				Reason: output.StopReason,
				Error:  &final,
			})
			stream.End(&final)
		}

		sess, resumingPendingTools, err := d.acquireOrCreateSession(ctx, model, normalized, opts)
		if err != nil {
			failStream(err)
			return
		}

		startSnap := output.Clone()
		stream.Push(ai.AssistantMessageEvent{
			Type:    ai.AssistantEventStart,
			Partial: &startSnap,
		})

		var turn *acpTurn
		if resumingPendingTools {
			turn, err = d.deliverToolResultsAndResume(sess, normalized)
			if err != nil {
				d.evictSession(sess)
				failStream(err)
				return
			}
		} else {
			if err := d.syncSessionConfig(ctx, sess, model, opts); err != nil {
				if sess.peer == nil || sess.peer.IsClosed() || sess.ephemeral {
					d.evictSession(sess)
				}
				failStream(err)
				return
			}
			turn, err = d.startPromptTurn(sess, normalized)
			if err != nil {
				d.evictSession(sess)
				failStream(err)
				return
			}
		}

		d.consumeTurnStream(ctx, sess, turn, model, normalized, &output, stream, failStream)
	}()

	return stream
}

func (d *Driver) resolveEffectiveSettings(model ai.Model, opts ai.StreamOptions) (binPath, cwd, profileDir, mode string, nativeTools bool, err error) {
	explicitBin := d.cfg.BinaryPath
	if v := headerOrEnv("x-acp-binary", "PI_AGY_BINARY", opts, model); v != "" && explicitBin == "" {
		explicitBin = v
	}
	binPath, err = DiscoverBinary(explicitBin, opts.Env)
	if err != nil {
		return "", "", "", "", false, err
	}

	cwd = strings.TrimSpace(d.cfg.Cwd)
	if v := headerOrEnv("x-acp-cwd", "PI_ACP_CWD", opts, model); v != "" {
		cwd = v
	}
	if cwd == "" {
		if wd, wErr := os.Getwd(); wErr == nil {
			cwd = wd
		} else {
			cwd = "."
		}
	}

	profileDir = strings.TrimSpace(d.cfg.ProfileDir)
	if v := headerOrEnv("x-acp-profile-dir", "PI_ACP_PROFILE_DIR", opts, model); v != "" && profileDir == "" {
		profileDir = v
	}

	mode = strings.TrimSpace(d.cfg.Mode)
	if v := headerOrEnv("x-acp-mode", "PI_ACP_MODE", opts, model); v != "" {
		mode = v
	}
	if mode == "" {
		mode = "auto"
	}

	nativeTools = d.cfg.NativeTools
	if v := strings.ToLower(headerOrEnv("x-acp-native-tools", "PI_ACP_NATIVE_TOOLS", opts, model)); v == "true" || v == "1" {
		nativeTools = true
	} else if v == "false" || v == "0" {
		nativeTools = false
	}
	return binPath, cwd, profileDir, mode, nativeTools, nil
}

func headerOrEnv(headerName, envName string, opts ai.StreamOptions, model ai.Model) string {
	for _, h := range []map[string]string{opts.Headers, model.Headers} {
		for k, v := range h {
			if strings.EqualFold(k, headerName) && strings.TrimSpace(v) != "" {
				return strings.TrimSpace(v)
			}
		}
	}
	if opts.Env != nil {
		if v := strings.TrimSpace(opts.Env[envName]); v != "" {
			return v
		}
	}
	return strings.TrimSpace(os.Getenv(envName))
}

func extractTrailingToolResults(messages []ai.Message) map[string]ai.Message {
	out := make(map[string]ai.Message)
	for i := len(messages) - 1; i >= 0; i-- {
		m := messages[i]
		if m.Role == ai.RoleSystem {
			continue
		}
		if m.Role == ai.RoleToolResult {
			if m.ToolCallID != "" {
				out[m.ToolCallID] = m
			}
			continue
		}
		break
	}
	return out
}

func countNonSystemMessages(messages []ai.Message) int {
	n := 0
	for _, m := range messages {
		if m.Role != ai.RoleSystem {
			n++
		}
	}
	return n
}

func (d *Driver) acquireOrCreateSession(
	ctx context.Context,
	model ai.Model,
	normalized ai.TranscriptContext,
	opts ai.StreamOptions,
) (*acpSession, bool, error) {
	trailingResults := extractTrailingToolResults(normalized.Messages)
	sessionKey := strings.TrimSpace(opts.SessionID)

	d.mu.Lock()
	expired := d.gcIdleSessionsLocked(time.Now())

	// 1. Check if we are resuming a paused client-tool turn (by pending callID or sessionKey).
	var found *acpSession
	for callID := range trailingResults {
		if cand, ok := d.byPendingCall[callID]; ok && !cand.dead && cand.peer != nil && !cand.peer.IsClosed() {
			found = cand
			break
		}
	}
	if found == nil && sessionKey != "" {
		if cand, ok := d.sessions[sessionKey]; ok && !cand.dead && cand.peer != nil && !cand.peer.IsClosed() {
			found = cand
		}
	}
	d.mu.Unlock()

	for _, exp := range expired {
		exp.close()
	}

	if found != nil {
		found.mu.Lock()
		turn := found.activeTurn
		hasPending := false
		if turn != nil {
			turn.pendingMu.Lock()
			hasPending = len(turn.pendingCalls) > 0
			turn.pendingMu.Unlock()
		}
		found.lastUsed = time.Now()
		decls := ai.GetCurrentTools(normalized.Messages)
		if found.mcp != nil {
			found.mcp.UpdateTools(decls)
		}
		nonSysCount := countNonSystemMessages(normalized.Messages)
		// If the transcript branched backwards (e.g. Session Tree rewind) and we are not resuming tool calls,
		// start a fresh ACP session so prior state from discarded branches does not pollute the new branch.
		rewound := !hasPending && nonSysCount < found.consumedNonSys
		found.mu.Unlock()

		if hasPending && len(trailingResults) > 0 {
			return found, true, nil
		}
		if !rewound && turn == nil {
			return found, false, nil
		}
		// Previous turn was wedged or transcript rewound: close old session and open a fresh one.
		d.evictSession(found)
	}

	binPath, cwd, profileDir, mode, nativeTools, err := d.resolveEffectiveSettings(model, opts)
	if err != nil {
		return nil, false, err
	}

	decls := ai.GetCurrentTools(normalized.Messages)
	sess := &acpSession{
		driver:      d,
		key:         sessionKey,
		ephemeral:   sessionKey == "",
		cwd:         cwd,
		profileDir:  profileDir,
		nativeTools: nativeTools,
		supportsImg: true,
		currentMode: mode,
		lastUsed:    time.Now(),
	}

	if len(decls) > 0 && !nativeTools {
		mcpSrv, mErr := StartLoopbackMCPServer(defaultMCPNamespace, decls, d.cfg.MCPSchemaBudget, sess.handleMCPToolCall)
		if mErr != nil {
			return nil, false, mErr
		}
		sess.mcp = mcpSrv
	}

	args := append([]string(nil), d.cfg.Args...)
	if len(args) == 0 {
		args = []string{"acp"}
	}
	args = append(args, BuildProfileArgs(profileDir)...)

	baseEnv := os.Environ()
	if len(d.cfg.ExtraEnv) > 0 {
		baseEnv = append(append([]string(nil), baseEnv...), d.cfg.ExtraEnv...)
	}
	cleanEnv := CleanChildEnv(baseEnv, profileDir != "")

	peer, err := SpawnPeer(PeerConfig{
		Command:        binPath,
		Args:           args,
		Dir:            cwd,
		Env:            cleanEnv,
		OnNotification: sess.onPeerNotification,
		OnRequest:      sess.onPeerRequest,
	})
	if err != nil {
		if sess.mcp != nil {
			_ = sess.mcp.Close()
		}
		return nil, false, err
	}
	sess.peer = peer

	// Step 1: ACP `initialize`
	initCtx, cancelInit := context.WithTimeout(ctx, defaultInitializeTimeout)
	var initReply struct {
		ProtocolVersion   int `json:"protocolVersion"`
		AgentCapabilities struct {
			PromptCapabilities *struct {
				Image bool `json:"image"`
			} `json:"promptCapabilities"`
		} `json:"agentCapabilities"`
	}
	initErr := peer.Call(initCtx, "initialize", map[string]any{
		"protocolVersion": 1,
		"clientCapabilities": map[string]any{
			"fs":       map[string]any{"readTextFile": false, "writeTextFile": false},
			"terminal": false,
			"session":  map[string]any{"compaction": map[string]any{}},
		},
		"clientInfo": map[string]any{
			"name":    "pi-go",
			"version": d.cfg.ClientVersion,
		},
	}, &initReply)
	cancelInit()
	if initErr != nil {
		sess.close()
		return nil, false, enrichACPError("ACP initialize failed", initErr, peer)
	}
	if initReply.AgentCapabilities.PromptCapabilities != nil {
		sess.supportsImg = initReply.AgentCapabilities.PromptCapabilities.Image
	}

	// Step 2: ACP `session/new`
	mcpServers := []any{}
	if sess.mcp != nil {
		mcpServers = append(mcpServers, sess.mcp.ACPServerSpec())
	}
	newCtx, cancelNew := context.WithTimeout(ctx, defaultSessionNewTimeout)
	var newReply SessionNewReply
	newErr := peer.Call(newCtx, "session/new", map[string]any{
		"cwd":        cwd,
		"mcpServers": mcpServers,
	}, &newReply)
	cancelNew()
	if newErr != nil {
		// Fallback to mcpServers: [] if an older ACP binary rejects HTTP MCP
		if sess.mcp != nil && ctx.Err() == nil && !peer.IsClosed() && !isACPAuthError(newErr.Error()) {
			_ = sess.mcp.Close()
			sess.mcp = nil
			retryCtx, cancelRetry := context.WithTimeout(ctx, defaultSessionNewTimeout)
			newErr = peer.Call(retryCtx, "session/new", map[string]any{
				"cwd":        cwd,
				"mcpServers": []any{},
			}, &newReply)
			cancelRetry()
		}
		if newErr != nil {
			sess.close()
			return nil, false, enrichACPError("ACP session/new failed", newErr, peer)
		}
	}
	if strings.TrimSpace(newReply.SessionID) == "" {
		sess.close()
		return nil, false, errors.New("ACP session/new returned an empty sessionId")
	}

	sess.mu.Lock()
	sess.acpSessionID = newReply.SessionID
	sess.configOptions = newReply.ConfigOptions
	if mOpt := configOptionByCategory(newReply.ConfigOptions, "model"); mOpt != nil {
		sess.currentModel = mOpt.CurrentValue
	} else if newReply.Models != nil {
		sess.currentModel = newReply.Models.CurrentModelID
	}
	if tOpt := configOptionByCategory(newReply.ConfigOptions, "thought_level"); tOpt != nil {
		sess.currentThought = tOpt.CurrentValue
	}
	if modeOpt := configOptionByCategory(newReply.ConfigOptions, "mode"); modeOpt != nil {
		sess.currentMode = modeOpt.CurrentValue
	} else if newReply.Modes != nil && newReply.Modes.CurrentModeID != "" {
		sess.currentMode = newReply.Modes.CurrentModeID
	}
	sess.mu.Unlock()

	if collapsed := CollapseSessionModels(newReply); len(collapsed) > 0 {
		d.mu.Lock()
		d.discovered = collapsed
		d.discoveredOnce = true
		d.mu.Unlock()
	}

	if sessionKey != "" {
		d.mu.Lock()
		if old := d.sessions[sessionKey]; old != nil && old != sess {
			go old.close()
		}
		d.sessions[sessionKey] = sess
		d.mu.Unlock()
	}
	return sess, false, nil
}

func isACPAuthError(msg string) bool {
	low := strings.ToLower(msg)
	return strings.Contains(low, "not logged in") ||
		strings.Contains(low, "authentication") ||
		strings.Contains(low, "unauthorized") ||
		strings.Contains(low, "sign in") ||
		strings.Contains(low, "--login")
}

func enrichACPError(prefix string, err error, peer *Peer) error {
	msg := err.Error()
	if peer != nil {
		if tail := peer.LastStderr(); tail != "" && !strings.Contains(msg, tail) {
			msg = msg + " (" + tail + ")"
		}
	}
	if isACPAuthError(msg) {
		return fmt.Errorf("%s: %s — run `pi-go --login antigravity` (or `agy acp --login`) to sign in with Google", prefix, msg)
	}
	return fmt.Errorf("%s: %s", prefix, msg)
}

func (d *Driver) syncSessionConfig(ctx context.Context, sess *acpSession, model ai.Model, opts ai.StreamOptions) error {
	_, _, _, desiredMode, _, err := d.resolveEffectiveSettings(model, opts)
	if err != nil {
		return err
	}

	sess.mu.Lock()
	curMode := sess.currentMode
	curModel := sess.currentModel
	cfgOpts := append([]ACPConfigOption(nil), sess.configOptions...)
	acpSID := sess.acpSessionID
	sess.mu.Unlock()

	// 1. Mode switch (`default` / `accept-edits` / `auto` / `plan`)
	if desiredMode != "" && desiredMode != curMode {
		if err := d.setConfigOption(ctx, sess, acpSID, cfgOpts, "mode", desiredMode, false); err == nil {
			sess.mu.Lock()
			sess.currentMode = desiredMode
			cfgOpts = append([]ACPConfigOption(nil), sess.configOptions...)
			sess.mu.Unlock()
		}
	}

	// 2. Model switch
	desiredModel := strings.TrimSpace(model.ID)
	if desiredModel != "" && desiredModel != "default" && desiredModel != curModel {
		if err := d.setConfigOption(ctx, sess, acpSID, cfgOpts, "model", desiredModel, true); err != nil {
			return fmt.Errorf("Antigravity ACP did not switch to model %q: %w", desiredModel, err)
		}
		sess.mu.Lock()
		if sess.currentModel == "" || sess.currentModel == curModel {
			sess.currentModel = desiredModel
		}
		cfgOpts = append([]ACPConfigOption(nil), sess.configOptions...)
		sess.mu.Unlock()
	}

	// 3. Thinking / thought_level switch
	if opts.Reasoning != "" && opts.Reasoning != ai.ThinkingOff {
		clamped := ai.ClampThinkingLevel(model, opts.Reasoning)
		targetEffort := string(clamped)
		if targetEffort == "minimal" {
			targetEffort = "low"
		}
		if targetEffort == "max" {
			targetEffort = "xhigh"
		}
		sess.mu.Lock()
		curThought := sess.currentThought
		sess.mu.Unlock()
		if targetEffort != "" && targetEffort != "off" && targetEffort != curThought {
			if tOpt := configOptionByCategory(cfgOpts, "thought_level"); tOpt != nil {
				targetEffort = clampToAdvertisedThoughtOption(tOpt, targetEffort)
			}
			if targetEffort != "" && targetEffort != curThought {
				if err := d.setConfigOption(ctx, sess, acpSID, cfgOpts, "thought_level", targetEffort, false); err == nil {
					sess.mu.Lock()
					sess.currentThought = targetEffort
					sess.mu.Unlock()
				}
			}
		}
	}
	return nil
}

func clampToAdvertisedThoughtOption(opt *ACPConfigOption, desired string) string {
	if opt == nil || len(opt.Options) == 0 {
		return desired
	}
	avail := make(map[string]bool, len(opt.Options))
	for _, o := range opt.Options {
		avail[strings.ToLower(strings.TrimSpace(o.Value))] = true
	}
	if avail[desired] {
		return desired
	}
	order := []string{"low", "medium", "high", "xhigh"}
	idx := -1
	for i, v := range order {
		if v == desired {
			idx = i
			break
		}
	}
	if idx < 0 {
		idx = 1
	}
	for i := idx - 1; i >= 0; i-- {
		if avail[order[i]] {
			return order[i]
		}
	}
	for i := idx + 1; i < len(order); i++ {
		if avail[order[i]] {
			return order[i]
		}
	}
	return ""
}

func (d *Driver) setConfigOption(
	ctx context.Context,
	sess *acpSession,
	acpSID string,
	cfgOpts []ACPConfigOption,
	category, value string,
	strict bool,
) error {
	opt := configOptionByCategory(cfgOpts, category)
	configID := category
	if opt != nil && opt.ID != "" {
		configID = opt.ID
	}

	reqCtx, cancel := context.WithTimeout(ctx, defaultSetOptionTimeout)
	defer cancel()

	var reply struct {
		ConfigOptions []ACPConfigOption `json:"configOptions"`
	}
	err := sess.peer.Call(reqCtx, "session/set_config_option", map[string]any{
		"sessionId": acpSID,
		"configId":  configID,
		"value":     value,
	}, &reply)
	if err == nil {
		if len(reply.ConfigOptions) > 0 {
			sess.applyConfigUpdate(reply.ConfigOptions)
		}
		return nil
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}

	// Legacy ACP fallback (`session/set_model` / `session/set_mode`)
	switch category {
	case "model":
		if opt == nil {
			lCtx, lCancel := context.WithTimeout(ctx, defaultSetOptionTimeout)
			defer lCancel()
			if lErr := sess.peer.Call(lCtx, "session/set_model", map[string]any{
				"sessionId": acpSID,
				"modelId":   value,
			}, nil); lErr == nil {
				return nil
			}
		}
	case "mode":
		lCtx, lCancel := context.WithTimeout(ctx, defaultSetOptionTimeout)
		defer lCancel()
		if lErr := sess.peer.Call(lCtx, "session/set_mode", map[string]any{
			"sessionId": acpSID,
			"modeId":    value,
		}, nil); lErr == nil {
			return nil
		}
	}
	if !strict {
		return nil
	}
	return err
}

func (s *acpSession) applyConfigUpdate(incoming []ACPConfigOption) {
	if len(incoming) == 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	// Merge by category/id
	byKey := make(map[string]ACPConfigOption, len(s.configOptions)+len(incoming))
	var order []string
	for _, o := range s.configOptions {
		k := o.Category
		if k == "" {
			k = o.ID
		}
		if _, seen := byKey[k]; !seen {
			order = append(order, k)
		}
		byKey[k] = o
	}
	for _, o := range incoming {
		k := o.Category
		if k == "" {
			k = o.ID
		}
		if _, seen := byKey[k]; !seen {
			order = append(order, k)
		}
		byKey[k] = o
	}
	merged := make([]ACPConfigOption, 0, len(order))
	for _, k := range order {
		merged = append(merged, byKey[k])
	}
	s.configOptions = merged
	if mOpt := configOptionByCategory(merged, "model"); mOpt != nil && mOpt.CurrentValue != "" {
		s.currentModel = mOpt.CurrentValue
	}
	if tOpt := configOptionByCategory(merged, "thought_level"); tOpt != nil && tOpt.CurrentValue != "" {
		s.currentThought = tOpt.CurrentValue
	}
	if modeOpt := configOptionByCategory(merged, "mode"); modeOpt != nil && modeOpt.CurrentValue != "" {
		s.currentMode = modeOpt.CurrentValue
	}
}

func buildACPPromptBlocks(sess *acpSession, normalized ai.TranscriptContext) ([]map[string]any, int) {
	var sysPrompt string
	var nonSys []ai.Message
	for _, m := range normalized.Messages {
		if m.Role == ai.RoleSystem {
			sysPrompt = ai.GetSystemMessageText(m)
		} else {
			nonSys = append(nonSys, m)
		}
	}

	sess.mu.Lock()
	alreadySentSys := sess.systemSent
	consumed := sess.consumedNonSys
	supportsImg := sess.supportsImg
	sess.systemSent = true
	sess.mu.Unlock()

	var blocks []map[string]any
	addText := func(t string) {
		if strings.TrimSpace(t) != "" {
			blocks = append(blocks, map[string]any{"type": "text", "text": t})
		}
	}

	if !alreadySentSys && strings.TrimSpace(sysPrompt) != "" {
		addText("<system_instructions>\n" + strings.TrimSpace(sysPrompt) + "\n</system_instructions>")
	}

	// Slice only unconsumed messages for this live ACP session.
	unconsumed := nonSys
	if consumed > 0 && consumed <= len(nonSys) {
		unconsumed = nonSys[consumed:]
	}

	if len(unconsumed) == 0 {
		return []map[string]any{{"type": "text", "text": ""}}, len(nonSys)
	}

	// If prior conversation history exists before the final user message (e.g. session switched from another provider),
	// format prior turns cleanly so `agy acp` has full context before answering the final user prompt.
	lastIdx := len(unconsumed) - 1
	if lastIdx > 0 {
		var hist strings.Builder
		hist.WriteString("<conversation_history>\n")
		for _, hm := range unconsumed[:lastIdx] {
			switch hm.Role {
			case ai.RoleUser:
				hist.WriteString("[User]\n" + hm.TextContent() + "\n\n")
			case ai.RoleAssistant:
				hist.WriteString("[Assistant]\n" + hm.TextContent() + "\n\n")
			case ai.RoleToolResult:
				hist.WriteString(fmt.Sprintf("[Tool Result (%s)]\n%s\n\n", hm.ToolName, hm.TextContent()))
			}
		}
		hist.WriteString("</conversation_history>")
		addText(hist.String())
	}

	finalMsg := unconsumed[lastIdx]
	if !finalMsg.ContentIsBlocks {
		addText(finalMsg.RawText)
	} else {
		for _, b := range finalMsg.Content {
			switch b.Type {
			case ai.ContentText:
				addText(b.Text)
			case ai.ContentImage:
				if supportsImg {
					mime := b.MimeType
					if mime == "" {
						mime = "image/png"
					}
					blocks = append(blocks, map[string]any{
						"type":     "image",
						"mimeType": mime,
						"data":     b.Data,
					})
				} else {
					addText("(image omitted: ACP agent does not advertise image capability)")
				}
			}
		}
	}

	if len(blocks) == 0 {
		blocks = []map[string]any{{"type": "text", "text": ""}}
	}
	return blocks, len(nonSys)
}

func (d *Driver) startPromptTurn(sess *acpSession, normalized ai.TranscriptContext) (*acpTurn, error) {
	blocks, nonSysCount := buildACPPromptBlocks(sess, normalized)
	turn := newACPTurn()

	sess.mu.Lock()
	if sess.dead || sess.peer == nil || sess.peer.IsClosed() {
		sess.mu.Unlock()
		return nil, errors.New("ACP session is closed")
	}
	sess.activeTurn = turn
	sess.consumedNonSys = nonSysCount
	sess.lastUsed = time.Now()
	acpSID := sess.acpSessionID
	peer := sess.peer
	sess.mu.Unlock()

	go func() {
		defer close(turn.doneCh)
		var res struct {
			StopReason string        `json:"stopReason"`
			Usage      *ACPUsageWire `json:"usage"`
		}
		err := peer.Call(turn.ctx, "session/prompt", map[string]any{
			"sessionId": acpSID,
			"prompt":    blocks,
		}, &res)
		if turn.cancelled.Load() {
			return
		}
		if err != nil {
			turn.queue.push(acpTurnItem{
				kind: turnItemError,
				err:  enrichACPError("ACP session/prompt failed", err, peer),
			})
			return
		}
		reason := res.StopReason
		if reason == "" {
			reason = "end_turn"
		}
		turn.queue.push(acpTurnItem{
			kind:       turnItemDone,
			stopReason: reason,
			usage:      res.Usage,
		})
	}()

	return turn, nil
}

func extractToolResultText(msg ai.Message) string {
	if !msg.ContentIsBlocks {
		if msg.RawText != "" {
			return msg.RawText
		}
		return "(no tool output)"
	}
	var parts []string
	hasImg := false
	for _, b := range msg.Content {
		switch b.Type {
		case ai.ContentText:
			if b.Text != "" {
				parts = append(parts, b.Text)
			}
		case ai.ContentImage:
			hasImg = true
		}
	}
	if len(parts) > 0 {
		return strings.Join(parts, "\n")
	}
	if hasImg {
		return "(image output attached)"
	}
	return "(no tool output)"
}

func (d *Driver) deliverToolResultsAndResume(sess *acpSession, normalized ai.TranscriptContext) (*acpTurn, error) {
	results := extractTrailingToolResults(normalized.Messages)
	nonSysCount := countNonSystemMessages(normalized.Messages)

	sess.mu.Lock()
	turn := sess.activeTurn
	sess.consumedNonSys = nonSysCount
	sess.lastUsed = time.Now()
	sess.mu.Unlock()

	if turn == nil {
		return nil, errors.New("ACP session has no active paused tool turn to resume")
	}

	turn.pendingMu.Lock()
	pending := make(map[string]chan MCPToolResult, len(turn.pendingCalls))
	for k, ch := range turn.pendingCalls {
		pending[k] = ch
	}
	turn.pendingCalls = make(map[string]chan MCPToolResult)
	turn.pendingMu.Unlock()

	d.mu.Lock()
	for callID := range pending {
		delete(d.byPendingCall, callID)
	}
	d.mu.Unlock()

	for callID, ch := range pending {
		if msg, ok := results[callID]; ok {
			ch <- MCPToolResult{
				Text:    extractToolResultText(msg),
				IsError: msg.IsError,
			}
		} else {
			ch <- MCPToolResult{
				Text:    "Tool call was skipped by host",
				IsError: true,
			}
		}
	}
	return turn, nil
}

func (d *Driver) consumeTurnStream(
	ctx context.Context,
	sess *acpSession,
	turn *acpTurn,
	model ai.Model,
	normalized ai.TranscriptContext,
	output *ai.Message,
	stream *ai.EventStream,
	failStream func(error),
) {
	thinkingIdx := -1
	textIdx := -1

	closeOpenThinking := func() {
		if thinkingIdx >= 0 {
			c := output.Content[thinkingIdx].Thinking
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingEnd,
				ContentIndex: thinkingIdx,
				Content:      c,
				Partial:      &snap,
			})
			thinkingIdx = -1
		}
	}
	closeOpenText := func() {
		if textIdx >= 0 {
			c := output.Content[textIdx].Text
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventTextEnd,
				ContentIndex: textIdx,
				Content:      c,
				Partial:      &snap,
			})
			textIdx = -1
		}
	}

	appendThoughtDelta := func(delta string) {
		if delta == "" {
			return
		}
		closeOpenText()
		if thinkingIdx < 0 {
			output.Content = append(output.Content, ai.ContentBlock{
				Type:     ai.ContentThinking,
				Thinking: "",
			})
			thinkingIdx = len(output.Content) - 1
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingStart,
				ContentIndex: thinkingIdx,
				Partial:      &snap,
			})
		}
		output.Content[thinkingIdx].Thinking += delta
		snap := output.Clone()
		stream.Push(ai.AssistantMessageEvent{
			Type:         ai.AssistantEventThinkingDelta,
			ContentIndex: thinkingIdx,
			Delta:        delta,
			Partial:      &snap,
		})
	}

	appendTextDelta := func(delta string) {
		if delta == "" {
			return
		}
		closeOpenThinking()
		if textIdx < 0 {
			output.Content = append(output.Content, ai.ContentBlock{
				Type: ai.ContentText,
				Text: "",
			})
			textIdx = len(output.Content) - 1
			snap := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventTextStart,
				ContentIndex: textIdx,
				Partial:      &snap,
			})
		}
		output.Content[textIdx].Text += delta
		snap := output.Clone()
		stream.Push(ai.AssistantMessageEvent{
			Type:         ai.AssistantEventTextDelta,
			ContentIndex: textIdx,
			Delta:        delta,
			Partial:      &snap,
		})
	}

	handleCancel := func() {
		sess.mu.Lock()
		acpSID := sess.acpSessionID
		peer := sess.peer
		if sess.activeTurn == turn {
			sess.activeTurn = nil
		}
		sess.mu.Unlock()

		turn.abort()
		if peer != nil && !peer.IsClosed() && acpSID != "" {
			_ = peer.Notify("session/cancel", map[string]any{"sessionId": acpSID})
			select {
			case <-turn.doneCh:
			case <-time.After(defaultCancelAckGrace):
				// Isolate wedged session so late notifications never leak into future turns.
				d.evictSession(sess)
			}
		} else {
			d.evictSession(sess)
		}
		closeOpenThinking()
		closeOpenText()
		failStream(errors.New("Request was aborted"))
	}

	for {
		item, ok := turn.queue.tryPop()
		if !ok {
			select {
			case <-ctx.Done():
				handleCancel()
				return
			case <-turn.queue.notify:
				continue
			}
		}

		switch item.kind {
		case turnItemThought:
			appendThoughtDelta(item.text)

		case turnItemText:
			appendTextDelta(item.text)

		case turnItemMCPCall:
			calls := []acpTurnItem{item}
			// Coalesce sibling parallel MCP tool calls arriving within a brief window.
			timer := time.NewTimer(mcpCoalesceWindow)
		coalesceLoop:
			for {
				if next, hasNext := turn.queue.tryPop(); hasNext {
					switch next.kind {
					case turnItemMCPCall:
						calls = append(calls, next)
					case turnItemThought:
						appendThoughtDelta(next.text)
					case turnItemText:
						appendTextDelta(next.text)
					default:
						// Push terminal item back for the next resume turn if any (rare).
						turn.queue.push(next)
						break coalesceLoop
					}
					continue
				}
				select {
				case <-ctx.Done():
					timer.Stop()
					for _, c := range calls {
						c.resCh <- MCPToolResult{Text: "Cancelled", IsError: true}
					}
					handleCancel()
					return
				case <-turn.queue.notify:
					continue
				case <-timer.C:
					break coalesceLoop
				}
			}
			timer.Stop()

			closeOpenThinking()
			closeOpenText()

			turn.pendingMu.Lock()
			for _, c := range calls {
				turn.pendingCalls[c.callID] = c.resCh
			}
			turn.pendingMu.Unlock()

			d.mu.Lock()
			for _, c := range calls {
				d.byPendingCall[c.callID] = sess
			}
			d.mu.Unlock()

			for _, c := range calls {
				args := c.toolArgs
				if args == nil {
					args = map[string]any{}
				}
				output.Content = append(output.Content, ai.ToolCallBlock(c.callID, c.toolName, args))
				cIdx := len(output.Content) - 1
				startTC := output.Clone()
				stream.Push(ai.AssistantMessageEvent{
					Type:         ai.AssistantEventToolCallStart,
					ContentIndex: cIdx,
					Partial:      &startTC,
				})
				argsJSON, _ := json.Marshal(args)
				deltaTC := output.Clone()
				stream.Push(ai.AssistantMessageEvent{
					Type:         ai.AssistantEventToolCallDelta,
					ContentIndex: cIdx,
					Delta:        string(argsJSON),
					Partial:      &deltaTC,
				})
				tcCopy := output.Content[cIdx]
				endTC := output.Clone()
				stream.Push(ai.AssistantMessageEvent{
					Type:         ai.AssistantEventToolCallEnd,
					ContentIndex: cIdx,
					ToolCall:     &tcCopy,
					Partial:      &endTC,
				})
			}

			sess.mu.Lock()
			// Account for the assistant toolCall message that AgentLoop appends after this stream completes.
			sess.consumedNonSys = countNonSystemMessages(normalized.Messages) + 1
			sess.lastUsed = time.Now()
			sess.mu.Unlock()

			output.StopReason = ai.StopToolUse
			output.RawStopReason = "tool_use"
			final := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:    ai.AssistantEventDone,
				Reason:  ai.StopToolUse,
				Message: &final,
			})
			stream.End(&final)
			return

		case turnItemDone:
			closeOpenThinking()
			closeOpenText()

			u := ParseACPUsage(item.usage, model)
			output.Usage = &u
			output.RawStopReason = item.stopReason
			switch item.stopReason {
			case "max_tokens", "length":
				output.StopReason = ai.StopLength
			case "cancelled":
				output.StopReason = ai.StopAborted
			default:
				output.StopReason = ai.StopComplete
			}

			sess.mu.Lock()
			if sess.activeTurn == turn {
				sess.activeTurn = nil
			}
			// Account for the completed assistant message appended to the transcript by AgentLoop.
			sess.consumedNonSys = countNonSystemMessages(normalized.Messages) + 1
			sess.lastUsed = time.Now()
			ephem := sess.ephemeral
			sess.mu.Unlock()

			if ephem {
				d.evictSession(sess)
			}

			final := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:    ai.AssistantEventDone,
				Reason:  output.StopReason,
				Message: &final,
			})
			stream.End(&final)
			return

		case turnItemError:
			closeOpenThinking()
			closeOpenText()
			sess.mu.Lock()
			if sess.activeTurn == turn {
				sess.activeTurn = nil
			}
			peerDead := sess.peer == nil || sess.peer.IsClosed()
			ephem := sess.ephemeral
			sess.mu.Unlock()
			if peerDead || ephem {
				d.evictSession(sess)
			}
			failStream(item.err)
			return
		}
	}
}

func (s *acpSession) handleMCPToolCall(httpCtx context.Context, name string, args map[string]any) (MCPToolResult, error) {
	s.mu.Lock()
	turn := s.activeTurn
	acpSID := s.acpSessionID
	s.mu.Unlock()
	if turn == nil {
		return MCPToolResult{Text: "No active ACP prompt turn", IsError: true}, nil
	}

	seq := s.nextCallSeq.Add(1)
	callID := fmt.Sprintf("acp_call_%s_%d", sanitizeCallIDSegment(acpSID), seq)
	resCh := make(chan MCPToolResult, 1)

	turn.queue.push(acpTurnItem{
		kind:     turnItemMCPCall,
		callID:   callID,
		toolName: name,
		toolArgs: args,
		resCh:    resCh,
	})

	select {
	case res := <-resCh:
		return res, nil
	case <-turn.abortCh:
		return MCPToolResult{Text: "ACP turn cancelled", IsError: true}, nil
	case <-httpCtx.Done():
		return MCPToolResult{Text: "MCP HTTP request cancelled", IsError: true}, nil
	}
}

func sanitizeCallIDSegment(s string) string {
	var b strings.Builder
	for i := 0; i < len(s) && b.Len() < 24; i++ {
		c := s[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' {
			b.WriteByte(c)
		}
	}
	if b.Len() == 0 {
		return "s"
	}
	return b.String()
}

func extractACPChunkText(rawContent json.RawMessage) string {
	trimmed := strings.TrimSpace(string(rawContent))
	if trimmed == "" || trimmed == "null" {
		return ""
	}
	if trimmed[0] == '[' {
		var blocks []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if json.Unmarshal(rawContent, &blocks) == nil {
			var sb strings.Builder
			for _, b := range blocks {
				if b.Type == "text" {
					sb.WriteString(b.Text)
				}
			}
			return sb.String()
		}
	}
	var single struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(rawContent, &single) == nil && (single.Type == "text" || single.Type == "") {
		return single.Text
	}
	return ""
}

func (s *acpSession) onPeerNotification(method string, params json.RawMessage) {
	if method != "session/update" {
		return
	}
	var payload struct {
		SessionID string `json:"sessionId"`
		Update    struct {
			SessionUpdate string            `json:"sessionUpdate"`
			Content       json.RawMessage   `json:"content"`
			ConfigOptions []ACPConfigOption `json:"configOptions"`
			CurrentModeID string            `json:"currentModeId"`
			Entries       []struct {
				Content string `json:"content"`
				Title   string `json:"title"`
			} `json:"entries"`
		} `json:"update"`
	}
	if json.Unmarshal(params, &payload) != nil {
		return
	}

	s.mu.Lock()
	if s.acpSessionID != "" && payload.SessionID != "" && payload.SessionID != s.acpSessionID {
		s.mu.Unlock()
		return
	}
	turn := s.activeTurn
	s.mu.Unlock()

	switch payload.Update.SessionUpdate {
	case "agent_thought_chunk":
		if turn != nil && !turn.cancelled.Load() {
			if txt := extractACPChunkText(payload.Update.Content); txt != "" {
				turn.queue.push(acpTurnItem{kind: turnItemThought, text: txt})
			}
		}

	case "plan":
		if turn != nil && !turn.cancelled.Load() && len(payload.Update.Entries) > 0 {
			var lines []string
			for _, e := range payload.Update.Entries {
				label := strings.TrimSpace(e.Content)
				if label == "" {
					label = strings.TrimSpace(e.Title)
				}
				if label != "" {
					lines = append(lines, "- "+label)
				}
			}
			if len(lines) > 0 {
				turn.queue.push(acpTurnItem{kind: turnItemThought, text: strings.Join(lines, "\n") + "\n"})
			}
		}

	case "agent_message_chunk":
		if turn != nil && !turn.cancelled.Load() {
			if txt := extractACPChunkText(payload.Update.Content); txt != "" {
				turn.queue.push(acpTurnItem{kind: turnItemText, text: txt})
			}
		}

	case "config_option_update":
		if len(payload.Update.ConfigOptions) > 0 {
			s.applyConfigUpdate(payload.Update.ConfigOptions)
		}

	case "current_mode_update":
		if payload.Update.CurrentModeID != "" {
			s.mu.Lock()
			s.currentMode = payload.Update.CurrentModeID
			s.mu.Unlock()
		}
	}
}

func isOwnMCPToolCall(call PermissionToolCall, mcpNamespace string) bool {
	if mcpNamespace == "" {
		return false
	}
	name := strings.TrimSpace(call.Name)
	if name == "" {
		name = strings.TrimSpace(call.ToolName)
	}
	for _, pfx := range []string{
		"mcp_" + mcpNamespace + "_",
		"mcp__" + mcpNamespace + "__",
		mcpNamespace + "__",
		mcpNamespace + ":",
		mcpNamespace + "/",
	} {
		if strings.HasPrefix(name, pfx) {
			return true
		}
	}
	for _, m := range []map[string]any{call.RawInput, call.Args, call.Meta} {
		if m == nil {
			continue
		}
		for _, k := range []string{"providerIdentifier", "serverName", "mcpServer", "ServerName"} {
			if v, ok := m[k].(string); ok && v == mcpNamespace {
				return true
			}
		}
	}
	return false
}

func findPermissionOptionID(options []PermissionOption, wantAllow bool) string {
	for _, o := range options {
		if wantAllow && (o.Kind == "allow_once" || strings.HasPrefix(o.Kind, "allow")) {
			return o.OptionID
		}
		if !wantAllow && (o.Kind == "reject_once" || strings.HasPrefix(o.Kind, "reject") || o.OptionID == "deny") {
			return o.OptionID
		}
	}
	for _, o := range options {
		if wantAllow && strings.EqualFold(o.OptionID, "allow") {
			return o.OptionID
		}
		if !wantAllow && strings.EqualFold(o.OptionID, "deny") {
			return o.OptionID
		}
	}
	return ""
}

func (s *acpSession) onPeerRequest(ctx context.Context, method string, params json.RawMessage) (any, *RPCError) {
	if method != "session/request_permission" {
		return nil, &RPCError{Code: -32601, Message: "method not found: " + method}
	}

	var reqWire struct {
		SessionID string             `json:"sessionId"`
		ToolCall  PermissionToolCall `json:"toolCall"`
		Options   []PermissionOption `json:"options"`
	}
	if err := json.Unmarshal(params, &reqWire); err != nil {
		return nil, &RPCError{Code: -32602, Message: "invalid session/request_permission params"}
	}

	s.mu.Lock()
	turn := s.activeTurn
	mode := s.currentMode
	hasMCP := s.mcp != nil
	nativeTools := s.nativeTools
	mcpNS := ""
	if s.mcp != nil {
		mcpNS = s.mcp.Namespace()
	}
	s.mu.Unlock()

	if turn != nil && turn.cancelled.Load() {
		return map[string]any{"outcome": map[string]any{"outcome": "cancelled"}}, nil
	}

	// 1. Always approve calls targeting pi-go's own loopback MCP bridge (`mcp_pi_*`),
	// because pi-go executes and gates those tool calls inside its own AgentLoop & extensions.
	if hasMCP && isOwnMCPToolCall(reqWire.ToolCall, mcpNS) {
		if allowID := findPermissionOptionID(reqWire.Options, true); allowID != "" {
			return map[string]any{
				"outcome": map[string]any{
					"outcome":  "selected",
					"optionId": allowID,
				},
			}, nil
		}
	}

	// 2. Delegate to custom PermissionHandler if provided.
	if s.driver.cfg.PermissionHandler != nil {
		chosen, err := s.driver.cfg.PermissionHandler(ctx, PermissionRequest{
			SessionID: reqWire.SessionID,
			Mode:      mode,
			ToolCall:  reqWire.ToolCall,
			Options:   reqWire.Options,
		})
		if err != nil || chosen == "" {
			return map[string]any{"outcome": map[string]any{"outcome": "cancelled"}}, nil
		}
		return map[string]any{
			"outcome": map[string]any{
				"outcome":  "selected",
				"optionId": chosen,
			},
		}, nil
	}

	// 3. When pi-go's own tools are bridged via loopback MCP and NativeTools is false,
	// decline duplicate native write/execute tools so all side-effects route through pi-go's tools.
	kind := strings.ToLower(strings.TrimSpace(reqWire.ToolCall.Kind))
	isReadOnly := kind == "read" || kind == "search" || kind == "think"
	if hasMCP && !nativeTools && !isReadOnly {
		if denyID := findPermissionOptionID(reqWire.Options, false); denyID != "" {
			return map[string]any{
				"outcome": map[string]any{
					"outcome":  "selected",
					"optionId": denyID,
				},
			}, nil
		}
	}

	// 4. Native ACP mode policy ("auto", "accept-edits", "plan", "default").
	allow := false
	switch mode {
	case "auto":
		allow = true
	case "accept-edits":
		allow = isReadOnly || kind == "edit" || kind == "move"
	case "plan", "default":
		allow = isReadOnly
	default:
		allow = isReadOnly
	}
	chosenID := findPermissionOptionID(reqWire.Options, allow)
	if chosenID == "" {
		return map[string]any{"outcome": map[string]any{"outcome": "cancelled"}}, nil
	}
	return map[string]any{
		"outcome": map[string]any{
			"outcome":  "selected",
			"optionId": chosenID,
		},
	}, nil
}

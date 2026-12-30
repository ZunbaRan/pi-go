// Session pool lifecycle: launch fingerprint, turn ownership, parked
// sessions, the idle reaper and the warm-session cap.
//
// The lifecycle rules (reuse only when the launch is the same, park a reaped
// session's upstream id and resume it, reap idle agents, never kill a turn
// that is merely in flight) are adapted from Alma
// (server-go/internal/acpsession/manager.go). Copyright (c) 2025-2026 yetone.
// Licensed under the MIT License.

package acp

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"pi-go/pkg/ai"
)

// ErrSessionBusy is returned when a turn is requested on a session whose
// previous turn is still streaming. Two turns sharing one session id are
// never interleaved, and the running turn is never killed to make room.
var ErrSessionBusy = errors.New("ACP session is busy: another turn with the same session id is still running")

type turnItemKind int

const (
	turnItemThought turnItemKind = iota + 1
	turnItemText
	turnItemMCPCall
	turnItemDone
	turnItemError
)

type acpTurnItem struct {
	kind     turnItemKind
	text     string
	callID   string
	toolName string
	toolArgs map[string]any
	resCh    chan MCPToolResult
	// abandoned is set when the agent gave up on the MCP request behind an
	// MCP call item (HTTP request cancelled) before or after it surfaced.
	abandoned  *atomic.Bool
	stopReason string
	usage      *ACPUsageWire
	err        error
}

// turnQueue is an unbounded FIFO queue so stdio JSON-RPC notifications never block Peer.readStdoutLoop.
type turnQueue struct {
	mu     sync.Mutex
	items  []acpTurnItem
	notify chan struct{}
}

func newTurnQueue() *turnQueue {
	return &turnQueue{
		notify: make(chan struct{}, 1),
	}
}

func (q *turnQueue) push(item acpTurnItem) {
	q.mu.Lock()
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

// acpTurn is one `session/prompt` in flight. It may span several Stream
// calls: each client tool call ends a Stream with StopToolUse and the next
// Stream attaches to the same turn with the tool results.
type acpTurn struct {
	abortCh   chan struct{}
	abortOnce sync.Once
	// doneCh is closed once the agent has ended the prompt (or the
	// connection is gone): only then has the agent stopped writing.
	doneCh    chan struct{}
	queue     *turnQueue
	cancelCtx context.Context
	cancelFn  context.CancelFunc
	cancelled atomic.Bool

	pendingMu    sync.Mutex
	pendingCalls map[string]chan MCPToolResult
	// issued holds every tool call id this turn surfaced to the host.
	issued map[string]bool
	// detachedAt is when the last Stream let go of the turn (zero while one
	// is attached).
	detachedAt time.Time

	// sysHash identifies the system prompt this turn carried inline.
	sysHash string
}

func newACPTurn() *acpTurn {
	ctx, cancel := context.WithCancel(context.Background())
	return &acpTurn{
		abortCh:      make(chan struct{}),
		doneCh:       make(chan struct{}),
		queue:        newTurnQueue(),
		cancelCtx:    ctx,
		cancelFn:     cancel,
		pendingCalls: make(map[string]chan MCPToolResult),
		issued:       make(map[string]bool),
	}
}

// abort marks the turn cancelled, releases every tool call waiting on it and
// has the turn guard send session/cancel. The prompt itself stays open until
// the agent ends it (see doneCh).
func (t *acpTurn) abort() {
	t.cancelled.Store(true)
	t.abortOnce.Do(func() {
		close(t.abortCh)
	})
	t.cancelFn()
}

func (t *acpTurn) settled() bool {
	select {
	case <-t.doneCh:
		return true
	default:
		return false
	}
}

// continues reports whether trailing tool results belong to this turn.
func (t *acpTurn) continues(trailing map[string]ai.Message) bool {
	if len(trailing) == 0 {
		return false
	}
	t.pendingMu.Lock()
	defer t.pendingMu.Unlock()
	for id := range trailing {
		if t.issued[id] {
			return true
		}
	}
	return false
}

func waitTurnSettled(ctx context.Context, turn *acpTurn, grace time.Duration) bool {
	if turn == nil {
		return true
	}
	if grace <= 0 {
		grace = DefaultCancelGrace
	}
	timer := time.NewTimer(grace + 250*time.Millisecond)
	defer timer.Stop()
	select {
	case <-turn.doneCh:
		return true
	case <-timer.C:
		return false
	case <-ctx.Done():
		return false
	}
}

// LaunchSpec is everything that decides which agent process and upstream
// session a pooled ACP session is. A pooled session is reused only for a
// request whose spec hashes to the same fingerprint.
type LaunchSpec struct {
	Cwd        string
	BinaryPath string
	ProfileDir string
	Args       []string
	ExtraEnv   []string
	// MCPSignature describes the MCP bridge the session was opened with.
	MCPSignature string
}

// LaunchFingerprint hashes a LaunchSpec.
func LaunchFingerprint(spec LaunchSpec) string {
	h := sha256.New()
	write := func(tag, v string) {
		fmt.Fprintf(h, "%s=%d:%s\n", tag, len(v), v)
	}
	write("cwd", spec.Cwd)
	write("bin", spec.BinaryPath)
	write("profile", spec.ProfileDir)
	for _, a := range spec.Args {
		write("arg", a)
	}
	for _, e := range spec.ExtraEnv {
		write("env", e)
	}
	write("mcp", spec.MCPSignature)
	return hex.EncodeToString(h.Sum(nil)[:16])
}

func mcpLaunchSignature(hasTools bool, budget int, nativeTools bool) string {
	return fmt.Sprintf("loopback-http=%t;budget=%d;native=%t", hasTools, budget, nativeTools)
}

func isFilesystemRoot(p string) bool {
	vol := filepath.VolumeName(p)
	return strings.Trim(p[len(vol):], `/\`) == ""
}

// ResolveCwd returns the workspace directory an ACP session runs in.
//
// An explicitly configured directory must exist. Without one the process
// working directory is the fallback, but never the filesystem root: a
// desktop app launched from a dock or a service manager runs in "/", and an
// agent must not be handed the whole disk as its workspace by accident.
func ResolveCwd(explicit string) (string, error) {
	return resolveCwdWith(explicit, os.Getwd)
}

func resolveCwdWith(explicit string, getwd func() (string, error)) (string, error) {
	cwd := strings.TrimSpace(explicit)
	fallback := false
	if cwd == "" {
		wd, err := getwd()
		if err != nil || strings.TrimSpace(wd) == "" {
			return "", errors.New("ACP working directory is not configured and the process working directory is unavailable; set DriverConfig.Cwd")
		}
		cwd = wd
		fallback = true
	}
	abs, err := filepath.Abs(cwd)
	if err != nil {
		return "", fmt.Errorf("resolving ACP working directory %q: %w", cwd, err)
	}
	abs = filepath.Clean(abs)
	if fallback && isFilesystemRoot(abs) {
		return "", fmt.Errorf("ACP working directory is not configured and the process is running in the filesystem root (%s); set DriverConfig.Cwd to the workspace directory", abs)
	}
	st, err := os.Stat(abs)
	if err != nil || !st.IsDir() {
		return "", fmt.Errorf("ACP working directory %q does not exist or is not a directory", abs)
	}
	return abs, nil
}

type agentCaps struct {
	image              bool
	canLoad            bool
	canResume          bool
	systemPromptAppend bool
}

func mapAt(m map[string]any, key string) map[string]any {
	if m == nil {
		return nil
	}
	sub, _ := m[key].(map[string]any)
	return sub
}

// parseAgentCapabilities reads an `initialize` result leniently.
func parseAgentCapabilities(raw json.RawMessage) agentCaps {
	caps := agentCaps{image: true}
	var top map[string]any
	if json.Unmarshal(raw, &top) != nil {
		return caps
	}
	ac := mapAt(top, "agentCapabilities")
	if pc := mapAt(ac, "promptCapabilities"); pc != nil {
		caps.image, _ = pc["image"].(bool)
	}
	caps.canLoad, _ = ac["loadSession"].(bool)
	if sc := mapAt(ac, "sessionCapabilities"); sc != nil {
		_, caps.canResume = sc["resume"].(map[string]any)
	}
	if sp := mapAt(mapAt(mapAt(ac, "_meta"), "antigravity"), "systemPrompt"); sp != nil {
		caps.systemPromptAppend, _ = sp["append"].(bool)
	}
	return caps
}

// systemPromptMeta is `_meta.antigravity.systemPrompt.append`: how agy takes
// a client's system prompt, instead of a text block it answers as a quote.
func systemPromptMeta(text string) map[string]any {
	return map[string]any{
		"antigravity": map[string]any{
			"systemPrompt": map[string]any{"append": text},
		},
	}
}

func shortHash(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:8])
}

func toolNameSet(decls []ai.ToolDeclaration) map[string]bool {
	out := make(map[string]bool, len(decls))
	for _, d := range decls {
		if strings.TrimSpace(d.Name) != "" {
			out[d.Name] = true
		}
	}
	return out
}

// parkedSession is an upstream agent session the reaper ended: the key's
// next agent resumes it instead of replaying the transcript.
type parkedSession struct {
	acpSessionID  string
	fingerprint   string
	consumedCount int
	consumedHash  string
	sysInlineHash string
	at            time.Time
}

type acpSession struct {
	driver      *Driver
	key         string
	ephemeral   bool
	cwd         string
	profileDir  string
	nativeTools bool
	fingerprint string
	peer        *Peer
	guard       *TurnGuard
	createdAt   time.Time

	mu             sync.Mutex
	mcp            *LoopbackMCPServer
	mcpUnsupported bool
	acpSessionID   string
	supportsImg    bool
	sysAppend      bool
	configuredMode string
	configOptions  []ACPConfigOption
	legacyModes    bool
	currentModel   string
	currentThought string
	currentMode    string
	defaultModel   string
	initialThought string
	defaultThought map[string]string
	// sysInlineHash identifies the system prompt last delivered inline.
	sysInlineHash string
	// consumedCount / consumedHash describe the transcript prefix the
	// upstream session has seen. They move only when a prompt succeeds.
	consumedCount int
	consumedHash  string
	toolsSig      string
	toolNames     map[string]bool
	activeTurn    *acpTurn
	// streaming is true while a Stream call owns the session.
	streaming bool
	// retired is set by the reaper as it takes an idle session out of the pool.
	retired     bool
	lastUsed    time.Time
	dead        bool
	contextUsed int
	contextSize int
	nextCallSeq atomic.Int64
}

func (s *acpSession) isAlive() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return !s.dead && !s.retired && s.peer != nil && !s.peer.IsClosed()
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
		_ = peer.Close(peerCloseGrace)
	}
}

// release ends a Stream call's ownership of the session.
func (s *acpSession) release() {
	now := time.Now()
	s.mu.Lock()
	s.streaming = false
	s.lastUsed = now
	turn := s.activeTurn
	s.mu.Unlock()
	if turn != nil {
		turn.pendingMu.Lock()
		turn.detachedAt = now
		turn.pendingMu.Unlock()
	}
}

type claimState int

const (
	claimDead        claimState = iota // closed, retired, or its agent is gone
	claimBusy                          // another Stream owns it
	claimSettling                      // a cancelled prompt has not ended yet
	claimPausedOther                   // a paused turn this request does not continue
	claimStale                         // idle, but not the session this request needs
	claimResume                        // claimed: attach to the paused turn
	claimIdle                          // claimed: start a new prompt
)

type reuseRequest struct {
	fingerprint string
	mode        string
	decls       []ai.ToolDeclaration
	toolsSig    string
	digests     []string
	trailing    map[string]ai.Message
}

// claim decides, atomically, what a request may do with a pooled session,
// and takes ownership (streaming = true) when it may use it.
func (s *acpSession) claim(req reuseRequest) (claimState, *acpTurn, string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dead || s.retired || s.peer == nil || s.peer.IsClosed() {
		return claimDead, nil, "session closed"
	}
	if s.streaming {
		return claimBusy, nil, ""
	}
	if turn := s.activeTurn; turn != nil {
		switch {
		case turn.cancelled.Load():
			if !turn.settled() {
				return claimSettling, turn, ""
			}
			// Cancelled and ended: the session is idle again.
			s.activeTurn = nil
		case turn.continues(req.trailing):
			s.streaming = true
			s.lastUsed = time.Now()
			return claimResume, turn, ""
		default:
			return claimPausedOther, turn, ""
		}
	}
	if req.fingerprint == "" || s.fingerprint != req.fingerprint {
		return claimStale, nil, "launch fingerprint changed"
	}
	if req.toolsSig != s.toolsSig {
		if s.mcp == nil {
			if len(req.decls) > 0 && !s.mcpUnsupported {
				return claimStale, nil, "tools were added to a session opened without the MCP bridge"
			}
		} else {
			added := false
			for name := range toolNameSet(req.decls) {
				if !s.toolNames[name] {
					added = true
					break
				}
			}
			_, notified := s.mcp.UpdateTools(req.decls)
			if added && notified == 0 {
				return claimStale, nil, "tools were added and the agent holds no tool-update stream"
			}
		}
		s.toolsSig = req.toolsSig
		s.toolNames = toolNameSet(req.decls)
	}
	if s.consumedCount > len(req.digests) || prefixHash(req.digests[:s.consumedCount]) != s.consumedHash {
		return claimStale, nil, "transcript branch changed"
	}
	if req.mode != "" {
		s.configuredMode = req.mode
	}
	s.streaming = true
	s.lastUsed = time.Now()
	return claimIdle, nil, ""
}

type reapState int

const (
	reapKeep reapState = iota
	reapDead
	reapWedged
	reapIdle
)

func (s *acpSession) reapState(now time.Time, pausedTTL time.Duration) (reapState, time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dead || s.retired || s.peer == nil || s.peer.IsClosed() {
		return reapDead, s.lastUsed
	}
	if s.streaming {
		return reapKeep, s.lastUsed
	}
	if turn := s.activeTurn; turn != nil {
		if !turn.cancelled.Load() {
			turn.pendingMu.Lock()
			detached := turn.detachedAt
			turn.pendingMu.Unlock()
			if pausedTTL > 0 && !detached.IsZero() && now.Sub(detached) >= pausedTTL {
				return reapWedged, s.lastUsed
			}
			return reapKeep, s.lastUsed
		}
		if !turn.settled() {
			return reapKeep, s.lastUsed // the turn guard owns it
		}
		// Cancelled and ended: idle.
	}
	return reapIdle, s.lastUsed
}

func (s *acpSession) defaultThoughtLocked() string {
	if v := s.defaultThought[s.currentModel]; v != "" {
		return v
	}
	return s.initialThought
}

// applySessionReplyLocked records what `session/new` (or load / resume) said
// about the session's model, thinking level and mode.
func (s *acpSession) applySessionReplyLocked(reply SessionNewReply) {
	s.configOptions = reply.ConfigOptions
	s.legacyModes = reply.Modes != nil
	if mOpt := configOptionByCategory(reply.ConfigOptions, "model"); mOpt != nil {
		s.currentModel = mOpt.CurrentString()
	} else if reply.Models != nil {
		s.currentModel = strings.TrimSpace(reply.Models.CurrentModelID)
	}
	if tOpt := configOptionByCategory(reply.ConfigOptions, "thought_level"); tOpt != nil {
		s.currentThought = tOpt.CurrentString()
	}
	if modeOpt := configOptionByCategory(reply.ConfigOptions, "mode"); modeOpt != nil {
		s.currentMode = modeOpt.CurrentString()
	} else if reply.Modes != nil && reply.Modes.CurrentModeID != "" {
		s.currentMode = reply.Modes.CurrentModeID
	}
	s.defaultModel = s.currentModel
	s.initialThought = s.currentThought
	if s.currentModel != "" && s.currentThought != "" {
		s.defaultThought[s.currentModel] = s.currentThought
	}
}

func (s *acpSession) applyConfigUpdate(incoming []ACPConfigOption) {
	if len(incoming) == 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	keyOf := func(o ACPConfigOption) string {
		if o.Category != "" {
			return o.Category
		}
		return o.ID
	}
	byKey := make(map[string]ACPConfigOption, len(s.configOptions)+len(incoming))
	var order []string
	for _, o := range s.configOptions {
		k := keyOf(o)
		if _, seen := byKey[k]; !seen {
			order = append(order, k)
		}
		byKey[k] = o
	}
	sawThought := false
	for _, o := range incoming {
		k := keyOf(o)
		prev, seen := byKey[k]
		if !seen {
			order = append(order, k)
		} else {
			// A bare acknowledgement ({id, currentValue}) keeps what is
			// already known about the option.
			if len(o.Options) == 0 {
				o.Options = prev.Options
			}
			if o.Name == "" {
				o.Name = prev.Name
			}
			if o.Type == "" {
				o.Type = prev.Type
			}
			if o.ID == "" {
				o.ID = prev.ID
			}
		}
		if k == "thought_level" {
			sawThought = true
		}
		byKey[k] = o
	}
	merged := make([]ACPConfigOption, 0, len(order))
	for _, k := range order {
		merged = append(merged, byKey[k])
	}
	s.configOptions = merged
	prevModel := s.currentModel
	if mOpt := configOptionByCategory(merged, "model"); mOpt != nil && mOpt.CurrentString() != "" {
		s.currentModel = mOpt.CurrentString()
	}
	if tOpt := configOptionByCategory(merged, "thought_level"); tOpt != nil && tOpt.CurrentString() != "" {
		s.currentThought = tOpt.CurrentString()
	}
	if modeOpt := configOptionByCategory(merged, "mode"); modeOpt != nil && modeOpt.CurrentString() != "" {
		s.currentMode = modeOpt.CurrentString()
	}
	// The thinking level a model shows when it first becomes current is its
	// default: that is what "off" goes back to.
	if sawThought && s.currentModel != "" && s.currentModel != prevModel && s.currentThought != "" {
		if _, known := s.defaultThought[s.currentModel]; !known {
			s.defaultThought[s.currentModel] = s.currentThought
		}
	}
}

func (s *acpSession) noteContextUsage(cu ContextUsage) {
	s.mu.Lock()
	s.contextUsed = cu.Used
	model := s.currentModel
	changed := false
	if cu.Size > 0 && cu.Size != s.contextSize {
		s.contextSize = cu.Size
		changed = true
	}
	s.mu.Unlock()
	if changed && model != "" {
		s.driver.noteContextWindow(model, cu.Size)
	}
}

func (s *acpSession) contextUsedTokens() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.contextUsed
}

func (s *acpSession) handleMCPToolCall(httpCtx context.Context, name string, args map[string]any) (MCPToolResult, error) {
	s.mu.Lock()
	turn := s.activeTurn
	acpSID := s.acpSessionID
	s.mu.Unlock()
	if turn == nil || turn.cancelled.Load() {
		return MCPToolResult{Text: "No active ACP prompt turn", IsError: true}, nil
	}

	seq := s.nextCallSeq.Add(1)
	callID := fmt.Sprintf("acp_call_%s_%d", sanitizeCallIDSegment(acpSID), seq)
	resCh := make(chan MCPToolResult, 1)
	abandoned := new(atomic.Bool)

	turn.queue.push(acpTurnItem{
		kind:      turnItemMCPCall,
		callID:    callID,
		toolName:  name,
		toolArgs:  args,
		resCh:     resCh,
		abandoned: abandoned,
	})

	select {
	case res := <-resCh:
		return res, nil
	case <-turn.abortCh:
		return MCPToolResult{Text: "ACP turn cancelled", IsError: true}, nil
	case <-httpCtx.Done():
		// The agent gave up on this MCP request: forget the pending call so
		// nothing waits on it and a late host result is simply dropped.
		abandoned.Store(true)
		turn.pendingMu.Lock()
		delete(turn.pendingCalls, callID)
		turn.pendingMu.Unlock()
		s.driver.mu.Lock()
		delete(s.driver.byPendingCall, callID)
		s.driver.mu.Unlock()
		return MCPToolResult{Text: "MCP request cancelled", IsError: true}, nil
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
		SessionID string          `json:"sessionId"`
		Update    json.RawMessage `json:"update"`
	}
	if json.Unmarshal(params, &payload) != nil || len(payload.Update) == 0 {
		return
	}
	var head struct {
		SessionUpdate string `json:"sessionUpdate"`
	}
	if json.Unmarshal(payload.Update, &head) != nil {
		return
	}

	s.mu.Lock()
	if s.acpSessionID != "" && payload.SessionID != "" && payload.SessionID != s.acpSessionID {
		s.mu.Unlock()
		return
	}
	turn := s.activeTurn
	s.mu.Unlock()
	// Content only counts for a live turn: a cancelled turn's late chunks,
	// and the conversation a session/load replays, are dropped here.
	live := turn != nil && !turn.cancelled.Load()

	switch head.SessionUpdate {
	case "agent_thought_chunk", "agent_message_chunk":
		if !live {
			return
		}
		var u struct {
			Content json.RawMessage `json:"content"`
		}
		if json.Unmarshal(payload.Update, &u) != nil {
			return
		}
		txt := extractACPChunkText(u.Content)
		if txt == "" {
			return
		}
		kind := turnItemText
		if head.SessionUpdate == "agent_thought_chunk" {
			kind = turnItemThought
		}
		turn.queue.push(acpTurnItem{kind: kind, text: txt})

	case "plan":
		if !live {
			return
		}
		var u struct {
			Entries []map[string]any `json:"entries"`
		}
		if json.Unmarshal(payload.Update, &u) != nil {
			return
		}
		var lines []string
		for _, e := range u.Entries {
			label, _ := e["content"].(string)
			label = strings.TrimSpace(label)
			if label == "" {
				title, _ := e["title"].(string)
				label = strings.TrimSpace(title)
			}
			if label != "" {
				lines = append(lines, "- "+label)
			}
		}
		if len(lines) > 0 {
			turn.queue.push(acpTurnItem{kind: turnItemThought, text: strings.Join(lines, "\n") + "\n"})
		}

	case "config_option_update":
		var u struct {
			ConfigOptions []ACPConfigOption `json:"configOptions"`
		}
		if json.Unmarshal(payload.Update, &u) == nil && len(u.ConfigOptions) > 0 {
			s.applyConfigUpdate(u.ConfigOptions)
		}

	case "current_mode_update":
		var u struct {
			CurrentModeID string `json:"currentModeId"`
		}
		if json.Unmarshal(payload.Update, &u) == nil && u.CurrentModeID != "" {
			s.mu.Lock()
			s.currentMode = u.CurrentModeID
			s.mu.Unlock()
		}

	case "usage_update":
		var u map[string]any
		if json.Unmarshal(payload.Update, &u) == nil {
			if cu, ok := ParseUsageUpdate(u); ok {
				s.noteContextUsage(cu)
			}
		}
	}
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
	reportedMode := s.currentMode
	mcpSrv := s.mcp
	policy := permissionPolicy{
		Mode:        s.configuredMode,
		HasMCP:      s.mcp != nil,
		NativeTools: s.nativeTools,
	}
	s.mu.Unlock()

	if turn != nil && turn.cancelled.Load() {
		return permissionCancelled(), nil
	}

	// 1. Approve calls targeting pi-go's own loopback MCP bridge, because
	// pi-go executes and gates those tool calls inside its own AgentLoop &
	// extensions. The bridge is recognized by this session's random server
	// name and a tool it really serves, never by tool arguments.
	if mcpSrv != nil && isOwnMCPToolCall(reqWire.ToolCall, mcpSrv.ServerName(), mcpSrv.HasTool) {
		if allowID := SelectPermissionOption(reqWire.Options, true); allowID != "" {
			return permissionSelected(allowID), nil
		}
	}

	// 2. Delegate to custom PermissionHandler if provided.
	if handler := s.driver.ConfigSnapshot().PermissionHandler; handler != nil {
		mode := reportedMode
		if mode == "" {
			mode = policy.Mode
		}
		chosen, err := handler(ctx, PermissionRequest{
			SessionID: reqWire.SessionID,
			Mode:      mode,
			ToolCall:  reqWire.ToolCall,
			Options:   reqWire.Options,
		})
		if err != nil || chosen == "" {
			return permissionCancelled(), nil
		}
		return permissionSelected(chosen), nil
	}

	// 3. No handler: reads are allowed; write/edit/delete/move/execute (and
	// anything unclassified) are denied unless the host explicitly chose
	// Mode "auto".
	chosenID := SelectPermissionOption(reqWire.Options, defaultPermissionAllow(policy, reqWire.ToolCall))
	if chosenID == "" {
		return permissionCancelled(), nil
	}
	return permissionSelected(chosenID), nil
}

// --- Driver pool operations -------------------------------------------------

func (d *Driver) track(s *acpSession) {
	d.mu.Lock()
	d.all[s] = struct{}{}
	d.mu.Unlock()
}

func (d *Driver) evictSession(s *acpSession) {
	if s == nil {
		return
	}
	d.mu.Lock()
	delete(d.all, s)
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

// dropPendingCalls forgets every tool call a turn is still waiting on.
func (d *Driver) dropPendingCalls(turn *acpTurn) {
	if turn == nil {
		return
	}
	turn.pendingMu.Lock()
	ids := make([]string, 0, len(turn.pendingCalls))
	for id := range turn.pendingCalls {
		ids = append(ids, id)
	}
	turn.pendingCalls = make(map[string]chan MCPToolResult)
	turn.pendingMu.Unlock()
	if len(ids) == 0 {
		return
	}
	d.mu.Lock()
	for _, id := range ids {
		delete(d.byPendingCall, id)
	}
	d.mu.Unlock()
}

// lockKey serializes session acquisition per host session id.
func (d *Driver) lockKey(ctx context.Context, key string) (func(), error) {
	d.mu.Lock()
	ch := d.keyLocks[key]
	if ch == nil {
		ch = make(chan struct{}, 1)
		d.keyLocks[key] = ch
	}
	d.mu.Unlock()
	select {
	case ch <- struct{}{}:
		return func() { <-ch }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (d *Driver) lookupSession(key string, trailing map[string]ai.Message) *acpSession {
	d.mu.Lock()
	defer d.mu.Unlock()
	for callID := range trailing {
		if cand, ok := d.byPendingCall[callID]; ok && cand != nil {
			return cand
		}
	}
	if key != "" {
		return d.sessions[key]
	}
	return nil
}

func (d *Driver) takeParked(key, fingerprint string, digests []string) (parkedSession, bool) {
	if key == "" {
		return parkedSession{}, false
	}
	d.mu.Lock()
	p, ok := d.parked[key]
	delete(d.parked, key)
	d.mu.Unlock()
	if !ok || p.acpSessionID == "" || p.fingerprint != fingerprint {
		return parkedSession{}, false
	}
	if p.consumedCount > len(digests) || prefixHash(digests[:p.consumedCount]) != p.consumedHash {
		return parkedSession{}, false
	}
	return p, true
}

// ParkedSessionID returns the upstream session id the reaper parked for a
// host session id ("" when none).
func (d *Driver) ParkedSessionID(sessionID string) string {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.parked[strings.TrimSpace(sessionID)].acpSessionID
}

// WarmSessionCount reports how many agent processes the driver holds.
func (d *Driver) WarmSessionCount() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.all)
}

func (d *Driver) ensureReaper() {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || d.reapStop != nil {
		return
	}
	interval := d.cfg.ReapInterval
	stop := make(chan struct{})
	d.reapStop = stop
	go func() {
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-stop:
				return
			case now := <-ticker.C:
				d.ReapIdle(now)
			}
		}
	}()
}

// ReapIdle runs one pass of the idle reaper as of now and returns the host
// session ids whose agents it ended. It ends agents idle past IdleSessionTTL,
// the oldest idle ones beyond MaxWarmSessions, agents that have died, and
// agents whose paused tool turn has waited past PausedTurnTTL for the host.
// An agent with a turn streaming is never touched. A reaped idle session's
// upstream id is parked, so the next turn resumes it (session/resume or
// session/load) instead of replaying the transcript. The background reaper
// calls this once per ReapInterval.
func (d *Driver) ReapIdle(now time.Time) []string {
	cfg := d.ConfigSnapshot()
	ttl := cfg.IdleSessionTTL
	maxWarm := cfg.MaxWarmSessions
	pausedTTL := cfg.PausedTurnTTL

	type idleEntry struct {
		s    *acpSession
		last time.Time
	}
	var idle []idleEntry
	var gone []*acpSession
	var wedged []*acpSession

	d.mu.Lock()
	for s := range d.all {
		state, last := s.reapState(now, pausedTTL)
		switch state {
		case reapDead:
			gone = append(gone, s)
		case reapWedged:
			wedged = append(wedged, s)
		case reapIdle:
			idle = append(idle, idleEntry{s: s, last: last})
		}
	}
	d.mu.Unlock()

	sort.SliceStable(idle, func(i, j int) bool {
		if idle[i].last.Equal(idle[j].last) {
			return idle[i].s.createdAt.Before(idle[j].s.createdAt)
		}
		return idle[i].last.Before(idle[j].last)
	})

	reaped := []string{}
	for i, e := range idle {
		idleFor := now.Sub(e.last)
		overCap := maxWarm > 0 && len(idle)-i > maxWarm && idleFor >= warmCapMinIdle
		if idleFor < ttl && !overCap {
			continue
		}
		if d.retireIdle(e.s, now) {
			reaped = append(reaped, e.s.key)
			d.evictSession(e.s)
		}
	}
	for _, s := range wedged {
		s.mu.Lock()
		turn := s.activeTurn
		streaming := s.streaming
		s.mu.Unlock()
		if streaming {
			continue
		}
		if turn != nil {
			turn.abort()
			d.dropPendingCalls(turn)
		}
		reaped = append(reaped, s.key)
		d.evictSession(s)
	}
	for _, s := range gone {
		d.evictSession(s)
	}
	return reaped
}

// retireIdle takes an idle session out of the pool atomically (no Stream can
// claim it afterwards) and parks its upstream session id.
func (d *Driver) retireIdle(s *acpSession, now time.Time) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dead || s.retired || s.streaming {
		return false
	}
	if turn := s.activeTurn; turn != nil {
		if !turn.cancelled.Load() || !turn.settled() {
			return false
		}
		s.activeTurn = nil
	}
	s.retired = true
	if s.key != "" && s.acpSessionID != "" && s.consumedCount > 0 && d.sessions[s.key] == s {
		d.parked[s.key] = parkedSession{
			acpSessionID:  s.acpSessionID,
			fingerprint:   s.fingerprint,
			consumedCount: s.consumedCount,
			consumedHash:  s.consumedHash,
			sysInlineHash: s.sysInlineHash,
			at:            now,
		}
		for len(d.parked) > maxParkedSessions {
			oldest := ""
			for k, p := range d.parked {
				if oldest == "" || p.at.Before(d.parked[oldest].at) {
					oldest = k
				}
			}
			delete(d.parked, oldest)
		}
	}
	return true
}

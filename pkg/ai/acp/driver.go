package acp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"strings"
	"sync"
	"time"

	"pi-go/pkg/ai"
)

const (
	defaultInitializeTimeout = 30 * time.Second
	defaultSessionNewTimeout = 60 * time.Second
	defaultSetOptionTimeout  = 15 * time.Second
	defaultIdleSessionTTL    = 10 * time.Minute
	defaultMaxWarmSessions   = 4
	defaultPausedTurnTTL     = 30 * time.Minute
	defaultReapInterval      = 30 * time.Second
	// warmCapMinIdle keeps the warm-session cap from ending an agent the
	// host used a moment ago.
	warmCapMinIdle    = 2 * time.Minute
	maxParkedSessions = 64
	peerCloseGrace    = 1200 * time.Millisecond
	mcpCoalesceWindow = 20 * time.Millisecond
)

// DriverConfig configures the Antigravity pure ACP APIDriver.
type DriverConfig struct {
	// BinaryPath overrides `agy` binary discovery when non-empty.
	BinaryPath string
	// Args overrides the initial CLI subcommand arguments (defaults to []string{"acp"}).
	Args []string
	// ExtraEnv supplies additional environment variables for the agent
	// process. They are applied on top of the cleaned environment, so an
	// AGY_* entry passed here is preserved; third-party API keys are not.
	ExtraEnv []string
	// ProfileDir isolates the agent's profile (auth, settings) when non-empty.
	ProfileDir string
	// Cwd sets the workspace directory passed to `session/new`. When empty
	// the process working directory is used, unless that is the filesystem
	// root (see ResolveCwd).
	Cwd string
	// Mode sets the ACP permission mode ("default", "accept-edits", "auto",
	// "plan"). Empty means "default": the agent asks before edits and
	// commands. "auto" is only ever sent when configured here (or through
	// the x-acp-mode header / PI_ACP_MODE).
	Mode string
	// NativeTools enables `agy`'s built-in tools alongside pi-go's loopback MCP bridge.
	NativeTools bool
	// MCPSchemaBudget overrides DefaultMCPSchemaBudget (13,500 bytes) when > 0.
	MCPSchemaBudget int
	// IdleSessionTTL controls how long idle multi-turn ACP sessions stay warm (default 10m).
	IdleSessionTTL time.Duration
	// MaxWarmSessions caps the idle agent processes kept warm (default 4).
	// A negative value disables the cap.
	MaxWarmSessions int
	// PausedTurnTTL is how long a turn paused on client tool calls waits for
	// the host's results before its agent is ended (default 30m).
	PausedTurnTTL time.Duration
	// CancelGrace is how long a cancelled prompt may take to end before its
	// agent is killed (default 10s).
	CancelGrace time.Duration
	// ReapInterval is the period of the background idle reaper (default 30s).
	ReapInterval time.Duration
	// ClientVersion reports pi-go's version string in `initialize.clientInfo` (default "1.9.2").
	ClientVersion string
	// PermissionHandler optionally decides `session/request_permission` for native `agy` tools.
	// Return the selected `optionId`, or "" to cancel. Without a handler,
	// reads are allowed and write/edit/delete/move/execute are denied unless
	// Mode is explicitly "auto".
	PermissionHandler func(ctx context.Context, req PermissionRequest) (string, error)
	// OnModelsDiscovered is called with the live model catalog whenever a
	// session reports one that differs from the last.
	OnModelsDiscovered func(models []ai.Model)
}

// Driver implements ai.APIDriver for "antigravity-acp" over official `agy acp` stdio JSON-RPC 2.0.
type Driver struct {
	cfg DriverConfig

	mu            sync.Mutex
	sessions      map[string]*acpSession
	all           map[*acpSession]struct{}
	byPendingCall map[string]*acpSession
	parked        map[string]parkedSession
	keyLocks      map[string]chan struct{}
	reapStop      chan struct{}
	closed        bool
	discovered    []ai.Model
	modelHooks    []func([]ai.Model)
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
	if c.MaxWarmSessions == 0 {
		c.MaxWarmSessions = defaultMaxWarmSessions
	}
	if c.PausedTurnTTL <= 0 {
		c.PausedTurnTTL = defaultPausedTurnTTL
	}
	if c.CancelGrace <= 0 {
		c.CancelGrace = DefaultCancelGrace
	}
	if c.ReapInterval <= 0 {
		c.ReapInterval = defaultReapInterval
	}
	d := &Driver{
		cfg:           c,
		sessions:      make(map[string]*acpSession),
		all:           make(map[*acpSession]struct{}),
		byPendingCall: make(map[string]*acpSession),
		parked:        make(map[string]parkedSession),
		keyLocks:      make(map[string]chan struct{}),
	}
	if c.OnModelsDiscovered != nil {
		d.modelHooks = append(d.modelHooks, c.OnModelsDiscovered)
	}
	return d
}

// API returns "antigravity-acp".
func (d *Driver) API() string { return DriverName }

// ConfigSnapshot returns a thread-safe copy of the live DriverConfig.
func (d *Driver) ConfigSnapshot() DriverConfig {
	d.mu.Lock()
	defer d.mu.Unlock()
	cp := d.cfg
	if len(cp.Args) > 0 {
		cp.Args = append([]string(nil), cp.Args...)
	}
	if len(cp.ExtraEnv) > 0 {
		cp.ExtraEnv = append([]string(nil), cp.ExtraEnv...)
	}
	return cp
}

// UpdateConfig atomically updates the live driver configuration. Pooled warm
// sessions whose launch fingerprint (binary, args, profileDir, extraEnv,
// nativeTools) no longer matches are automatically evicted and replaced on the
// next turn.
func (d *Driver) UpdateConfig(fn func(*DriverConfig)) {
	if fn == nil {
		return
	}
	d.mu.Lock()
	fn(&d.cfg)
	if strings.TrimSpace(d.cfg.ClientVersion) == "" {
		d.cfg.ClientVersion = "1.9.2"
	}
	if d.cfg.MCPSchemaBudget <= 0 {
		d.cfg.MCPSchemaBudget = DefaultMCPSchemaBudget
	}
	if d.cfg.IdleSessionTTL <= 0 {
		d.cfg.IdleSessionTTL = defaultIdleSessionTTL
	}
	if d.cfg.MaxWarmSessions == 0 {
		d.cfg.MaxWarmSessions = defaultMaxWarmSessions
	}
	if d.cfg.PausedTurnTTL <= 0 {
		d.cfg.PausedTurnTTL = defaultPausedTurnTTL
	}
	if d.cfg.CancelGrace <= 0 {
		d.cfg.CancelGrace = DefaultCancelGrace
	}
	if d.cfg.ReapInterval <= 0 {
		d.cfg.ReapInterval = defaultReapInterval
	}
	d.mu.Unlock()
}

// CloseSession closes and evicts a single pooled ACP session by host sessionID without disturbing sibling sessions.
func (d *Driver) CloseSession(sessionID string) {
	key := strings.TrimSpace(sessionID)
	if key == "" {
		return
	}
	d.mu.Lock()
	sess := d.sessions[key]
	delete(d.parked, key)
	d.mu.Unlock()
	if sess != nil {
		d.evictSession(sess)
	}
}

// Close terminates all active ACP child processes and loopback MCP servers
// managed by d, concurrently, and stops the idle reaper.
func (d *Driver) Close() error {
	d.mu.Lock()
	d.closed = true
	if d.reapStop != nil {
		close(d.reapStop)
		d.reapStop = nil
	}
	list := make([]*acpSession, 0, len(d.all))
	for s := range d.all {
		list = append(list, s)
	}
	d.all = make(map[*acpSession]struct{})
	d.sessions = make(map[string]*acpSession)
	d.byPendingCall = make(map[string]*acpSession)
	d.parked = make(map[string]parkedSession)
	d.mu.Unlock()

	var wg sync.WaitGroup
	for _, s := range list {
		wg.Add(1)
		go func(s *acpSession) {
			defer wg.Done()
			s.close()
		}(s)
	}
	wg.Wait()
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

// OnModelsDiscovered registers fn to receive the live model catalog whenever
// it changes.
func (d *Driver) OnModelsDiscovered(fn func(models []ai.Model)) {
	if fn == nil {
		return
	}
	d.mu.Lock()
	d.modelHooks = append(d.modelHooks, fn)
	d.mu.Unlock()
}

func (d *Driver) publishModels(models []ai.Model) {
	d.mu.Lock()
	if reflect.DeepEqual(d.discovered, models) {
		d.mu.Unlock()
		return
	}
	d.discovered = models
	hooks := append([]func([]ai.Model){}, d.modelHooks...)
	d.mu.Unlock()
	for _, fn := range hooks {
		fn(append([]ai.Model(nil), models...))
	}
}

// noteContextWindow records the context window the agent reported
// (`usage_update.size`) for the session's current model.
func (d *Driver) noteContextWindow(acpModelID string, size int) {
	if size <= 0 || acpModelID == "" {
		return
	}
	base := acpModelID
	if b, _, ok := splitModelTierSuffix(acpModelID); ok && b != "" {
		base = b
	}
	d.mu.Lock()
	updated := append([]ai.Model(nil), d.discovered...)
	d.mu.Unlock()
	changed := false
	for i := range updated {
		if (updated[i].ID == acpModelID || updated[i].ID == base) && updated[i].ContextWindow != size {
			updated[i].ContextWindow = size
			changed = true
		}
	}
	if changed {
		d.publishModels(updated)
	}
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

// ProviderWithModels returns the "antigravity" provider with a live model
// catalog (Driver.DiscoveredModels) folded into the built-in one.
func ProviderWithModels(discovered []ai.Model, opts ...AuthOptions) ai.Provider {
	p := Provider(opts...)
	p.Models = MergeDiscoveredModels(p.Models, discovered)
	return p
}

// Register installs the Antigravity pure ACP driver and built-in "antigravity" provider into r.
// Models a session discovers later are folded into the registered provider, and HasAuth
// tracks live UpdateConfig changes (BinaryPath, ProfileDir, ExtraEnv).
func Register(r *ai.Registry, cfg ...DriverConfig) *Driver {
	drv := New(cfg...)
	r.RegisterAPIDriver(drv)
	hasAuth := func(env map[string]string) bool {
		snap := drv.ConfigSnapshot()
		ao := AuthOptions{
			BinaryPath: snap.BinaryPath,
			ProfileDir: snap.ProfileDir,
			ExtraEnv:   snap.ExtraEnv,
			Env:        env,
		}
		st := ProbeSignIn(ao)
		return st.BinaryFound && st.SignedIn
	}
	prov := Provider()
	prov.HasAuth = hasAuth
	r.RegisterProvider(prov)
	drv.OnModelsDiscovered(func(models []ai.Model) {
		p, ok := r.Provider(ProviderID)
		if !ok || p == nil || p.API != DriverName {
			return
		}
		p.Models = MergeDiscoveredModels(p.Models, models)
		if p.HasAuth == nil {
			p.HasAuth = hasAuth
		}
		r.RegisterProvider(*p)
	})
	return drv
}

// snapshotMessage copies a message cheaply for a stream event: the block
// slice is copied (blocks share their immutable strings), not the text.
func snapshotMessage(m *ai.Message) ai.Message {
	cp := *m
	if m.Content != nil {
		cp.Content = append(make([]ai.ContentBlock, 0, len(m.Content)), m.Content...)
	}
	if m.Usage != nil {
		u := *m.Usage
		cp.Usage = &u
	}
	return cp
}

// Stream runs one assistant turn (or the continuation of a turn paused on
// client tool calls) against the ACP session pooled for opts.SessionID.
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
			output.ErrorMessage = RedactSecrets(err.Error())
			final := output.Clone()
			stream.Push(ai.AssistantMessageEvent{
				Type:   ai.AssistantEventError,
				Reason: output.StopReason,
				Error:  &final,
			})
			stream.End(&final)
		}

		var acq *acquired
		var turn *acpTurn
		for attempt := 0; ; attempt++ {
			var err error
			acq, err = d.acquire(ctx, model, normalized, opts)
			if err != nil {
				failStream(err)
				return
			}
			sess := acq.sess
			if acq.resume != nil {
				turn = acq.resume
				d.deliverToolResults(turn, acq.trailing)
				break
			}
			if err = d.syncSessionConfig(ctx, sess, model, opts, acq.settings); err != nil {
				// A resumed upstream session that will not take the
				// requested configuration is replaced by a fresh one, once.
				retry := acq.resumedParked && attempt == 0 && ctx.Err() == nil
				if retry || sess.ephemeral || !sess.isAlive() {
					d.evictSession(sess)
				} else {
					sess.release()
				}
				if retry {
					continue
				}
				failStream(err)
				return
			}
			turn, err = d.startPromptTurn(sess, acq)
			if err != nil {
				d.evictSession(sess)
				failStream(err)
				return
			}
			break
		}

		startSnap := snapshotMessage(&output)
		stream.Push(ai.AssistantMessageEvent{
			Type:    ai.AssistantEventStart,
			Partial: &startSnap,
		})
		d.consumeTurnStream(ctx, acq, turn, model, &output, stream, failStream)
	}()

	return stream
}

type launchSettings struct {
	binPath     string
	cwd         string
	profileDir  string
	mode        string
	nativeTools bool
}

func (d *Driver) resolveEffectiveSettings(cfg DriverConfig, model ai.Model, opts ai.StreamOptions) (launchSettings, error) {
	var s launchSettings
	explicitBin := cfg.BinaryPath
	if v := headerOrEnv("x-acp-binary", "PI_AGY_BINARY", opts, model); v != "" && explicitBin == "" {
		explicitBin = v
	}
	binPath, err := DiscoverBinary(explicitBin, opts.Env)
	if err != nil {
		return s, err
	}
	s.binPath = binPath

	cwd := strings.TrimSpace(cfg.Cwd)
	if v := headerOrEnv("x-acp-cwd", "PI_ACP_CWD", opts, model); v != "" {
		cwd = v
	}
	if s.cwd, err = ResolveCwd(cwd); err != nil {
		return s, err
	}

	s.profileDir = strings.TrimSpace(cfg.ProfileDir)
	if v := headerOrEnv("x-acp-profile-dir", "PI_ACP_PROFILE_DIR", opts, model); v != "" && s.profileDir == "" {
		s.profileDir = v
	}

	// "auto" is never a default: it is used only when the configuration,
	// the request header or the environment names it.
	s.mode = strings.TrimSpace(cfg.Mode)
	if v := headerOrEnv("x-acp-mode", "PI_ACP_MODE", opts, model); v != "" {
		s.mode = v
	}
	if s.mode == "" {
		s.mode = DefaultMode
	}

	s.nativeTools = cfg.NativeTools
	if v := strings.ToLower(headerOrEnv("x-acp-native-tools", "PI_ACP_NATIVE_TOOLS", opts, model)); v == "true" || v == "1" {
		s.nativeTools = true
	} else if v == "false" || v == "0" {
		s.nativeTools = false
	}
	return s, nil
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

func systemPromptOf(messages []ai.Message) string {
	sys := ""
	for _, m := range messages {
		if m.Role == ai.RoleSystem {
			sys = ai.GetSystemMessageText(m)
		}
	}
	return strings.TrimSpace(sys)
}

// acquired is a session claimed for one Stream call.
type acquired struct {
	sess *acpSession
	// resume is the paused turn this call continues (nil: start a prompt).
	resume *acpTurn
	// resumedParked is set when the session was reopened from a parked
	// upstream session id (session/resume or session/load).
	resumedParked bool
	settings      launchSettings
	trailing      map[string]ai.Message
	nonSys        []ai.Message
	digests       []string
	sysPrompt     string
}

func launchArgsFor(baseArgs []string, profileDir string) []string {
	args := append([]string(nil), baseArgs...)
	if len(args) == 0 {
		args = []string{"acp"}
	}
	return append(args, BuildProfileArgs(profileDir)...)
}

// acquire claims the pooled session for this request, or opens one. A pooled
// session is reused only when it was launched the same way (LaunchFingerprint)
// and the transcript still starts with exactly what it has consumed.
func (d *Driver) acquire(ctx context.Context, model ai.Model, normalized ai.TranscriptContext, opts ai.StreamOptions) (*acquired, error) {
	d.mu.Lock()
	closed := d.closed
	d.mu.Unlock()
	if closed {
		return nil, errors.New("ACP driver is closed")
	}

	cfg := d.ConfigSnapshot()
	settings, err := d.resolveEffectiveSettings(cfg, model, opts)
	if err != nil {
		return nil, err
	}
	decls := ai.GetCurrentTools(normalized.Messages)
	args := launchArgsFor(cfg.Args, settings.profileDir)
	acq := &acquired{
		settings:  settings,
		trailing:  extractTrailingToolResults(normalized.Messages),
		nonSys:    nonSystemMessages(normalized.Messages),
		sysPrompt: systemPromptOf(normalized.Messages),
	}
	acq.digests = messageDigests(acq.nonSys)
	req := reuseRequest{
		fingerprint: LaunchFingerprint(LaunchSpec{
			Cwd:          settings.cwd,
			BinaryPath:   settings.binPath,
			ProfileDir:   settings.profileDir,
			Args:         args,
			ExtraEnv:     cfg.ExtraEnv,
			MCPSignature: mcpLaunchSignature(len(decls) > 0, cfg.MCPSchemaBudget, settings.nativeTools),
		}),
		mode:     settings.mode,
		decls:    decls,
		toolsSig: ToolsSignature(decls),
		digests:  acq.digests,
		trailing: acq.trailing,
	}

	key := strings.TrimSpace(opts.SessionID)
	if key != "" {
		unlock, lockErr := d.lockKey(ctx, key)
		if lockErr != nil {
			return nil, lockErr
		}
		defer unlock()
	}

	for attempt := 0; attempt < 4; attempt++ {
		cand := d.lookupSession(key, acq.trailing)
		if cand == nil {
			break
		}
		state, turn, _ := cand.claim(req)
		switch state {
		case claimResume:
			acq.sess, acq.resume = cand, turn
			return acq, nil
		case claimIdle:
			acq.sess = cand
			return acq, nil
		case claimBusy:
			// Never kill the running turn to make room for this one.
			return nil, ErrSessionBusy
		case claimSettling, claimPausedOther:
			if state == claimPausedOther {
				// The host moved on from a turn paused on tool calls: end
				// that turn before anything else is sent to the agent.
				turn.abort()
				d.dropPendingCalls(turn)
			}
			if !waitTurnSettled(ctx, turn, cfg.CancelGrace) {
				if ctx.Err() != nil {
					return nil, ctx.Err()
				}
				d.evictSession(cand)
			}
		default: // claimStale, claimDead
			d.evictSession(cand)
		}
	}
	if leftover := d.lookupSession(key, nil); leftover != nil {
		d.evictSession(leftover)
	}

	sess, resumed, err := d.openSession(ctx, cfg, key, req, acq, args)
	if err != nil {
		return nil, err
	}
	acq.sess = sess
	acq.resumedParked = resumed
	return acq, nil
}

// openSession spawns `agy acp`, initializes it and opens an upstream
// session: the key's parked one when there is one (session/resume or
// session/load), otherwise a new one. The session is returned owned by the
// caller (streaming).
func (d *Driver) openSession(ctx context.Context, cfg DriverConfig, key string, req reuseRequest, acq *acquired, args []string) (*acpSession, bool, error) {
	settings := acq.settings
	sess := &acpSession{
		driver:         d,
		key:            key,
		ephemeral:      key == "",
		cwd:            settings.cwd,
		profileDir:     settings.profileDir,
		nativeTools:    settings.nativeTools,
		fingerprint:    req.fingerprint,
		supportsImg:    true,
		configuredMode: settings.mode,
		defaultThought: make(map[string]string),
		toolsSig:       req.toolsSig,
		toolNames:      toolNameSet(req.decls),
		streaming:      true,
		createdAt:      time.Now(),
		lastUsed:       time.Now(),
	}
	sess.guard = NewTurnGuard(TurnHooks{
		// The agent kept a cancelled prompt open past the grace window:
		// kill it, so its late output can never reach a later turn.
		OnCancelIgnored: func() { d.evictSession(sess) },
	}, cfg.CancelGrace)

	// pi-go's tools are bridged whenever there are any, with or without the
	// agent's native tools.
	if len(req.decls) > 0 {
		mcpSrv, mErr := StartLoopbackMCPServer(defaultMCPNamespace, req.decls, cfg.MCPSchemaBudget, sess.handleMCPToolCall)
		if mErr != nil {
			return nil, false, mErr
		}
		// A random per-session server name: a tool call is the bridge's
		// only if the agent names it after this unguessable server.
		name, nErr := NewSessionMCPServerName(defaultMCPNamespace)
		if nErr != nil {
			_ = mcpSrv.Close()
			return nil, false, nErr
		}
		mcpSrv.SetServerName(name)
		sess.mcp = mcpSrv
	}

	peer, err := SpawnPeer(PeerConfig{
		Command:        settings.binPath,
		Args:           args,
		Dir:            settings.cwd,
		Env:            BuildChildEnv(os.Environ(), cfg.ExtraEnv, settings.profileDir != "", false),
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

	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		sess.close()
		return nil, false, errors.New("ACP driver is closed")
	}
	d.all[sess] = struct{}{}
	d.mu.Unlock()

	fail := func(prefix string, callErr error, mark int64) (*acpSession, bool, error) {
		enriched := enrichACPError(prefix, callErr, peer.StderrSince(mark))
		d.evictSession(sess)
		return nil, false, enriched
	}

	// Step 1: ACP `initialize`
	mark := peer.StderrMark()
	initCtx, cancelInit := context.WithTimeout(ctx, defaultInitializeTimeout)
	var initReply json.RawMessage
	initErr := peer.Call(initCtx, "initialize", map[string]any{
		"protocolVersion": 1,
		"clientCapabilities": map[string]any{
			"fs":       map[string]any{"readTextFile": false, "writeTextFile": false},
			"terminal": false,
			"session":  map[string]any{"compaction": map[string]any{}},
		},
		"clientInfo": map[string]any{
			"name":    "pi-go",
			"version": cfg.ClientVersion,
		},
	}, &initReply)
	cancelInit()
	if initErr != nil {
		return fail("ACP initialize failed", initErr, mark)
	}
	caps := parseAgentCapabilities(initReply)
	sess.mu.Lock()
	sess.supportsImg = caps.image
	sess.sysAppend = caps.systemPromptAppend
	sess.mu.Unlock()

	sessionParams := func(withMCP bool) map[string]any {
		mcpServers := []any{}
		if withMCP && sess.mcp != nil {
			mcpServers = append(mcpServers, sess.mcp.ACPServerSpec())
		}
		p := map[string]any{
			"cwd":        settings.cwd,
			"mcpServers": mcpServers,
		}
		if caps.systemPromptAppend && acq.sysPrompt != "" {
			p["_meta"] = systemPromptMeta(acq.sysPrompt)
		}
		return p
	}

	// Step 2a: reopen the upstream session the reaper parked for this key.
	var reply SessionNewReply
	resumed := false
	if parked, ok := d.takeParked(key, req.fingerprint, req.digests); ok && (caps.canResume || caps.canLoad) {
		method := "session/load"
		if caps.canResume {
			method = "session/resume"
		}
		params := sessionParams(true)
		params["sessionId"] = parked.acpSessionID
		loadCtx, cancelLoad := context.WithTimeout(ctx, defaultSessionNewTimeout)
		var loadReply SessionNewReply
		loadErr := peer.Call(loadCtx, method, params, &loadReply)
		cancelLoad()
		switch {
		case loadErr == nil:
			resumed = true
			reply = loadReply
			reply.SessionID = parked.acpSessionID
			sess.mu.Lock()
			sess.consumedCount = parked.consumedCount
			sess.consumedHash = parked.consumedHash
			sess.sysInlineHash = parked.sysInlineHash
			sess.mu.Unlock()
		case ctx.Err() != nil || peer.IsClosed():
			return fail("ACP "+method+" failed", loadErr, mark)
		}
		// Any other failure: the upstream session is gone; open a new one.
	}

	// Step 2b: ACP `session/new`
	if !resumed {
		mark = peer.StderrMark()
		newCtx, cancelNew := context.WithTimeout(ctx, defaultSessionNewTimeout)
		newErr := peer.Call(newCtx, "session/new", sessionParams(true), &reply)
		cancelNew()
		// Retry without the HTTP MCP server only when the agent said that
		// this transport is what it cannot do. Any other failure (auth,
		// quota, bad cwd, a crash) is reported as it is, never papered over
		// by a session that silently has no tools.
		if newErr != nil && sess.mcp != nil && ctx.Err() == nil && !peer.IsClosed() && isMCPTransportUnsupported(newErr) {
			_ = sess.mcp.Close()
			sess.mu.Lock()
			sess.mcp = nil
			sess.mcpUnsupported = true
			sess.mu.Unlock()
			mark = peer.StderrMark()
			retryCtx, cancelRetry := context.WithTimeout(ctx, defaultSessionNewTimeout)
			reply = SessionNewReply{}
			newErr = peer.Call(retryCtx, "session/new", sessionParams(false), &reply)
			cancelRetry()
		}
		if newErr != nil {
			return fail("ACP session/new failed", newErr, mark)
		}
		if strings.TrimSpace(reply.SessionID) == "" {
			d.evictSession(sess)
			return nil, false, errors.New("ACP session/new returned an empty sessionId")
		}
	}

	sess.mu.Lock()
	sess.acpSessionID = reply.SessionID
	sess.applySessionReplyLocked(reply)
	sess.mu.Unlock()

	if collapsed := CollapseSessionModels(reply); len(collapsed) > 0 {
		d.publishModels(collapsed)
	}

	if key != "" {
		d.mu.Lock()
		old := d.sessions[key]
		d.sessions[key] = sess
		d.mu.Unlock()
		if old != nil && old != sess {
			go d.evictSession(old)
		}
	}
	d.ensureReaper()
	return sess, resumed, nil
}

// isMCPTransportUnsupported reports whether a `session/new` failure is the
// agent rejecting the HTTP MCP server entry itself. Only a JSON-RPC error
// from the agent counts (not a timeout, a closed pipe or stderr noise), and
// only one that names the MCP server / its transport as what is unsupported.
func isMCPTransportUnsupported(err error) bool {
	var rpcErr *RPCError
	if !errors.As(err, &rpcErr) || rpcErr == nil {
		return false
	}
	low := strings.ToLower(rpcErr.Message + " " + string(rpcErr.Data))
	if isACPAuthMessage(low) {
		return false
	}
	mentionsMCP := strings.Contains(low, "mcp") ||
		strings.Contains(low, "http transport") ||
		strings.Contains(low, "streamable")
	if !mentionsMCP {
		return false
	}
	for _, kw := range []string{
		"unsupported", "not supported", "does not support", "doesn't support",
		"not implemented", "unknown variant", "unknown transport", "unknown type",
		"unrecognized", "invalid type", "capability",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func isACPAuthMessage(low string) bool {
	for _, kw := range []string{
		"not logged in", "not signed in", "authentication required", "auth_required",
		"unauthenticated", "unauthorized", "please sign in", "please log in",
		"login required", "sign in required", "sign in to", "--login",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

// isACPAuthError classifies a failure as "not signed in". It reads the error
// itself and only the stderr written during the failed request, never the
// agent's whole stderr history.
func isACPAuthError(err error, freshStderr string) bool {
	if err == nil {
		return false
	}
	var rpcErr *RPCError
	if errors.As(err, &rpcErr) && rpcErr != nil && rpcErr.Code == -32000 &&
		strings.Contains(strings.ToLower(rpcErr.Message), "auth") {
		return true
	}
	return isACPAuthMessage(strings.ToLower(err.Error())) || isACPAuthMessage(strings.ToLower(freshStderr))
}

// enrichACPError adds the stderr the agent wrote during the failed request
// (already trimmed and redacted) and a sign-in hint for auth failures.
func enrichACPError(prefix string, err error, freshStderr string) error {
	msg := RedactSecrets(err.Error())
	if freshStderr != "" && !strings.Contains(msg, freshStderr) {
		msg = msg + " (" + freshStderr + ")"
	}
	if isACPAuthError(err, freshStderr) {
		return fmt.Errorf("%s: %s — run `pi-go --login antigravity` (or `agy acp --login`) to sign in with Google", prefix, msg)
	}
	return fmt.Errorf("%s: %s", prefix, msg)
}

// syncSessionConfig brings the session's mode, model and thinking level to
// what this request asks for. A switch the agent refuses is an error: the
// turn is not run under a mode, model or effort the host did not ask for.
func (d *Driver) syncSessionConfig(ctx context.Context, sess *acpSession, model ai.Model, opts ai.StreamOptions, settings launchSettings) error {
	snapshot := func() (mode, mdl, thought, defModel, defThought string, cfgOpts []ACPConfigOption, legacy bool, sid string) {
		sess.mu.Lock()
		defer sess.mu.Unlock()
		return sess.currentMode, sess.currentModel, sess.currentThought, sess.defaultModel, sess.defaultThoughtLocked(),
			append([]ACPConfigOption(nil), sess.configOptions...), sess.legacyModes, sess.acpSessionID
	}
	curMode, curModel, _, defModel, _, cfgOpts, legacyModes, acpSID := snapshot()

	// 1. Mode switch (`default` / `accept-edits` / `auto` / `plan`)
	desiredMode := settings.mode
	modeOpt := configOptionByCategory(cfgOpts, "mode")
	modesKnown := modeOpt != nil || legacyModes
	if desiredMode != curMode && (modesKnown || desiredMode != DefaultMode) {
		if modeOpt != nil && len(modeOpt.Options) > 0 && !optionOffers(modeOpt, desiredMode) {
			return fmt.Errorf("Antigravity ACP does not offer permission mode %q (available: %s)", desiredMode, optionValues(modeOpt))
		}
		if err := d.setConfigOption(ctx, sess, acpSID, cfgOpts, "mode", desiredMode); err != nil {
			return fmt.Errorf("Antigravity ACP did not switch to permission mode %q: %w", desiredMode, err)
		}
		sess.mu.Lock()
		sess.currentMode = desiredMode
		sess.mu.Unlock()
	}

	// 2. Model switch. "default" (or no model) goes back to the model the
	// session started with.
	desiredModel := strings.TrimSpace(model.ID)
	if desiredModel == "" || desiredModel == "default" {
		desiredModel = defModel
	}
	if desiredModel != "" && desiredModel != curModel {
		if err := d.setConfigOption(ctx, sess, acpSID, cfgOpts, "model", desiredModel); err != nil {
			return fmt.Errorf("Antigravity ACP did not switch to model %q: %w", desiredModel, err)
		}
		sess.mu.Lock()
		if sess.currentModel == "" || sess.currentModel == curModel {
			sess.currentModel = desiredModel
		}
		sess.mu.Unlock()
	}

	// 3. Thinking / thought_level switch. Off (or unspecified) restores the
	// current model's default level instead of leaving the last turn's.
	_, _, curThought, _, defThought, cfgOpts, _, _ := snapshot()
	tOpt := configOptionByCategory(cfgOpts, "thought_level")
	if tOpt == nil {
		return nil
	}
	target := defThought
	if opts.Reasoning != "" && opts.Reasoning != ai.ThinkingOff {
		target = string(ai.ClampThinkingLevel(model, opts.Reasoning))
		switch target {
		case "minimal":
			target = "low"
		case "max":
			target = "xhigh"
		case "off":
			target = defThought
		}
	}
	if target != "" {
		target = clampToAdvertisedThoughtOption(tOpt, target)
	}
	if target == "" || target == curThought {
		return nil
	}
	if err := d.setConfigOption(ctx, sess, acpSID, cfgOpts, "thought_level", target); err != nil {
		return fmt.Errorf("Antigravity ACP did not switch thinking level to %q: %w", target, err)
	}
	sess.mu.Lock()
	sess.currentThought = target
	sess.mu.Unlock()
	return nil
}

func optionOffers(opt *ACPConfigOption, value string) bool {
	for _, o := range opt.Options {
		if strings.EqualFold(strings.TrimSpace(o.Value), value) {
			return true
		}
	}
	return false
}

func optionValues(opt *ACPConfigOption) string {
	vals := make([]string, 0, len(opt.Options))
	for _, o := range opt.Options {
		vals = append(vals, o.Value)
	}
	return strings.Join(vals, ", ")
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

// setConfigOption sets one session option and returns the agent's error when
// neither `session/set_config_option` nor the legacy method took it.
func (d *Driver) setConfigOption(
	ctx context.Context,
	sess *acpSession,
	acpSID string,
	cfgOpts []ACPConfigOption,
	category, value string,
) error {
	opt := configOptionByCategory(cfgOpts, category)
	configID := category
	if opt != nil && opt.ID != "" {
		configID = opt.ID
	}

	mark := sess.peer.StderrMark()
	reqCtx, cancel := context.WithTimeout(ctx, defaultSetOptionTimeout)
	var reply struct {
		ConfigOptions []ACPConfigOption `json:"configOptions"`
	}
	err := sess.peer.Call(reqCtx, "session/set_config_option", map[string]any{
		"sessionId": acpSID,
		"configId":  configID,
		"value":     value,
	}, &reply)
	cancel()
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
	legacyMethod, legacyKey := "", ""
	switch category {
	case "model":
		if opt == nil {
			legacyMethod, legacyKey = "session/set_model", "modelId"
		}
	case "mode":
		legacyMethod, legacyKey = "session/set_mode", "modeId"
	}
	if legacyMethod != "" && !sess.peer.IsClosed() {
		lCtx, lCancel := context.WithTimeout(ctx, defaultSetOptionTimeout)
		lErr := sess.peer.Call(lCtx, legacyMethod, map[string]any{
			"sessionId": acpSID,
			legacyKey:   value,
		}, nil)
		lCancel()
		if lErr == nil {
			return nil
		}
	}
	return enrichACPError("session/set_config_option", err, sess.peer.StderrSince(mark))
}

// startPromptTurn sends `session/prompt` with everything in the transcript
// the upstream session has not consumed, bounded to the replay budget. The
// session's consumed count and prefix hash do not move here: they are
// committed only when the turn succeeds.
func (d *Driver) startPromptTurn(sess *acpSession, acq *acquired) (*acpTurn, error) {
	turn := newACPTurn()

	sess.mu.Lock()
	if sess.dead || sess.peer == nil || sess.peer.IsClosed() {
		sess.mu.Unlock()
		return nil, errors.New("ACP session is closed")
	}
	consumed := sess.consumedCount
	if consumed > len(acq.nonSys) {
		consumed = len(acq.nonSys)
	}
	sysHash := ""
	if acq.sysPrompt != "" {
		sysHash = shortHash(acq.sysPrompt)
	}
	// Agents that take the system prompt through `_meta` get it there on
	// every turn; for the others it goes inline, whenever it has changed.
	inline := !sess.sysAppend && acq.sysPrompt != "" && sysHash != sess.sysInlineHash
	if inline {
		turn.sysHash = sysHash
	}
	replay := BuildReplayPrompt(acq.nonSys[consumed:], ReplayOptions{
		SystemPrompt:   acq.sysPrompt,
		InlineSystem:   inline,
		SupportsImages: sess.supportsImg,
	})
	params := map[string]any{
		"sessionId": sess.acpSessionID,
		"prompt":    replay.Blocks,
	}
	if sess.sysAppend && acq.sysPrompt != "" {
		params["_meta"] = systemPromptMeta(acq.sysPrompt)
	}
	sess.activeTurn = turn
	sess.lastUsed = time.Now()
	acpSID := sess.acpSessionID
	peer := sess.peer
	guard := sess.guard
	sess.mu.Unlock()

	mark := peer.StderrMark()
	go func() {
		defer close(turn.doneCh)
		defer turn.cancelFn()
		var res struct {
			StopReason string        `json:"stopReason"`
			Usage      *ACPUsageWire `json:"usage"`
		}
		// The prompt is not tied to the caller's context: on a cancel the
		// guard sends session/cancel out of band (ahead of anything queued
		// for the agent's stdin) and the call keeps waiting until the agent
		// ends the turn, so doneCh means the agent has stopped writing.
		_, err := guard.Prompt(turn.cancelCtx, acpSID,
			func(sid string) {
				_ = peer.NotifyUrgent("session/cancel", map[string]any{"sessionId": sid})
			},
			func() (any, error) {
				return nil, peer.Call(context.Background(), "session/prompt", params, &res)
			})
		if err != nil {
			turn.queue.push(acpTurnItem{
				kind: turnItemError,
				err:  enrichACPError("ACP session/prompt failed", err, peer.StderrSince(mark)),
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

// toolResultPayload converts a host tool-result message into an MCP tool
// result: its text, and its images as real image content blocks.
func toolResultPayload(msg ai.Message) MCPToolResult {
	res := MCPToolResult{IsError: msg.IsError}
	var parts []string
	for _, b := range msg.ContentBlocks() {
		switch b.Type {
		case ai.ContentText:
			if b.Text != "" {
				parts = append(parts, b.Text)
			}
		case ai.ContentImage:
			if b.Data != "" {
				res.Images = append(res.Images, MCPImageContent{Data: b.Data, MimeType: b.MimeType})
			}
		}
	}
	res.Text = strings.Join(parts, "\n")
	if res.Text == "" && len(res.Images) == 0 {
		res.Text = "(no tool output)"
	}
	return res
}

// deliverToolResults hands the host's tool results to the paused turn's
// waiting MCP calls.
func (d *Driver) deliverToolResults(turn *acpTurn, results map[string]ai.Message) {
	turn.pendingMu.Lock()
	pending := turn.pendingCalls
	turn.pendingCalls = make(map[string]chan MCPToolResult)
	turn.detachedAt = time.Time{}
	turn.pendingMu.Unlock()

	d.mu.Lock()
	for callID := range pending {
		delete(d.byPendingCall, callID)
	}
	d.mu.Unlock()

	for callID, ch := range pending {
		res := MCPToolResult{Text: "Tool call was skipped by host", IsError: true}
		if msg, ok := results[callID]; ok {
			res = toolResultPayload(msg)
		}
		select {
		case ch <- res:
		default:
		}
	}
}

func (d *Driver) consumeTurnStream(
	ctx context.Context,
	acq *acquired,
	turn *acpTurn,
	model ai.Model,
	output *ai.Message,
	stream *ai.EventStream,
	failStream func(error),
) {
	sess := acq.sess
	thinkingIdx := -1
	textIdx := -1
	// The open block's text accumulates in a builder: appending a delta and
	// taking the string are both O(delta), not O(message).
	var thinkingBuf, textBuf strings.Builder

	closeOpenThinking := func() {
		if thinkingIdx >= 0 {
			c := output.Content[thinkingIdx].Thinking
			snap := snapshotMessage(output)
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
			snap := snapshotMessage(output)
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
			thinkingBuf.Reset()
			snap := snapshotMessage(output)
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventThinkingStart,
				ContentIndex: thinkingIdx,
				Partial:      &snap,
			})
		}
		thinkingBuf.WriteString(delta)
		output.Content[thinkingIdx].Thinking = thinkingBuf.String()
		snap := snapshotMessage(output)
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
			textBuf.Reset()
			snap := snapshotMessage(output)
			stream.Push(ai.AssistantMessageEvent{
				Type:         ai.AssistantEventTextStart,
				ContentIndex: textIdx,
				Partial:      &snap,
			})
		}
		textBuf.WriteString(delta)
		output.Content[textIdx].Text = textBuf.String()
		snap := snapshotMessage(output)
		stream.Push(ai.AssistantMessageEvent{
			Type:         ai.AssistantEventTextDelta,
			ContentIndex: textIdx,
			Delta:        delta,
			Partial:      &snap,
		})
	}

	// handleCancel aborts the turn. session/cancel goes out through the turn
	// guard; the turn stays on the session, marked cancelled, until the
	// agent ends it, so nothing it still writes is taken for a later turn
	// (the next turn waits for it, and the guard kills an agent that does
	// not settle within the grace window).
	handleCancel := func() {
		turn.abort()
		d.dropPendingCalls(turn)
		closeOpenThinking()
		closeOpenText()
		if sess.ephemeral || !sess.isAlive() {
			d.evictSession(sess)
		} else {
			sess.release()
		}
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
			var terminal *acpTurnItem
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
						// The turn ended while calls were being gathered.
						held := next
						terminal = &held
						break coalesceLoop
					}
					continue
				}
				select {
				case <-ctx.Done():
					timer.Stop()
					handleCancel()
					return
				case <-turn.queue.notify:
					continue
				case <-timer.C:
					break coalesceLoop
				}
			}
			timer.Stop()

			// Register the calls the agent is still waiting on. A call whose
			// MCP request the agent already cancelled is not surfaced.
			live := calls[:0]
			turn.pendingMu.Lock()
			for _, c := range calls {
				if c.abandoned != nil && c.abandoned.Load() {
					continue
				}
				turn.pendingCalls[c.callID] = c.resCh
				turn.issued[c.callID] = true
				live = append(live, c)
			}
			turn.pendingMu.Unlock()
			if terminal != nil {
				// Put the terminal item back for whoever reads the queue next.
				turn.queue.push(*terminal)
			}
			if len(live) == 0 {
				continue
			}

			closeOpenThinking()
			closeOpenText()

			d.mu.Lock()
			for _, c := range live {
				d.byPendingCall[c.callID] = sess
			}
			d.mu.Unlock()

			for _, c := range live {
				args := c.toolArgs
				if args == nil {
					args = map[string]any{}
				}
				output.Content = append(output.Content, ai.ToolCallBlock(c.callID, c.toolName, args))
				cIdx := len(output.Content) - 1
				startTC := snapshotMessage(output)
				stream.Push(ai.AssistantMessageEvent{
					Type:         ai.AssistantEventToolCallStart,
					ContentIndex: cIdx,
					Partial:      &startTC,
				})
				argsJSON, _ := json.Marshal(args)
				deltaTC := snapshotMessage(output)
				stream.Push(ai.AssistantMessageEvent{
					Type:         ai.AssistantEventToolCallDelta,
					ContentIndex: cIdx,
					Delta:        string(argsJSON),
					Partial:      &deltaTC,
				})
				tcCopy := output.Content[cIdx]
				endTC := snapshotMessage(output)
				stream.Push(ai.AssistantMessageEvent{
					Type:         ai.AssistantEventToolCallEnd,
					ContentIndex: cIdx,
					ToolCall:     &tcCopy,
					Partial:      &endTC,
				})
			}

			output.StopReason = ai.StopToolUse
			output.RawStopReason = "tool_use"
			final := output.Clone()
			// The turn stays open on the session, paused; nothing is
			// committed until the agent ends it.
			sess.release()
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
			u = ApplyContextUsed(u, sess.contextUsedTokens(), model)
			output.Usage = &u
			output.RawStopReason = item.stopReason
			reason, errMessage := MapStopReason(item.stopReason)
			output.StopReason = reason
			if errMessage != "" {
				output.ErrorMessage = errMessage
			}
			final := output.Clone()

			// Commit what the upstream session has now consumed: the whole
			// transcript of this request plus the assistant message the host
			// appends for this turn. A turn that was refused or cancelled
			// commits nothing, so its messages are sent again.
			commit := reason == ai.StopComplete || reason == ai.StopLength
			sess.mu.Lock()
			if sess.activeTurn == turn {
				sess.activeTurn = nil
			}
			if commit {
				digests := append(append(make([]string, 0, len(acq.digests)+1), acq.digests...), messageDigest(final))
				sess.consumedCount = len(digests)
				sess.consumedHash = prefixHash(digests)
				if turn.sysHash != "" {
					sess.sysInlineHash = turn.sysHash
				}
			}
			ephem := sess.ephemeral
			sess.mu.Unlock()

			if ephem {
				d.evictSession(sess)
			} else {
				sess.release()
			}

			if reason == ai.StopError {
				stream.Push(ai.AssistantMessageEvent{
					Type:   ai.AssistantEventError,
					Reason: reason,
					Error:  &final,
				})
			} else {
				stream.Push(ai.AssistantMessageEvent{
					Type:    ai.AssistantEventDone,
					Reason:  reason,
					Message: &final,
				})
			}
			stream.End(&final)
			return

		case turnItemError:
			closeOpenThinking()
			closeOpenText()
			d.dropPendingCalls(turn)
			sess.mu.Lock()
			if sess.activeTurn == turn {
				sess.activeTurn = nil
			}
			peerDead := sess.peer == nil || sess.peer.IsClosed()
			ephem := sess.ephemeral
			sess.mu.Unlock()
			if peerDead || ephem {
				d.evictSession(sess)
			} else {
				sess.release()
			}
			failStream(item.err)
			return
		}
	}
}

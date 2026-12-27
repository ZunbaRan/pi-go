// Throwaway ACP model and per-model effort discovery (adapted from Alma's
// server-go/internal/acphost/g442_discover.go, MIT License, Copyright (c) 2025-2026 yetone).

package acp

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"time"

	"pi-go/pkg/ai"
)

const (
	maxDiscoverModelProbes    = 32
	discoverModelProbeTimeout = 5 * time.Second
)

// DiscoverOptions configures a throwaway `agy acp` `session/new` probe that
// inspects the real models and per-model `thought_level` capabilities unlocked
// by the signed-in Google account.
type DiscoverOptions struct {
	BinaryPath    string
	Args          []string
	ProfileDir    string
	Cwd           string
	Env           map[string]string
	ExtraEnv      []string
	ClientVersion string
	// ProbeModelCaps switches across `model` configOptions on the throwaway
	// session (up to 32 models within a 5s budget) so every model's exact
	// `thought_level` options are known upfront. Defaults to true when nil.
	ProbeModelCaps *bool
}

// DiscoverModels spawns a short-lived `agy acp` child process, runs `initialize`
// and `session/new` (with empty `mcpServers`), optionally probes each advertised
// model's `thought_level` options via `session/set_config_option`, and reaps the
// child process tree before returning.
func DiscoverModels(ctx context.Context, opts ...DiscoverOptions) ([]ai.Model, error) {
	var o DiscoverOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	binPath, err := DiscoverBinary(o.BinaryPath, o.Env)
	if err != nil {
		return nil, err
	}
	cwd, cwdErr := ResolveCwd(o.Cwd)
	if cwdErr != nil || strings.TrimSpace(cwd) == "" {
		cwd = os.TempDir()
	}
	clientVer := strings.TrimSpace(o.ClientVersion)
	if clientVer == "" {
		clientVer = "1.9.2"
	}
	args := launchArgsFor(o.Args, o.ProfileDir)
	envSlice := BuildChildEnv(os.Environ(), o.ExtraEnv, strings.TrimSpace(o.ProfileDir) != "", false)

	peer, err := SpawnPeer(PeerConfig{
		Command: binPath,
		Args:    args,
		Dir:     cwd,
		Env:     envSlice,
	})
	if err != nil {
		return nil, err
	}
	defer func() { _ = peer.Close(peerCloseGrace) }()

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
			"version": clientVer,
		},
	}, &initReply)
	cancelInit()
	if initErr != nil {
		return nil, enrichACPError("ACP discovery initialize failed", initErr, peer.StderrSince(mark))
	}

	mark = peer.StderrMark()
	newCtx, cancelNew := context.WithTimeout(ctx, defaultSessionNewTimeout)
	var reply SessionNewReply
	newErr := peer.Call(newCtx, "session/new", map[string]any{
		"cwd":        cwd,
		"mcpServers": []any{},
	}, &reply)
	cancelNew()
	if newErr != nil {
		return nil, enrichACPError("ACP discovery session/new failed", newErr, peer.StderrSince(mark))
	}

	probeCaps := o.ProbeModelCaps == nil || *o.ProbeModelCaps
	var probed map[string][]string
	if probeCaps {
		probed = probeDiscoveredModelTiers(ctx, peer, reply)
	}
	models := CollapseSessionModelsWithTiers(reply, probed)
	if len(models) == 0 {
		return BuiltinModels(), nil
	}
	return models, nil
}

// DiscoverModels runs a throwaway `session/new` discovery using the driver's
// current configuration and publishes any discovered models to registered hooks.
func (d *Driver) DiscoverModels(ctx context.Context) ([]ai.Model, error) {
	cfg := d.ConfigSnapshot()
	models, err := DiscoverModels(ctx, DiscoverOptions{
		BinaryPath:    cfg.BinaryPath,
		Args:          cfg.Args,
		ProfileDir:    cfg.ProfileDir,
		Cwd:           cfg.Cwd,
		ExtraEnv:      cfg.ExtraEnv,
		ClientVersion: cfg.ClientVersion,
	})
	if err != nil {
		return nil, err
	}
	if len(models) > 0 {
		d.publishModels(models)
	}
	return models, nil
}

func probeDiscoveredModelTiers(ctx context.Context, peer *Peer, reply SessionNewReply) map[string][]string {
	modelOpt := configOptionByCategory(reply.ConfigOptions, "model")
	if modelOpt == nil || len(modelOpt.Options) == 0 {
		return nil
	}
	sid := strings.TrimSpace(reply.SessionID)
	configID := strings.TrimSpace(modelOpt.ID)
	if configID == "" {
		configID = "model"
	}

	extractTiers := func(opts []ACPConfigOption) []string {
		tOpt := configOptionByCategory(opts, "thought_level")
		if tOpt == nil {
			return nil
		}
		var tiers []string
		for _, ch := range tOpt.Options {
			if v := strings.ToLower(strings.TrimSpace(ch.Value)); v != "" {
				tiers = appendUniqueStr(tiers, v)
			}
		}
		return tiers
	}

	out := make(map[string][]string, len(modelOpt.Options))
	cur := modelOpt.CurrentString()
	if cur != "" {
		out[cur] = extractTiers(reply.ConfigOptions)
	}
	if len(modelOpt.Options) <= 1 || sid == "" || peer == nil {
		return out
	}

	pctx, cancel := context.WithTimeout(ctx, discoverModelProbeTimeout)
	defer cancel()
	seen := map[string]bool{cur: true}
	probed := 0
	for _, opt := range modelOpt.Options {
		val := strings.TrimSpace(opt.Value)
		if val == "" || seen[val] {
			continue
		}
		seen[val] = true
		if probed >= maxDiscoverModelProbes || pctx.Err() != nil || peer.IsClosed() {
			break
		}
		probed++

		var setReply struct {
			ConfigOptions []ACPConfigOption `json:"configOptions"`
		}
		err := peer.Call(pctx, "session/set_config_option", map[string]any{
			"sessionId": sid,
			"configId":  configID,
			"value":     val,
		}, &setReply)
		if err != nil {
			var rpcErr *RPCError
			if pctx.Err() != nil || (errors.As(err, &rpcErr) && rpcErr != nil && rpcErr.Code == -32601) {
				break
			}
			continue
		}
		if len(setReply.ConfigOptions) > 0 {
			out[val] = extractTiers(setReply.ConfigOptions)
		}
	}
	return out
}

package acp_test

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/acp"
)

func TestDiscoverModelsProbesPerModelThoughtLevels(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX python3 fake agy script")
	}
	dir := t.TempDir()
	script := filepath.Join(dir, "fake-agy")
	body := `#!/usr/bin/env python3
import json, sys

models_opt = {
    "id": "model",
    "category": "model",
    "currentValue": "gemini-4-carbon",
    "options": [
        {"value": "gemini-4-carbon", "name": "Gemini 4 Carbon"},
        {"value": "gemini-4-neon", "name": "Gemini 4 Neon"},
        {"value": "gemini-pro-orchestrator", "name": "Orchestrator (Carbon)"},
    ],
}

tiers_by_model = {
    "gemini-4-carbon": ["low", "medium", "high"],
    "gemini-4-neon": ["low", "medium", "high", "xhigh"],
    "gemini-pro-orchestrator": [],
}

def config_options_for(m):
    opts = [dict(models_opt, currentValue=m)]
    tiers = tiers_by_model.get(m, [])
    if tiers:
        opts.append({
            "id": "thought_level",
            "category": "thought_level",
            "currentValue": tiers[0],
            "options": [{"value": t, "name": t.title()} for t in tiers],
        })
    return opts

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    mid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}
    elif method == "session/new":
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "sessionId": "disc-sess-1",
                "configOptions": config_options_for("gemini-4-carbon"),
            },
        }
    elif method == "session/set_config_option":
        params = req.get("params") or {}
        val = params.get("value", "gemini-4-carbon")
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "configOptions": config_options_for(val),
            },
        }
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "Method not found"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
`
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("write fake-agy: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	models, err := acp.DiscoverModels(ctx, acp.DiscoverOptions{
		BinaryPath: script,
		Cwd:        dir,
	})
	if err != nil {
		t.Fatalf("DiscoverModels failed: %v", err)
	}
	if len(models) != 3 {
		t.Fatalf("got %d models, want 3: %+v", len(models), models)
	}

	byID := map[string]ai.Model{}
	for _, m := range models {
		byID[m.ID] = m
	}

	carbon := byID["gemini-4-carbon"]
	if !carbon.Reasoning {
		t.Fatalf("gemini-4-carbon should support reasoning")
	}
	if carbon.ThinkingLevelMap["xhigh"] != nil {
		t.Fatalf("gemini-4-carbon should not advertise xhigh: %+v", carbon.ThinkingLevelMap)
	}
	if carbon.ThinkingLevelMap["high"] != "high" {
		t.Fatalf("gemini-4-carbon should advertise high: %+v", carbon.ThinkingLevelMap)
	}

	neon := byID["gemini-4-neon"]
	if !neon.Reasoning || neon.ThinkingLevelMap["xhigh"] != "xhigh" {
		t.Fatalf("gemini-4-neon should advertise xhigh from live probe, got Reasoning=%v map=%+v", neon.Reasoning, neon.ThinkingLevelMap)
	}

	orch := byID["gemini-pro-orchestrator"]
	if orch.Reasoning || len(orch.ThinkingLevelMap) != 0 {
		t.Fatalf("gemini-pro-orchestrator should have Reasoning=false after live probe, got Reasoning=%v map=%+v", orch.Reasoning, orch.ThinkingLevelMap)
	}

	// Also verify Driver.UpdateConfig + Driver.DiscoverModels publishes into ai.Registry.
	reg := ai.NewRegistry()
	drv := acp.Register(reg)
	defer drv.Close()
	drv.UpdateConfig(func(c *acp.DriverConfig) {
		c.BinaryPath = script
		c.Cwd = dir
	})
	if _, err := drv.DiscoverModels(ctx); err != nil {
		t.Fatalf("Driver.DiscoverModels failed: %v", err)
	}
	resolved, ok := reg.ResolveModel(acp.ProviderID, "gemini-4-neon")
	if !ok || resolved.ThinkingLevelMap["xhigh"] != "xhigh" {
		t.Fatalf("registry did not receive discovered model caps: ok=%v model=%+v", ok, resolved)
	}
}

func TestLiveLocalAgyDiscover(t *testing.T) {
	if os.Getenv("PI_TEST_LIVE_AGY") != "1" {
		t.Skip("set PI_TEST_LIVE_AGY=1 to probe local agy CLI")
	}
	st := acp.ProbeSignIn(acp.AuthOptions{})
	t.Logf("ProbeSignIn: binaryFound=%v path=%q signedIn=%v source=%q email=%q",
		st.BinaryFound, st.BinaryPath, st.SignedIn, st.Source, st.AccountHint)
	if !st.BinaryFound || !st.SignedIn {
		t.Skip("local agy not installed or not signed in")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	models, err := acp.DiscoverModels(ctx, acp.DiscoverOptions{})
	if err != nil {
		t.Fatalf("live acp.DiscoverModels failed: %v", err)
	}
	for _, m := range models {
		t.Logf("live model: id=%s name=%q reasoning=%v levels=%v", m.ID, m.Name, m.Reasoning, ai.AvailableThinkingLevels(m))
	}
	if len(models) == 0 {
		t.Fatal("expected at least 1 live discovered model")
	}
}

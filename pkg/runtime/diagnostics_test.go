package runtime_test

import (
	"context"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pi-go/pkg/ai"
	"pi-go/pkg/runtime"
	"pi-go/pkg/skills"
)

func TestMissingOptionalConfigFilesProduceNoDiagnostics(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		t.Fatal(err)
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoSkills:       true,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	if diags := rt.Diagnostics(); len(diags) != 0 {
		t.Fatalf("expected 0 diagnostics when optional config files are missing, got: %+v", diags)
	}
}

func TestMalformedConfigFilesProduceDiagnosticsWithoutSecrets(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	projectPiDir := filepath.Join(work, ".pi")
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(projectPiDir, 0o700); err != nil {
		t.Fatal(err)
	}

	globalSettings := filepath.Join(agentDir, "settings.json")
	projectSettings := filepath.Join(projectPiDir, "settings.json")
	authPath := filepath.Join(agentDir, "auth.json")
	modelsPath := filepath.Join(agentDir, "models.json")
	mcpPath := filepath.Join(agentDir, "mcp.json")

	const secretToken = "sk-super-secret-value-never-log-99999"

	if err := os.WriteFile(globalSettings, []byte(`{ invalid global settings`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(projectSettings, []byte(`{ invalid project settings`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(authPath, []byte(`{"openai": {"type": "api_key", "key": "`+secretToken+`" `), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(modelsPath, []byte(`{ invalid models`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mcpPath, []byte(`{ invalid mcp`), 0o600); err != nil {
		t.Fatal(err)
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoSkills:       true,
	})
	if err != nil {
		t.Fatalf("expected non-blocking startup on malformed configs, got error: %v", err)
	}
	defer rt.Close()

	diags := rt.Diagnostics()
	expectedPaths := []string{
		globalSettings,
		projectSettings,
		authPath,
		modelsPath,
		mcpPath,
	}
	for _, wantPath := range expectedPaths {
		found := false
		for _, d := range diags {
			if d.Path == wantPath || strings.Contains(d.Message, wantPath) {
				found = true
				if d.Message == "" {
					t.Errorf("expected non-empty diagnostic message for %s", wantPath)
				}
				break
			}
		}
		if !found {
			t.Errorf("expected diagnostic for %s, got: %+v", wantPath, diags)
		}
	}

	for _, d := range diags {
		if strings.Contains(d.Message, secretToken) || strings.Contains(d.Path, secretToken) {
			t.Errorf("diagnostic leaked secret token from auth.json: %+v", d)
		}
	}
}

func TestConfigReadErrorsProduceDiagnostics(t *testing.T) {
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		t.Fatal(err)
	}

	// Create directories where files are expected to force non-ErrNotExist read errors.
	settingsDir := filepath.Join(agentDir, "settings.json")
	mcpDir := filepath.Join(agentDir, "mcp.json")
	if err := os.MkdirAll(settingsDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(mcpDir, 0o700); err != nil {
		t.Fatal(err)
	}

	_, settingsDiags := runtime.LoadUserSettings(agentDir, work)
	if len(settingsDiags) != 1 || settingsDiags[0].Path != settingsDir {
		t.Fatalf("expected 1 read error diagnostic for %s, got: %+v", settingsDir, settingsDiags)
	}

	rt, err := runtime.New(context.Background(), runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoSkills:       true,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	diags := rt.Diagnostics()
	hasPath := func(p string) bool {
		for _, d := range diags {
			if d.Path == p || strings.Contains(d.Message, p) {
				return true
			}
		}
		return false
	}
	if !hasPath(settingsDir) {
		t.Errorf("expected read diagnostic for %s, got %+v", settingsDir, diags)
	}
	if !hasPath(mcpDir) {
		t.Errorf("expected read diagnostic for %s, got %+v", mcpDir, diags)
	}
}

func TestMalformedAuthJSONWithPresetRegistryAuthStorage(t *testing.T) {
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		t.Fatal(err)
	}
	authPath := filepath.Join(agentDir, "auth.json")
	if err := os.WriteFile(authPath, []byte(`{ broken auth`), 0o600); err != nil {
		t.Fatal(err)
	}

	reg := runtime.DefaultRegistry()
	reg.SetAuthStorage(ai.NewInMemoryAuthStorage(nil))

	rt, err := runtime.New(context.Background(), runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Registry:       reg,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoSkills:       true,
		NoMCP:          true,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	diags := rt.Diagnostics()
	found := false
	for _, d := range diags {
		if d.Path == authPath {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected auth.json diagnostic from loadAuthJSONIntoEnv, got: %+v", diags)
	}
}

func TestFailingMCPConnectionsAndReloadRefreshDiagnostics(t *testing.T) {
	ctx := context.Background()
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	if err := os.MkdirAll(agentDir, 0o700); err != nil {
		t.Fatal(err)
	}

	// Reserve and immediately close a local TCP port to guarantee an unreachable URL.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	closedAddr := ln.Addr().String()
	_ = ln.Close()

	// Also add a malformed settings.json to verify MCP reload preserves non-MCP diagnostics.
	settingsPath := filepath.Join(agentDir, "settings.json")
	if err := os.WriteFile(settingsPath, []byte(`{ bad settings`), 0o600); err != nil {
		t.Fatal(err)
	}

	mcpPath := filepath.Join(agentDir, "mcp.json")
	mcpCfg := `{
  "mcpServers": {
    "missing-bin": {
      "command": "/nonexistent-pi-go-mcp-binary-xyz",
      "timeout": 2
    },
    "dead-http": {
      "url": "http://` + closedAddr + `/mcp",
      "timeout": 2
    }
  }
}`
	if err := os.WriteFile(mcpPath, []byte(mcpCfg), 0o600); err != nil {
		t.Fatal(err)
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		NoSession:      true,
		Provider:       "deepseek",
		Model:          "deepseek-flash",
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoSkills:       true,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	diags := rt.Diagnostics()
	hasMsg := func(list []skills.Diagnostic, substr string) bool {
		for _, d := range list {
			if strings.Contains(d.Message, substr) || strings.Contains(d.Path, substr) {
				return true
			}
		}
		return false
	}

	if !hasMsg(diags, "missing-bin") {
		t.Errorf("expected diagnostic for failing stdio MCP server 'missing-bin', got: %+v", diags)
	}
	if !hasMsg(diags, "dead-http") {
		t.Errorf("expected diagnostic for unreachable HTTP MCP server 'dead-http', got: %+v", diags)
	}
	if !hasMsg(diags, settingsPath) {
		t.Errorf("expected settings.json diagnostic, got: %+v", diags)
	}

	// Fix mcp.json (no failing servers) and trigger OnMCPServersChange.
	if err := os.WriteFile(mcpPath, []byte(`{"mcpServers": {}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	rt.ExtensionRunner().EmitMCPServersChange()

	refreshed := rt.Diagnostics()
	if hasMsg(refreshed, "missing-bin") || hasMsg(refreshed, "dead-http") {
		t.Errorf("expected stale MCP diagnostics to be cleared after reload, got: %+v", refreshed)
	}
	if !hasMsg(refreshed, settingsPath) {
		t.Errorf("expected non-MCP settings.json diagnostic to remain after MCP reload, got: %+v", refreshed)
	}
}

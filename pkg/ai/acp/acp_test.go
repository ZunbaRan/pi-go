package acp_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/acp"
	"pi-go/pkg/runtime"
)

// TestHelperFakeAgyProcess runs as a child subprocess simulating official `agy acp` and `agy acp --login`
// over real stdio pipes, replaying recorded Antigravity ACP 1.5.9 / 1.5.17 JSON-RPC structures and
// calling pi-go's live loopback Streamable HTTP MCP server.
func TestHelperFakeAgyProcess(t *testing.T) {
	if os.Getenv("PI_GO_FAKE_AGY_HELPER") != "1" {
		return
	}

	// Verify CleanChildEnv scrubbed ambient third-party secrets!
	for _, forbidden := range []string{"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY", "ACP_BACKEND", "AGY_SECRET_OVERRIDE"} {
		if v := os.Getenv(forbidden); v != "" {
			fmt.Fprintf(os.Stderr, "SECURITY VIOLATION: leaked env %s=%s\n", forbidden, v)
			os.Exit(2)
		}
	}
	noProxy := os.Getenv("NO_PROXY")
	if !strings.Contains(noProxy, "127.0.0.1") || !strings.Contains(noProxy, "localhost") {
		fmt.Fprintf(os.Stderr, "SECURITY VIOLATION: NO_PROXY missing loopback: %q\n", noProxy)
		os.Exit(2)
	}

	for _, arg := range os.Args {
		if arg == "--login" {
			// Emit ANSI-colored output containing valid Google/Antigravity URLs plus evil/secret URLs that must be filtered out!
			fmt.Fprintln(os.Stdout, "\x1b[32mPlease sign in via Google:\x1b[0m https://accounts.google.com/o/oauth2/v2/auth?client_id=pub&response_type=code&scope=openid")
			fmt.Fprintln(os.Stdout, "Evil phishing URL that must be blocked: https://evil.example.com/oauth")
			fmt.Fprintln(os.Stdout, "Leaked code URL that must be blocked: https://accounts.google.com/o/oauth2/callback?code=SUPER_SECRET_CODE")
			fmt.Fprintln(os.Stdout, "Sign-in succeeded.")
			os.Exit(0)
		}
	}

	mode := os.Getenv("FAKE_AGY_SCENARIO")
	fixtureBytes, err := os.ReadFile(os.Getenv("FAKE_AGY_FIXTURE_PATH"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed reading fixture: %v\n", err)
		os.Exit(1)
	}
	var fixture struct {
		Initialize   json.RawMessage `json:"initialize"`
		SessionNew   json.RawMessage `json:"sessionNew"`
		PromptResult struct {
			StopReason string          `json:"stopReason"`
			Usage      json.RawMessage `json:"usage"`
		} `json:"promptResult"`
	}
	if err := json.Unmarshal(fixtureBytes, &fixture); err != nil {
		fmt.Fprintf(os.Stderr, "failed parsing fixture: %v\n", err)
		os.Exit(1)
	}

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64*1024), 8*1024*1024)

	writeJSON := func(v any) {
		b, _ := json.Marshal(v)
		os.Stdout.Write(append(b, '\n'))
	}

	var mcpURL, mcpAuth string
	var selectedModel, selectedThought, selectedMode string
	cancelCh := make(chan struct{})
	permApproved := make(chan bool, 1)

	type rpcMsg struct {
		ID     json.RawMessage `json:"id"`
		Method string          `json:"method"`
		Params json.RawMessage `json:"params"`
		Result json.RawMessage `json:"result"`
	}

	for scanner.Scan() {
		var msg rpcMsg
		if json.Unmarshal(scanner.Bytes(), &msg) != nil {
			continue
		}
		// Handle client reply to our server -> client `session/request_permission` request (id: 9001)
		if msg.Method == "" && string(msg.ID) == "9001" {
			var outcome struct {
				Outcome struct {
					Outcome  string `json:"outcome"`
					OptionID string `json:"optionId"`
				} `json:"outcome"`
			}
			_ = json.Unmarshal(msg.Result, &outcome)
			permApproved <- (outcome.Outcome.Outcome == "selected" && outcome.Outcome.OptionID == "allow")
			continue
		}

		switch msg.Method {
		case "initialize":
			writeJSON(map[string]any{
				"jsonrpc": "2.0",
				"id":      msg.ID,
				"result":  fixture.Initialize,
			})

		case "session/new":
			var p struct {
				Cwd        string `json:"cwd"`
				MCPServers []struct {
					Type    string `json:"type"`
					Name    string `json:"name"`
					URL     string `json:"url"`
					Headers []struct {
						Name  string `json:"name"`
						Value string `json:"value"`
					} `json:"headers"`
				} `json:"mcpServers"`
			}
			_ = json.Unmarshal(msg.Params, &p)
			if len(p.MCPServers) > 0 {
				mcpURL = p.MCPServers[0].URL
				for _, h := range p.MCPServers[0].Headers {
					if strings.EqualFold(h.Name, "Authorization") {
						mcpAuth = h.Value
					}
				}
			}
			writeJSON(map[string]any{
				"jsonrpc": "2.0",
				"id":      msg.ID,
				"result":  fixture.SessionNew,
			})

		case "session/set_config_option":
			var p struct {
				SessionID string `json:"sessionId"`
				ConfigID  string `json:"configId"`
				Value     string `json:"value"`
			}
			_ = json.Unmarshal(msg.Params, &p)
			switch p.ConfigID {
			case "model":
				selectedModel = p.Value
			case "thought_level":
				selectedThought = p.Value
			case "mode":
				selectedMode = p.Value
			}
			writeJSON(map[string]any{
				"jsonrpc": "2.0",
				"id":      msg.ID,
				"result": map[string]any{
					"configOptions": []map[string]any{
						{"id": p.ConfigID, "category": p.ConfigID, "currentValue": p.Value},
					},
				},
			})

		case "session/cancel":
			select {
			case <-cancelCh:
			default:
				close(cancelCh)
			}

		case "session/prompt":
			promptID := msg.ID
			go func() {
				if mode == "slow_cancel" {
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"method":  "session/update",
						"params": map[string]any{
							"sessionId": "agy-session-1",
							"update": map[string]any{
								"sessionUpdate": "agent_thought_chunk",
								"content":       map[string]any{"type": "text", "text": "Thinking deeply..."},
							},
						},
					})
					<-cancelCh
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"id":      promptID,
						"result":  map[string]any{"stopReason": "cancelled"},
					})
					return
				}

				// 1. Emit thought chunk
				writeJSON(map[string]any{
					"jsonrpc": "2.0",
					"method":  "session/update",
					"params": map[string]any{
						"sessionId": "agy-session-1",
						"update": map[string]any{
							"sessionUpdate": "agent_thought_chunk",
							"content":       map[string]any{"type": "text", "text": "Inspecting workspace via MCP read tool."},
						},
					},
				})

				toolOutput := "no-mcp"
				if mcpURL != "" {
					// 2. Request permission for `mcp_pi_read` (exact recorded Antigravity ACP 1.5.9 shape)
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"id":      9001,
						"method":  "session/request_permission",
						"params": map[string]any{
							"sessionId": "agy-session-1",
							"toolCall": map[string]any{
								"sessionUpdate": "tool_call",
								"toolCallId":    "call_rec_1",
								"name":          "mcp_pi_read",
								"kind":          "other",
								"status":        "pending",
							},
							"options": []map[string]any{
								{"optionId": "allow", "name": "Allow", "kind": "allow_once"},
								{"optionId": "deny", "name": "Deny", "kind": "reject_once"},
							},
						},
					})
					if !<-permApproved {
						writeJSON(map[string]any{
							"jsonrpc": "2.0",
							"id":      promptID,
							"error":   map[string]any{"code": -32000, "message": "permission denied for mcp_pi_read"},
						})
						return
					}

					// 3. Call pi-go's loopback Streamable HTTP MCP server (`tools/call` -> `read`)
					callBody, _ := json.Marshal(map[string]any{
						"jsonrpc": "2.0",
						"id":      1,
						"method":  "tools/call",
						"params": map[string]any{
							"name":      "read",
							"arguments": map[string]any{"path": "hello.txt"},
						},
					})
					req, _ := http.NewRequest(http.MethodPost, mcpURL, bytes.NewReader(callBody))
					req.Header.Set("Content-Type", "application/json")
					req.Header.Set("Authorization", mcpAuth)
					resp, hErr := http.DefaultClient.Do(req)
					if hErr != nil {
						toolOutput = "http_err:" + hErr.Error()
					} else {
						raw, _ := io.ReadAll(resp.Body)
						resp.Body.Close()
						var mcpRes struct {
							Result struct {
								Content []struct {
									Text string `json:"text"`
								} `json:"content"`
							} `json:"result"`
						}
						_ = json.Unmarshal(raw, &mcpRes)
						if len(mcpRes.Result.Content) > 0 {
							toolOutput = strings.TrimSpace(mcpRes.Result.Content[0].Text)
						}
					}
				}

				// 4. Stream final message chunks & complete with recorded usage
				answer := fmt.Sprintf("Model=%s Thought=%s Mode=%s File=%s", selectedModel, selectedThought, selectedMode, toolOutput)
				writeJSON(map[string]any{
					"jsonrpc": "2.0",
					"method":  "session/update",
					"params": map[string]any{
						"sessionId": "agy-session-1",
						"update": map[string]any{
							"sessionUpdate": "agent_message_chunk",
							"content":       map[string]any{"type": "text", "text": answer},
						},
					},
				})
				writeJSON(map[string]any{
					"jsonrpc": "2.0",
					"id":      promptID,
					"result": map[string]any{
						"stopReason": fixture.PromptResult.StopReason,
						"usage":      fixture.PromptResult.Usage,
					},
				})
			}()
		}
	}
	os.Exit(0)
}

func TestToSComplianceURLSanitizerEnvScrubbingAndLoginDelegation(t *testing.T) {
	// 1. Strict Login URL allowlist & credential leak rejection
	validCases := []string{
		"https://accounts.google.com/o/oauth2/v2/auth?client_id=123&response_type=code&scope=openid",
		"https://antigravity.google/cli/auth?state=abc",
		"http://127.0.0.1:43123/oauth-callback?state=xyz",
		"http://localhost:8910/auth",
	}
	for _, u := range validCases {
		if got, ok := acp.SanitizeLoginURL(u); !ok || got == "" {
			t.Errorf("expected valid login URL %q to pass, got ok=%v", u, ok)
		}
	}

	rejectedCases := []string{
		"https://evil.example.com/o/oauth2/auth",
		"http://accounts.google.com/o/oauth2/auth", // non-HTTPS external
		"http://0.0.0.0:8080/callback",             // wildcard bind address
		"http://169.254.169.254/latest/meta-data",  // cloud metadata link-local
		"http://192.168.1.50:8080/callback",        // LAN IP
		"https://user:pass@accounts.google.com/auth",
		"https://accounts.google.com/callback?code=4/0AeanS0SecretCode",
		"https://accounts.google.com/callback?access_token=ya29.secret",
		"https://accounts.google.com/callback?refresh_token=1//0gSecret",
		"https://antigravity.google/done#access_token=ya29.fragment_secret",
	}
	for _, u := range rejectedCases {
		if got, ok := acp.SanitizeLoginURL(u); ok {
			t.Errorf("SECURITY FAILURE: unsafe URL %q should be rejected, got %q", u, got)
		}
	}

	// 2. Child environment scrubbing & loopback NO_PROXY merging
	dirtyEnv := []string{
		"PATH=/usr/bin:/bin",
		"HOME=/Users/tester",
		"OPENAI_API_KEY=sk-leak",
		"OPENAI_ORG_ID=org-leak",
		"ANTHROPIC_API_KEY=sk-ant-leak",
		"GEMINI_API_KEY=AIza-leak",
		"GOOGLE_API_KEY=AIza-google-leak",
		"DEEPSEEK_API_KEY=sk-ds-leak",
		"ACP_BACKEND=hijack",
		"AGY_INTERNAL_TOKEN=secret",
		"ANTIGRAVITY_OAUTH_TOKEN=secret",
		"NO_PROXY=corp.internal",
	}
	cleaned := acp.CleanChildEnv(dirtyEnv, true)
	joined := strings.Join(cleaned, "\n")
	for _, secret := range []string{"sk-leak", "org-leak", "sk-ant-leak", "AIza-leak", "AIza-google-leak", "sk-ds-leak", "hijack", "AGY_INTERNAL_TOKEN", "ANTIGRAVITY_OAUTH_TOKEN"} {
		if strings.Contains(joined, secret) {
			t.Fatalf("CleanChildEnv leaked %q:\n%s", secret, joined)
		}
	}
	if !strings.Contains(joined, "AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1") {
		t.Fatalf("expected AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 for isolated profile:\n%s", joined)
	}
	if !strings.Contains(joined, "NO_PROXY=corp.internal,127.0.0.1,localhost,::1,[::1]") {
		t.Fatalf("expected merged NO_PROXY loopback exclusions:\n%s", joined)
	}

	// 3. Test `acp.Login` against our fake `agy` subprocess (`agy acp --login`)
	selfBin, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("PI_GO_FAKE_AGY_HELPER", "1")
	t.Setenv("OPENAI_API_KEY", "sk-ambient-must-be-scrubbed")
	t.Setenv("AGY_SECRET_OVERRIDE", "must-be-scrubbed")

	// Wrap selfBin in a tiny shell script that passes `-test.run=TestHelperFakeAgyProcess --`
	wrapperDir := t.TempDir()
	wrapperScript := filepath.Join(wrapperDir, "fake-agy.sh")
	scriptBody := fmt.Sprintf("#!/bin/sh\nexec %q -test.run=^TestHelperFakeAgyProcess$ -- \"$@\"\n", selfBin)
	if err := os.WriteFile(wrapperScript, []byte(scriptBody), 0o755); err != nil {
		t.Fatal(err)
	}

	profileDir := filepath.Join(t.TempDir(), "isolated-profile")
	var surfacedURLs []string
	if err := acp.Login(context.Background(), acp.AuthOptions{
		BinaryPath: wrapperScript,
		ProfileDir: profileDir,
		OnAuthURL: func(u string) {
			surfacedURLs = append(surfacedURLs, u)
		},
	}); err != nil {
		t.Fatalf("acp.Login failed: %v", err)
	}
	if len(surfacedURLs) != 1 || !strings.HasPrefix(surfacedURLs[0], "https://accounts.google.com/o/oauth2/v2/auth") {
		t.Fatalf("expected exactly 1 sanitized Google auth URL, got %v", surfacedURLs)
	}

	// 4. Test non-secret ProbeSignIn on isolated profile
	stBefore := acp.ProbeSignIn(acp.AuthOptions{BinaryPath: wrapperScript, ProfileDir: profileDir})
	if !stBefore.BinaryFound || stBefore.SignedIn {
		t.Fatalf("unexpected pre-signin status: %+v", stBefore)
	}
	tokDir := filepath.Join(profileDir, "antigravity-acp")
	_ = os.MkdirAll(tokDir, 0o700)
	_ = os.WriteFile(filepath.Join(tokDir, "acp_token.json"), []byte(`{"refresh_token":"opaque","id_token_email":"dev@example.com"}`), 0o600)
	stAfter := acp.ProbeSignIn(acp.AuthOptions{BinaryPath: wrapperScript, ProfileDir: profileDir})
	if !stAfter.SignedIn || stAfter.AccountHint != "dev@example.com" {
		t.Fatalf("expected SignedIn with email hint, got %+v", stAfter)
	}
}

func TestRecordedAntigravityFixturesModelCollapseAndLoopbackMCPSchemaPacking(t *testing.T) {
	// 1. Replay DS-Bot's recorded `antigravity-models-1.5.17.json` through CollapseSessionModels
	rawModels1517, err := os.ReadFile(filepath.Join("testdata", "antigravity-models-1.5.17.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fixture1517 struct {
		SessionNew acp.SessionNewReply `json:"sessionNew"`
	}
	if err := json.Unmarshal(rawModels1517, &fixture1517); err != nil {
		t.Fatal(err)
	}
	collapsed := acp.CollapseSessionModels(fixture1517.SessionNew)
	if len(collapsed) != 11 {
		t.Fatalf("expected 11 collapsed base models from 27 variants, got %d: %+v", len(collapsed), collapsed)
	}
	byID := make(map[string]ai.Model, len(collapsed))
	for _, m := range collapsed {
		byID[m.ID] = m
	}
	neon, ok := byID["gemini-4-neon"]
	if !ok || !neon.Reasoning || ai.ClampThinkingLevel(neon, ai.ThinkingXHigh) != ai.ThinkingXHigh {
		t.Fatalf("gemini-4-neon expected xhigh support, got %+v", neon)
	}
	carbon, ok := byID["gemini-4-carbon"]
	if !ok || !carbon.Reasoning || ai.ClampThinkingLevel(carbon, ai.ThinkingXHigh) != ai.ThinkingHigh {
		t.Fatalf("gemini-4-carbon expected xhigh to clamp to high, got %+v", carbon)
	}
	gptOSS, ok := byID["gpt-oss-120b-medium"]
	if !ok || gptOSS.Reasoning {
		t.Fatalf("gpt-oss-120b-medium must remain standalone unsplit model, got %+v", gptOSS)
	}

	// 2. Verify recorded Antigravity ACP 1.5.9 separate cache token accounting (`17436 + 8112 + 137 == 25685`)
	u := acp.ParseACPUsage(&acp.ACPUsageWire{
		InputTokens:      17436,
		OutputTokens:     137,
		CachedReadTokens: 8112,
		TotalTokens:      25685,
	}, carbon)
	if u.Input != 17436 || u.CacheRead != 8112 || u.Output != 137 || u.TotalTokens != 25685 {
		t.Fatalf("Antigravity separate cache usage misparsed: %+v", u)
	}

	// 3. Test 13,500-byte Loopback MCP schema budget packer + DNS-rebinding & Bearer auth guards
	bigDecls := make([]ai.ToolDeclaration, 45)
	for i := range bigDecls {
		bigDecls[i] = ai.ToolDeclaration{
			Name:        fmt.Sprintf("heavy_enterprise_tool_%02d", i),
			Description: strings.Repeat("Detailed enterprise specification and usage documentation. ", 10),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":   map[string]any{"type": "string", "description": strings.Repeat("Long query doc. ", 12)},
					"filters": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				},
			},
		}
	}
	packed := acp.PackMCPTools(bigDecls, "pi", acp.DefaultMCPSchemaBudget)
	if !packed.Proxied {
		t.Fatal("expected 45 heavy tools to trigger proxy packing under 13,500-byte budget")
	}
	rawExposed, _ := json.Marshal(packed.Exposed)
	if len(rawExposed) > acp.DefaultMCPSchemaBudget {
		t.Fatalf("packed tools/list JSON (%d bytes) exceeded %d-byte budget!", len(rawExposed), acp.DefaultMCPSchemaBudget)
	}

	var invokedTool string
	var invokedQuery string
	mcpSrv, err := acp.StartLoopbackMCPServer("pi", bigDecls, acp.DefaultMCPSchemaBudget, func(_ context.Context, name string, args map[string]any) (acp.MCPToolResult, error) {
		invokedTool = name
		invokedQuery, _ = args["query"].(string)
		return acp.MCPToolResult{Text: "proxied-ok"}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mcpSrv.Close()

	// 3a. DNS-rebinding Host check -> 403 Forbidden
	rebindReq, _ := http.NewRequest(http.MethodPost, mcpSrv.URL(), strings.NewReader(`{}`))
	rebindReq.Host = "evil-rebind.attacker.com"
	rebindReq.Header.Set("Authorization", "Bearer "+mcpSrv.Token())
	rebindResp, err := http.DefaultClient.Do(rebindReq)
	if err != nil {
		t.Fatal(err)
	}
	rebindResp.Body.Close()
	if rebindResp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 Forbidden on DNS-rebinding Host header, got %d", rebindResp.StatusCode)
	}

	// 3b. Bad Origin check -> 403 Forbidden
	originReq, _ := http.NewRequest(http.MethodPost, mcpSrv.URL(), strings.NewReader(`{}`))
	originReq.Header.Set("Origin", "https://evil.attacker.com")
	originReq.Header.Set("Authorization", "Bearer "+mcpSrv.Token())
	originResp, err := http.DefaultClient.Do(originReq)
	if err != nil {
		t.Fatal(err)
	}
	originResp.Body.Close()
	if originResp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 Forbidden on external Origin header, got %d", originResp.StatusCode)
	}

	// 3c. Missing Bearer token -> 401 Unauthorized
	unauthReq, _ := http.NewRequest(http.MethodPost, mcpSrv.URL(), strings.NewReader(`{}`))
	unauthResp, err := http.DefaultClient.Do(unauthReq)
	if err != nil {
		t.Fatal(err)
	}
	unauthResp.Body.Close()
	if unauthResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 Unauthorized without Bearer token, got %d", unauthResp.StatusCode)
	}

	// 3d. Invoke overflow tool #44 transparently through `pi_call_tool`!
	proxyPayload := `{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"pi_call_tool","arguments":{"name":"heavy_enterprise_tool_44","arguments":{"query":"alpha"}}}}`
	callReq, _ := http.NewRequest(http.MethodPost, mcpSrv.URL(), strings.NewReader(proxyPayload))
	callReq.Header.Set("Authorization", "Bearer "+mcpSrv.Token())
	callReq.Header.Set("Content-Type", "application/json")
	callResp, err := http.DefaultClient.Do(callReq)
	if err != nil {
		t.Fatal(err)
	}
	callResp.Body.Close()
	if invokedTool != "heavy_enterprise_tool_44" || invokedQuery != "alpha" {
		t.Fatalf("pi_call_tool failed to unwrap: tool=%q query=%q", invokedTool, invokedQuery)
	}
}

func TestAntigravityACPEndToEndSessionRuntimeToolBridgeAndCancellation(t *testing.T) {
	selfBin, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	fixturePath, err := filepath.Abs(filepath.Join("testdata", "antigravity-acp-1.5.9.json"))
	if err != nil {
		t.Fatal(err)
	}

	t.Setenv("PI_GO_FAKE_AGY_HELPER", "1")
	t.Setenv("FAKE_AGY_FIXTURE_PATH", fixturePath)
	t.Setenv("OPENAI_API_KEY", "sk-must-not-leak-into-agy")

	workDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(workDir, "hello.txt"), []byte("ACP_LOOPBACK_BRIDGE_SUCCESS"), 0o600); err != nil {
		t.Fatal(err)
	}

	reg := runtime.DefaultRegistry()
	acpDrv := acp.Register(reg, acp.DriverConfig{
		BinaryPath: selfBin,
		Args:       []string{"-test.run=^TestHelperFakeAgyProcess$", "--", "acp"},
		Cwd:        workDir,
		Mode:       "accept-edits",
	})
	defer acpDrv.Close()

	rt, err := runtime.New(context.Background(), runtime.Options{
		Cwd:            workDir,
		Registry:       reg,
		NoSession:      true,
		NoExtensions:   true,
		NoContextFiles: true,
		Provider:       "antigravity",
		Model:          "gemini-4-argon:high",
	})
	if err != nil {
		t.Fatalf("runtime.New with antigravity provider failed: %v", err)
	}
	defer rt.Close()

	var sawToolExec bool
	unsub := rt.Subscribe(func(ev runtime.SessionEvent) {
		if ev.AgentEvent != nil && ev.AgentEvent.ToolName == "read" {
			sawToolExec = true
		}
	})
	defer unsub()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	if _, err := rt.Prompt(ctx, "Read hello.txt and report", runtime.PromptOptions{}); err != nil {
		t.Fatalf("rt.Prompt failed: %v", err)
	}
	if !sawToolExec {
		t.Fatal("expected pi-go AgentLoop to execute `read` tool via ACP loopback MCP bridge!")
	}

	msgs := rt.Agent().Messages()
	finalAsst := msgs[len(msgs)-1]
	txt := finalAsst.TextContent()
	for _, want := range []string{
		"Model=gemini-4-argon",
		"Thought=high",
		"Mode=accept-edits",
		"ACP_LOOPBACK_BRIDGE_SUCCESS",
	} {
		if !strings.Contains(txt, want) {
			t.Errorf("final assistant answer %q missing %q", txt, want)
		}
	}
	if finalAsst.Usage == nil || finalAsst.Usage.Input != 17436 || finalAsst.Usage.CacheRead != 8112 {
		t.Errorf("expected recorded ACP usage (17436 input, 8112 cacheRead), got %+v", finalAsst.Usage)
	}

	// Verify mid-turn cancellation sends `session/cancel` and returns StopAborted promptly!
	t.Setenv("FAKE_AGY_SCENARIO", "slow_cancel")
	cancelDrv := acp.New(acp.DriverConfig{
		BinaryPath: selfBin,
		Args:       []string{"-test.run=^TestHelperFakeAgyProcess$", "--", "acp"},
		Cwd:        workDir,
	})
	defer cancelDrv.Close()

	m, _ := reg.ResolveModel("antigravity", "gemini-4-carbon")
	abortCtx, triggerAbort := context.WithCancel(context.Background())
	es := cancelDrv.Stream(abortCtx, m, ai.NormalizeContext("", nil, []ai.Message{ai.NewUserTextMessage("Long task")}), ai.StreamOptions{
		SessionID: "cancel-test-sess",
	})
	go func() {
		for ev := range es.Events() {
			if ev.Type == ai.AssistantEventThinkingDelta {
				triggerAbort()
			}
		}
	}()
	abortedMsg := es.Result()
	if abortedMsg.StopReason != ai.StopAborted {
		t.Fatalf("expected StopAborted after session/cancel, got %+v", abortedMsg)
	}
}

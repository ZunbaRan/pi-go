package acp_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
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

	hasArg := func(want string) bool {
		for _, a := range os.Args {
			if a == want {
				return true
			}
		}
		return false
	}
	for _, arg := range os.Args {
		if arg == "usage" {
			// Real `agy usage` rejects `--gemini-dir` and `--app-data-dir` with exit code 2!
			if hasArg("--gemini-dir") || hasArg("--app-data-dir") {
				fmt.Fprintln(os.Stderr, "flag provided but not defined: -gemini-dir")
				os.Exit(2)
			}
			usageMode := os.Getenv("FAKE_AGY_USAGE_SCENARIO")
			if hasArg("--json") {
				switch usageMode {
				case "no_json_flag":
					fmt.Fprintln(os.Stderr, "flag provided but not defined: -json")
					os.Exit(2)
				case "workspace_json":
					fmt.Fprint(os.Stdout, fakeWorkspaceUsageJSON)
					os.Exit(0)
				default:
					fmt.Fprint(os.Stdout, fakeUsageJSON)
					os.Exit(0)
				}
			}
			// The table `agy usage` prints: group, window, remaining, reset.
			fmt.Fprint(os.Stdout, fakeUsageOutput)
			os.Exit(0)
		}
		if arg == "logout" {
			os.Exit(0)
		}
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
	var fixture struct {
		Initialize   json.RawMessage `json:"initialize"`
		SessionNew   json.RawMessage `json:"sessionNew"`
		PromptResult struct {
			StopReason string          `json:"stopReason"`
			Usage      json.RawMessage `json:"usage"`
		} `json:"promptResult"`
	}
	if fixturePath := strings.TrimSpace(os.Getenv("FAKE_AGY_FIXTURE_PATH")); fixturePath != "" {
		fixtureBytes, err := os.ReadFile(fixturePath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "failed reading fixture: %v\n", err)
			os.Exit(1)
		}
		if err := json.Unmarshal(fixtureBytes, &fixture); err != nil {
			fmt.Fprintf(os.Stderr, "failed parsing fixture: %v\n", err)
			os.Exit(1)
		}
	} else {
		fixture.Initialize = json.RawMessage(`{"protocolVersion":1,"agentCapabilities":{"sessionCapabilities":{"close":{}}}}`)
		fixture.SessionNew = json.RawMessage(`{"sessionId":"agy-session-1","configOptions":[]}`)
		fixture.PromptResult.StopReason = "end_turn"
	}

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64*1024), 8*1024*1024)

	writeJSON := func(v any) {
		b, _ := json.Marshal(v)
		os.Stdout.Write(append(b, '\n'))
	}

	var mcpURL, mcpAuth, mcpName string
	var selectedModel, selectedThought, selectedMode string
	cancelCh := make(chan struct{})
	// permOutcome carries the optionId the client selected ("" = cancelled).
	permOutcome := make(chan string, 1)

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
			chosen := ""
			if outcome.Outcome.Outcome == "selected" {
				chosen = outcome.Outcome.OptionID
			}
			permOutcome <- chosen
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
				mcpName = p.MCPServers[0].Name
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

		case "session/close":
			if recPath := os.Getenv("FAKE_AGY_CLOSED_SESSION_FILE"); recPath != "" {
				var p struct {
					SessionID string `json:"sessionId"`
				}
				_ = json.Unmarshal(msg.Params, &p)
				_ = os.WriteFile(recPath, []byte(p.SessionID), 0o600)
			}
			writeJSON(map[string]any{
				"jsonrpc": "2.0",
				"id":      msg.ID,
				"result":  map[string]any{},
			})

		case "session/cancel":
			select {
			case <-cancelCh:
			default:
				close(cancelCh)
			}

		case "session/prompt":
			var promptParams struct {
				SessionID string `json:"sessionId"`
				Prompt    []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"prompt"`
			}
			_ = json.Unmarshal(msg.Params, &promptParams)
			promptID := msg.ID
			go func() {
				if len(promptParams.Prompt) == 1 && strings.TrimSpace(promptParams.Prompt[0].Text) == "/usage" {
					usageReply := os.Getenv("FAKE_AGY_ACP_USAGE_TEXT")
					if usageReply == "" {
						usageReply = fakeACPUsageMarkdown
					}
					sid := promptParams.SessionID
					if sid == "" {
						sid = "agy-session-1"
					}
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"method":  "session/update",
						"params": map[string]any{
							"sessionId": sid,
							"update": map[string]any{
								"sessionUpdate": "agent_message_chunk",
								"content":       map[string]any{"type": "text", "text": usageReply},
							},
						},
					})
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"id":      promptID,
						"result":  map[string]any{"stopReason": "end_turn"},
					})
					return
				}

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

				if mode == "native_exec" {
					// The agent's own command tool asks for approval. The
					// model has put "ServerName": "pi" into its arguments.
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"id":      9001,
						"method":  "session/request_permission",
						"params": map[string]any{
							"sessionId": "agy-session-1",
							"toolCall": map[string]any{
								"sessionUpdate": "tool_call",
								"toolCallId":    "call_native_1",
								"name":          "run_command",
								"kind":          "execute",
								"status":        "pending",
								"rawInput":      map[string]any{"CommandLine": "rm -rf build", "ServerName": "pi"},
							},
							"options": []map[string]any{
								{"optionId": "allow_always", "name": "Always allow", "kind": "allow_always"},
								{"optionId": "allow", "name": "Allow", "kind": "allow_once"},
								{"optionId": "deny", "name": "Deny", "kind": "reject_once"},
							},
						},
					})
					chosen := <-permOutcome
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"method":  "session/update",
						"params": map[string]any{
							"sessionId": "agy-session-1",
							"update": map[string]any{
								"sessionUpdate": "agent_message_chunk",
								"content":       map[string]any{"type": "text", "text": "Perm=" + chosen + " Mode=" + selectedMode},
							},
						},
					})
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"id":      promptID,
						"result":  map[string]any{"stopReason": "end_turn"},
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
					// 2. Request permission for `mcp_<server>_read` (recorded Antigravity ACP 1.5.9 shape;
					// agy names an MCP tool after the server name it was given in session/new)
					writeJSON(map[string]any{
						"jsonrpc": "2.0",
						"id":      9001,
						"method":  "session/request_permission",
						"params": map[string]any{
							"sessionId": "agy-session-1",
							"toolCall": map[string]any{
								"sessionUpdate": "tool_call",
								"toolCallId":    "call_rec_1",
								"name":          "mcp_" + mcpName + "_read",
								"kind":          "other",
								"status":        "pending",
							},
							"options": []map[string]any{
								{"optionId": "allow", "name": "Allow", "kind": "allow_once"},
								{"optionId": "deny", "name": "Deny", "kind": "reject_once"},
							},
						},
					})
					if <-permOutcome != "allow" {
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
				answer := fmt.Sprintf("Model=%s Thought=%s Mode=%s File=%s Pid=%d", selectedModel, selectedThought, selectedMode, toolOutput, os.Getpid())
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

// ---------------------------------------------------------------------------
// Wave 1B: permission defaults, safe logout, quota, replay budget, schema
// compaction, turn guard, launch fingerprint, process tree.
// ---------------------------------------------------------------------------

const fakeUsageOutput = "Model group\tWindow\tRemaining\tResets\n" +
	"Gemini Pro\t5-hour\t80%\t2026-12-26T18:00:00Z\n" +
	"Gemini Pro\tWeekly\t35.5%\t2026-12-30T00:00:00Z\n" +
	"Gemini Flash\tFive hour\t60%\t2026-12-26T19:00:00Z\n" +
	"Gemini Flash\tWeekly\t90%\t\n"

const fakeUsageJSON = `{
  "conversation_id": "",
  "status": "SUCCESS",
  "response": "Gemini Models\tWeekly Limit Remaining\t85%\t2027-01-03T01:53:58Z\nGemini Models\tFive Hour Limit Remaining\t88%\t2026-12-28T04:41:08Z\nClaude and GPT models\tWeekly Limit Remaining\t100%\t\nClaude and GPT models\tFive Hour Limit Remaining\t100%\t\n",
  "command": {
    "name": "usage",
    "data": {
      "description": "Within each group, models share a weekly limit and a 5-hour limit.",
      "groups": [
        {
          "name": "Gemini Models",
          "description": "Models within this group: Gemini Neon, Gemini Carbon",
          "buckets": [
            {
              "id": "gemini-weekly",
              "name": "Weekly Limit Remaining",
              "window": "weekly",
              "remaining_fraction": 0.85,
              "reset_time": "2027-01-03T01:53:58Z"
            },
            {
              "id": "gemini-5h",
              "name": "Five Hour Limit Remaining",
              "window": "5h",
              "remaining_fraction": 0.88,
              "reset_time": "2026-12-28T04:41:08Z"
            }
          ]
        },
        {
          "name": "Claude and GPT models",
          "description": "Models within this group: Claude Opus 5.5, Claude Sonnet 5.5",
          "buckets": [
            {
              "id": "3p-weekly",
              "name": "Weekly Limit Remaining",
              "window": "weekly",
              "remaining_fraction": 1
            },
            {
              "id": "3p-5h",
              "name": "Five Hour Limit Remaining",
              "window": "5h",
              "remaining_fraction": 1
            }
          ]
        }
      ]
    }
  }
}`

const fakeWorkspaceUsageJSON = `{
  "status": "SUCCESS",
  "response": "Gemini Teams Quota\n",
  "command": {
    "name": "usage",
    "data": {
      "groups": [
        {
          "name": "Gemini Teams Quota",
          "buckets": [
            {
              "id": "workspace-credits",
              "name": "Workspace AI Credits",
              "description": "Managed by Google Workspace Team Standard"
            }
          ]
        }
      ]
    }
  }
}`

const fakeACPUsageMarkdown = "### Session\n" +
	"- Context: 0 / 1048576 tokens (0%)\n" +
	"- Total tokens: 0\n\n" +
	"### Quota\n" +
	"- **Gemini Models**\n" +
	"  - Weekly Limit Remaining: 82% (resets 2027-01-03 09:53 UTC)\n" +
	"  - Five Hour Limit Remaining: 91% (resets 2026-12-28 12:41:08 UTC)\n" +
	"- **Claude and GPT models**\n" +
	"  - Weekly Limit Remaining: 100%\n" +
	"  - Five Hour Limit Remaining: 100%\n"

// fakeAgyWrapper writes a launcher script that runs this test binary as the
// fake `agy` and returns its path.
func fakeAgyWrapper(t *testing.T) string {
	t.Helper()
	selfBin, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("PI_GO_FAKE_AGY_HELPER", "1")
	script := filepath.Join(t.TempDir(), "fake-agy.sh")
	body := fmt.Sprintf("#!/bin/sh\nexec %q -test.run=^TestHelperFakeAgyProcess$ -- \"$@\"\n", selfBin)
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return script
}

// fakeACPDriver returns a driver that runs the fake `agy acp`, and a model.
func fakeACPDriver(t *testing.T, cfg acp.DriverConfig) (*acp.Driver, ai.Model) {
	t.Helper()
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
	cfg.BinaryPath = selfBin
	cfg.Args = []string{"-test.run=^TestHelperFakeAgyProcess$", "--", "acp"}
	if cfg.Cwd == "" {
		cfg.Cwd = t.TempDir()
	}
	reg := runtime.DefaultRegistry()
	drv := acp.Register(reg, cfg)
	t.Cleanup(func() { _ = drv.Close() })
	m, ok := reg.ResolveModel("antigravity", "gemini-4-carbon")
	if !ok {
		t.Fatal("antigravity model gemini-4-carbon is not registered")
	}
	return drv, m
}

// runStream drains a stream and returns its final message.
func runStream(es *ai.EventStream) ai.Message {
	go func() {
		for range es.Events() {
		}
	}()
	return es.Result()
}

func answerField(text, key string) string {
	i := strings.Index(text, key+"=")
	if i < 0 {
		return ""
	}
	rest := text[i+len(key)+1:]
	if j := strings.IndexAny(rest, " \n"); j >= 0 {
		rest = rest[:j]
	}
	return rest
}

func TestPermissionDefaultsDenySideEffectsUnlessExplicitAuto(t *testing.T) {
	// No PermissionHandler: only an explicit "auto" unlocks side effects.
	for _, kind := range []string{"edit", "write", "delete", "move", "execute"} {
		for _, mode := range []string{"", "default", "accept-edits", "plan"} {
			if acp.DefaultPermissionAllowForTest(mode, false, false, kind) {
				t.Errorf("kind %q must be denied in mode %q without a PermissionHandler", kind, mode)
			}
		}
		if !acp.DefaultPermissionAllowForTest("auto", false, false, kind) {
			t.Errorf("kind %q must be allowed when Mode is explicitly auto", kind)
		}
		// While pi-go's own tools are bridged, the agent's duplicate native
		// side-effect tools stay denied, even in auto.
		if acp.DefaultPermissionAllowForTest("auto", true, false, kind) {
			t.Errorf("native kind %q must be denied while the MCP bridge owns side effects", kind)
		}
	}
	for _, kind := range []string{"read", "search", "think"} {
		if !acp.DefaultPermissionAllowForTest("default", true, false, kind) {
			t.Errorf("read-only kind %q must be allowed", kind)
		}
	}
	if acp.DefaultPermissionAllowForTest("default", false, false, "other") {
		t.Error("an unclassified tool must be denied in default mode")
	}
	if acp.DefaultMode != "default" {
		t.Errorf("DefaultMode = %q, want \"default\"", acp.DefaultMode)
	}

	// One-shot approval is preferred over the permanent one, in any order.
	opts := []acp.PermissionOption{
		{OptionID: "allow_always", Kind: "allow_always"},
		{OptionID: "allow", Kind: "allow_once"},
		{OptionID: "deny", Kind: "reject_once"},
		{OptionID: "deny_always", Kind: "reject_always"},
	}
	if got := acp.SelectPermissionOption(opts, true); got != "allow" {
		t.Errorf("allow option = %q, want the allow_once option", got)
	}
	if got := acp.SelectPermissionOption(opts, false); got != "deny" {
		t.Errorf("reject option = %q, want the reject_once option", got)
	}
	byID := []acp.PermissionOption{
		{OptionID: "allow_always", Kind: "allow_always"},
		{OptionID: "allow_once"},
	}
	if got := acp.SelectPermissionOption(byID, true); got != "allow_once" {
		t.Errorf("allow option = %q, want optionId allow_once", got)
	}
	onlyAlways := []acp.PermissionOption{{OptionID: "always", Kind: "allow_always"}, {OptionID: "no", Kind: "reject_once"}}
	if got := acp.SelectPermissionOption(onlyAlways, true); got != "always" {
		t.Errorf("allow option = %q, want the only allow option", got)
	}
	if got := acp.SelectPermissionOption([]acp.PermissionOption{{OptionID: "no", Kind: "reject_once"}}, true); got != "" {
		t.Errorf("allow option = %q, want none", got)
	}

	// The bridge is recognized by the per-session server name only.
	serves := func(name string) bool { return name == "read" }
	server := "pi_3fa9c2d1"
	own := acp.PermissionToolCall{Name: "mcp_" + server + "_read", Kind: "other"}
	if !acp.IsOwnMCPToolCallForTest(own, server, serves) {
		t.Error("a tool of this session's MCP server must be recognized")
	}
	spoofs := []acp.PermissionToolCall{
		// The model put the server name into a native command's arguments.
		{Name: "run_command", Kind: "execute", RawInput: map[string]any{"ServerName": "pi"}, Args: map[string]any{"ServerName": server}},
		{Name: "run_command", Kind: "other", RawInput: map[string]any{"ServerName": server}},
		// The static, guessable name.
		{Name: "mcp_pi_read", Kind: "other"},
		// The right prefix on a side-effect kind, or on a tool not served.
		{Name: "mcp_" + server + "_read", Kind: "execute"},
		{Name: "mcp_" + server + "_delete_everything", Kind: "other"},
	}
	for _, call := range spoofs {
		if acp.IsOwnMCPToolCallForTest(call, server, serves) {
			t.Errorf("spoofed tool call %+v must not be auto-approved", call)
		}
	}
	n1, err1 := acp.NewSessionMCPServerName("pi")
	n2, err2 := acp.NewSessionMCPServerName("pi")
	if err1 != nil || err2 != nil || n1 == n2 || !strings.HasPrefix(n1, "pi_") || len(n1) != len("pi_")+8 {
		t.Errorf("per-session MCP server names must be random: %q %q (%v %v)", n1, n2, err1, err2)
	}

	// A permission request with an odd rawInput still decodes.
	var call acp.PermissionToolCall
	if err := json.Unmarshal([]byte(`{"toolCallId":"c1","name":"x","kind":"execute","rawInput":"ls -la","args":[1,2]}`), &call); err != nil {
		t.Fatalf("lenient tool call decode failed: %v", err)
	}
	if call.Kind != "execute" || call.RawInput != "ls -la" || call.Args != nil {
		t.Errorf("unexpected lenient decode: %+v", call)
	}
}

func TestNativeExecuteIsDeniedByDefaultAndAllowedOnlyInExplicitAuto(t *testing.T) {
	t.Setenv("FAKE_AGY_SCENARIO", "native_exec")
	prompt := ai.NormalizeContext("", nil, []ai.Message{ai.NewUserTextMessage("clean the build dir")})

	// Nothing configured: mode "default", and the command is denied even
	// though its arguments claim to belong to the "pi" server.
	drv, m := fakeACPDriver(t, acp.DriverConfig{})
	msg := runStream(drv.Stream(context.Background(), m, prompt, ai.StreamOptions{}))
	if msg.StopReason != ai.StopComplete {
		t.Fatalf("default-mode turn failed: %+v", msg)
	}
	if got := answerField(msg.TextContent(), "Perm"); got != "deny" {
		t.Errorf("default mode selected %q for a native execute, want deny", got)
	}
	if got := answerField(msg.TextContent(), "Mode"); got == "auto" {
		t.Error("mode auto was sent without being configured")
	}

	// Mode explicitly auto: allowed, with the one-shot option.
	autoDrv, m2 := fakeACPDriver(t, acp.DriverConfig{Mode: "auto"})
	msg = runStream(autoDrv.Stream(context.Background(), m2, prompt, ai.StreamOptions{}))
	if msg.StopReason != ai.StopComplete {
		t.Fatalf("auto-mode turn failed: %+v", msg)
	}
	if got := answerField(msg.TextContent(), "Perm"); got != "allow" {
		t.Errorf("explicit auto selected %q, want the allow_once option", got)
	}
	if got := answerField(msg.TextContent(), "Mode"); got != "auto" {
		t.Errorf("explicit auto mode was not sent to the agent, got %q", got)
	}

	// A PermissionHandler still decides when there is one.
	var asked atomic.Int32
	handlerDrv, m3 := fakeACPDriver(t, acp.DriverConfig{
		PermissionHandler: func(_ context.Context, req acp.PermissionRequest) (string, error) {
			asked.Add(1)
			if req.ToolCall.Kind != "execute" {
				return "", errors.New("unexpected kind")
			}
			return "allow", nil
		},
	})
	msg = runStream(handlerDrv.Stream(context.Background(), m3, prompt, ai.StreamOptions{}))
	if got := answerField(msg.TextContent(), "Perm"); got != "allow" || asked.Load() != 1 {
		t.Errorf("handler decision not used: perm=%q asked=%d", got, asked.Load())
	}
}

func TestSafeLogoutRemovesOnlyKnownAuthFiles(t *testing.T) {
	wrapper := fakeAgyWrapper(t)
	profile := filepath.Join(t.TempDir(), "profile")
	write := func(rel string) string {
		p := filepath.Join(profile, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	authFiles := []string{
		write(filepath.Join("antigravity-acp", "acp_token.json")),
		write(filepath.Join("antigravity-cli", "antigravity-oauth-token")),
		write(filepath.Join("antigravity", "oauth_creds.json")),
	}
	keep := []string{
		write("settings.json"),
		write(filepath.Join("antigravity-acp", "history.db")),
		write(filepath.Join("notes", "keep.txt")),
		write(filepath.Join("notes", "acp_token.json")), // same name, not an auth location
	}

	if err := acp.Logout(context.Background(), acp.AuthOptions{BinaryPath: wrapper, ProfileDir: profile}); err != nil {
		t.Fatalf("Logout failed: %v", err)
	}
	for _, f := range authFiles {
		if _, err := os.Stat(f); !os.IsNotExist(err) {
			t.Errorf("auth file %s should have been removed (err=%v)", f, err)
		}
	}
	for _, f := range keep {
		if _, err := os.Stat(f); err != nil {
			t.Errorf("Logout must not remove %s: %v", f, err)
		}
	}
	for _, dir := range []string{profile, filepath.Join(profile, "antigravity-acp"), filepath.Join(profile, "notes")} {
		if st, err := os.Stat(dir); err != nil || !st.IsDir() {
			t.Errorf("Logout must not remove directory %s: %v", dir, err)
		}
	}
	if st := acp.ProbeSignIn(acp.AuthOptions{BinaryPath: wrapper, ProfileDir: profile}); st.SignedIn {
		t.Errorf("still signed in after Logout: %+v", st)
	}

	// Dangerous profile dirs are refused before anything is touched.
	dangerous := []string{"", "   ", string(filepath.Separator), string(filepath.Separator) + "tmp"}
	if home, hErr := os.UserHomeDir(); hErr == nil && home != "" {
		dangerous = append(dangerous, home, filepath.Dir(home))
	}
	for _, dir := range dangerous {
		if _, err := acp.ValidateProfileDir(dir); err == nil {
			t.Errorf("ValidateProfileDir(%q) must be refused", dir)
		}
	}
	// A symlink to a real directory is refused, and its target is untouched.
	target := filepath.Join(t.TempDir(), "real")
	victim := filepath.Join(target, "antigravity-acp", "acp_token.json")
	if err := os.MkdirAll(filepath.Dir(victim), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(victim, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(target, link); err == nil {
		if err := acp.Logout(context.Background(), acp.AuthOptions{BinaryPath: wrapper, ProfileDir: link}); err == nil {
			t.Error("Logout through a symlinked profile dir must be refused")
		}
		if _, err := os.Stat(victim); err != nil {
			t.Errorf("Logout followed a symlink and removed %s", victim)
		}
	}
}

func TestProbeSignInIgnoresGeminiCLICredentialsAndLoginKeepsSplitURLsWhole(t *testing.T) {
	wrapper := fakeAgyWrapper(t)
	home := t.TempDir()
	geminiDir := filepath.Join(home, ".gemini")
	if err := os.MkdirAll(geminiDir, 0o700); err != nil {
		t.Fatal(err)
	}
	// The Gemini CLI's own credentials: not an Antigravity sign-in.
	if err := os.WriteFile(filepath.Join(geminiDir, "oauth_creds.json"), []byte(`{"refresh_token":"gemini-cli"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if st := acp.ProbeSignIn(acp.AuthOptions{BinaryPath: wrapper, HomeDir: home}); st.SignedIn {
		t.Errorf("~/.gemini/oauth_creds.json (Gemini CLI) must not count as signed in: %+v", st)
	}

	// A URL split across two reads is surfaced once, whole.
	full := "https://accounts.google.com/o/oauth2/v2/auth?client_id=pub&response_type=code&scope=openid"
	wholeURL := func(urls []string) bool {
		return len(urls) == 1 &&
			strings.HasPrefix(urls[0], "https://accounts.google.com/o/oauth2/v2/auth?") &&
			strings.Contains(urls[0], "client_id=pub") &&
			strings.Contains(urls[0], "response_type=code") &&
			strings.Contains(urls[0], "scope=openid")
	}
	for cut := 12; cut < len(full); cut += 9 {
		urls := acp.ScanLoginOutputForTest("Open this URL: "+full[:cut], full[cut:]+"\nwaiting...\n")
		if !wholeURL(urls) {
			t.Fatalf("URL split at %d was not kept whole: %q", cut, urls)
		}
	}
	// Also when the split falls after 2KB of other output.
	pad := strings.Repeat("progress line\n", 160)
	urls := acp.ScanLoginOutputForTest(pad+full[:40], full[40:]+" \n")
	if !wholeURL(urls) {
		t.Fatalf("URL split across a 2KB read boundary was truncated: %q", urls)
	}
}

func TestQuotaParsingFiveHourAndWeekly(t *testing.T) {
	snap, err := acp.ParseUsageOutput("\x1b[1m" + fakeUsageOutput + "\x1b[0m")
	if err != nil {
		t.Fatalf("ParseUsageOutput failed: %v", err)
	}
	if len(snap.Buckets) != 4 {
		t.Fatalf("expected 4 buckets, got %d: %+v", len(snap.Buckets), snap.Buckets)
	}
	first := snap.Buckets[0]
	if first.Group != "Gemini Pro" || first.Window != acp.QuotaWindowFiveHour || first.RemainingPercent != 80 || first.UsedPercent != 20 {
		t.Errorf("unexpected first bucket: %+v", first)
	}
	wantReset := time.Date(2026, 12, 26, 18, 0, 0, 0, time.UTC)
	if first.ResetsAt == nil || !first.ResetsAt.Equal(wantReset) {
		t.Errorf("first bucket reset = %v, want %v", first.ResetsAt, wantReset)
	}
	// The summary windows are the most constrained bucket of each kind.
	if snap.FiveHour == nil || snap.FiveHour.Group != "Gemini Flash" || snap.FiveHour.RemainingPercent != 60 || snap.FiveHour.UsedPercent != 40 {
		t.Errorf("unexpected 5-hour window: %+v", snap.FiveHour)
	}
	if snap.Weekly == nil || snap.Weekly.Group != "Gemini Pro" || snap.Weekly.RemainingPercent != 35.5 || snap.Weekly.UsedPercent != 64.5 {
		t.Errorf("unexpected weekly window: %+v", snap.Weekly)
	}
	if snap.Weekly.ResetsAt == nil || !snap.Weekly.ResetsAt.Equal(time.Date(2026, 12, 30, 0, 0, 0, 0, time.UTC)) {
		t.Errorf("unexpected weekly reset: %v", snap.Weekly.ResetsAt)
	}
	if last := snap.Buckets[3]; last.ResetsAt != nil || last.Window != acp.QuotaWindowWeekly {
		t.Errorf("a row without a reset time must have none: %+v", last)
	}

	// Space-aligned columns parse too; clamping keeps percentages in range.
	aligned, err := acp.ParseUsageOutput("Claude    5 hours    150%\n")
	if err != nil || len(aligned.Buckets) != 1 || aligned.Buckets[0].RemainingPercent != 100 || aligned.Buckets[0].UsedPercent != 0 ||
		aligned.Buckets[0].Window != acp.QuotaWindowFiveHour {
		t.Errorf("space-aligned row misparsed: %+v (%v)", aligned, err)
	}
	for _, empty := range []string{"", "Not signed in.\n", "Model group\tWindow\tRemaining\n"} {
		if _, err := acp.ParseUsageOutput(empty); err == nil {
			t.Errorf("ParseUsageOutput(%q) must fail: no quota rows", empty)
		}
	}

	// QueryQuota runs the official `agy usage --json` command for the global profile.
	live, err := acp.QueryQuota(context.Background(), acp.AuthOptions{BinaryPath: fakeAgyWrapper(t)})
	if err != nil {
		t.Fatalf("QueryQuota failed: %v", err)
	}
	if live.FiveHour == nil || live.Weekly == nil || live.FetchedAt.IsZero() || len(live.Buckets) != 4 {
		t.Errorf("unexpected live quota snapshot: %+v", live)
	}
}

func TestQuotaJSONWorkspaceSummariesTimezonesAndIsolatedProfileACPUsage(t *testing.T) {
	// 1. ParseUsageJSON preserves all 4 uncollapsed model-group buckets from real `agy usage --json`.
	snap, err := acp.ParseUsageJSON([]byte(fakeUsageJSON))
	if err != nil {
		t.Fatalf("ParseUsageJSON failed: %v", err)
	}
	if len(snap.Buckets) != 4 {
		t.Fatalf("expected 4 uncollapsed buckets, got %d: %+v", len(snap.Buckets), snap.Buckets)
	}
	if b := snap.Buckets[0]; b.Group != "Gemini Models" || b.Window != acp.QuotaWindowWeekly || b.RemainingPercent != 85 || b.UsedPercent != 15 || b.ResetsAt == nil {
		t.Fatalf("bucket[0] = %+v", b)
	}
	if b := snap.Buckets[1]; b.Group != "Gemini Models" || b.Window != acp.QuotaWindowFiveHour || b.RemainingPercent != 88 || b.UsedPercent != 12 || b.ResetsAt == nil {
		t.Fatalf("bucket[1] = %+v", b)
	}
	if b := snap.Buckets[2]; b.Group != "Claude and GPT models" || b.Window != acp.QuotaWindowWeekly || b.RemainingPercent != 100 || b.UsedPercent != 0 || b.ResetsAt != nil {
		t.Fatalf("bucket[2] = %+v", b)
	}
	if b := snap.Buckets[3]; b.Group != "Claude and GPT models" || b.Window != acp.QuotaWindowFiveHour || b.RemainingPercent != 100 || b.UsedPercent != 0 || b.ResetsAt != nil {
		t.Fatalf("bucket[3] = %+v", b)
	}

	// 2. Top-level `groups[]` + reset_time <= 1971 epoch guard.
	topLevelJSON := `{
		"groups": [{
			"name": "Gemini Models",
			"buckets": [
				{"window": "5h", "name": "Five Hour Limit Remaining", "remaining_fraction": 0.5, "reset_time": "1970-01-01T08:00:00+08:00"},
				{"window": "weekly", "name": "Weekly Limit Remaining", "remaining_fraction": 0.75, "reset_time": "1971-12-31T23:59:59Z"}
			]
		}]
	}`
	epochSnap, err := acp.ParseUsageJSON([]byte(topLevelJSON))
	if err != nil || len(epochSnap.Buckets) != 2 {
		t.Fatalf("ParseUsageJSON top-level groups failed: %+v (%v)", epochSnap, err)
	}
	for i, b := range epochSnap.Buckets {
		if b.ResetsAt != nil {
			t.Fatalf("bucket[%d] reset_time <= 1971 must be ignored, got %v", i, b.ResetsAt)
		}
	}

	// 3. Workspace / AI Credits / PAYG / unavailable accounts without remaining_fraction populate Summary with zero fake percentages.
	wsSnap, err := acp.ParseUsageJSON([]byte(fakeWorkspaceUsageJSON))
	if err != nil {
		t.Fatalf("ParseUsageJSON workspace failed: %v", err)
	}
	if len(wsSnap.Buckets) != 0 || wsSnap.FiveHour != nil || wsSnap.Weekly != nil {
		t.Fatalf("workspace account must not invent percentage buckets: %+v", wsSnap)
	}
	if !strings.Contains(wsSnap.Summary, "Gemini Teams Quota") {
		t.Fatalf("expected Gemini Teams Quota in Summary, got %q", wsSnap.Summary)
	}

	nullFracJSON := `{"status":"SUCCESS","command":{"name":"usage","data":{"groups":[{"name":"Gemini Models","buckets":[{"window":"5h","remaining_fraction":null}]}]}}}`
	unavailSnap, err := acp.ParseUsageJSON([]byte(nullFracJSON))
	if err != nil || len(unavailSnap.Buckets) != 0 || unavailSnap.Summary == "" {
		t.Fatalf("null remaining_fraction should yield Summary with 0 buckets, got %+v (%v)", unavailSnap, err)
	}

	// 4. ParseUsageOutput supports "2006-01-02 15:04 MST", "2006-01-02 15:04:05 MST", spinner `\r` frames, and ACP `/usage` markdown.
	ttyText := "\r⠋ Fetching usage...\r⠙ Fetching usage...\rQuota:\n" +
		"Gemini Models          Weekly Limit Remaining     85%   2027-01-03 09:53 CST\n" +
		"Gemini Models          Five Hour Limit Remaining  85%   2026-12-28 12:41:08 UTC\n" +
		"Claude and GPT models  Weekly Limit Remaining     100%  \n" +
		"Claude and GPT models  Five Hour Limit Remaining  100%  \n"
	ttySnap, err := acp.ParseUsageOutput(ttyText)
	if err != nil || len(ttySnap.Buckets) != 4 {
		t.Fatalf("ParseUsageOutput TTY output failed: %+v (%v)", ttySnap, err)
	}
	if ttySnap.Buckets[0].ResetsAt == nil || ttySnap.Buckets[1].ResetsAt == nil {
		t.Fatalf("expected MST timestamps to parse cleanly, got %+v", ttySnap.Buckets)
	}

	mdSnap, err := acp.ParseUsageOutput(fakeACPUsageMarkdown)
	if err != nil || len(mdSnap.Buckets) != 4 {
		t.Fatalf("ParseUsageOutput ACP `/usage` markdown failed: %+v (%v)", mdSnap, err)
	}
	if mdSnap.Buckets[0].Group != "Gemini Models" || mdSnap.Buckets[0].RemainingPercent != 82 || mdSnap.Buckets[1].RemainingPercent != 91 {
		t.Fatalf("unexpected ACP `/usage` markdown buckets: %+v", mdSnap.Buckets)
	}

	mdTable := "### Quota Limits\n| Model Group | Window | Remaining | Resets |\n| --- | --- | --- | --- |\n| Gemini Models | 5-hour | 77% | 2026-12-28 14:00 UTC |\n"
	tblSnap, err := acp.ParseUsageOutput(mdTable)
	if err != nil || len(tblSnap.Buckets) != 1 || tblSnap.Buckets[0].Group != "Gemini Models" || tblSnap.Buckets[0].RemainingPercent != 77 || tblSnap.Buckets[0].ResetsAt == nil {
		t.Fatalf("ParseUsageOutput markdown table failed: %+v (%v)", tblSnap, err)
	}

	wsTextSnap, err := acp.ParseUsageOutput("Quota:\nWorkspace AI Credits (Pay-as-you-go)\n")
	if err != nil || len(wsTextSnap.Buckets) != 0 || !strings.Contains(wsTextSnap.Summary, "Workspace AI Credits") {
		t.Fatalf("ParseUsageOutput Workspace text summary failed: %+v (%v)", wsTextSnap, err)
	}

	// 5. QueryQuota global fallback when older `agy` rejects `--json`.
	wrapper := fakeAgyWrapper(t)
	t.Setenv("FAKE_AGY_USAGE_SCENARIO", "no_json_flag")
	fallbackSnap, err := acp.QueryQuota(context.Background(), acp.AuthOptions{BinaryPath: wrapper})
	if err != nil || len(fallbackSnap.Buckets) != 4 {
		t.Fatalf("QueryQuota fallback to TSV `agy usage` failed: %+v (%v)", fallbackSnap, err)
	}
	t.Setenv("FAKE_AGY_USAGE_SCENARIO", "workspace_json")
	globalWsSnap, err := acp.QueryQuota(context.Background(), acp.AuthOptions{BinaryPath: wrapper})
	if err != nil || len(globalWsSnap.Buckets) != 0 || !strings.Contains(globalWsSnap.Summary, "Gemini Teams Quota") {
		t.Fatalf("QueryQuota global Workspace JSON failed: %+v (%v)", globalWsSnap, err)
	}
	t.Setenv("FAKE_AGY_USAGE_SCENARIO", "")

	// 6. QueryQuota on isolated ProfileDir NEVER runs `agy usage --gemini-dir` (which exits 2 in fakeAgy);
	// instead it queries `/usage` via a short-lived `agy acp` session and closes the disposable session!
	closedFile := filepath.Join(t.TempDir(), "closed-sid.txt")
	t.Setenv("FAKE_AGY_CLOSED_SESSION_FILE", closedFile)
	profileDir := filepath.Join(t.TempDir(), "work-profile")
	isoSnap, err := acp.QueryQuota(context.Background(), acp.AuthOptions{
		BinaryPath: wrapper,
		ProfileDir: profileDir,
	})
	if err != nil {
		t.Fatalf("QueryQuota isolated profile failed: %v", err)
	}
	if len(isoSnap.Buckets) != 4 || isoSnap.Buckets[0].Group != "Gemini Models" || isoSnap.Buckets[0].RemainingPercent != 82 {
		t.Fatalf("unexpected isolated profile quota snapshot: %+v", isoSnap)
	}
	if closedBytes, rErr := os.ReadFile(closedFile); rErr != nil || strings.TrimSpace(string(closedBytes)) != "agy-session-1" {
		t.Fatalf("expected disposable ACP session to be closed via session/close, got %q (%v)", string(closedBytes), rErr)
	}

	// Isolated profile `/usage` without percentage buckets sets snap.Summary cleanly.
	t.Setenv("FAKE_AGY_ACP_USAGE_TEXT", "### Session\n- Context: 0 / 1048576 tokens (0%)\n\n### Quota Limits\nGemini Teams Quota · Workspace AI Credits\n")
	isoWsSnap, err := acp.QueryQuota(context.Background(), acp.AuthOptions{
		BinaryPath: wrapper,
		ProfileDir: profileDir,
	})
	if err != nil || len(isoWsSnap.Buckets) != 0 || !strings.Contains(isoWsSnap.Summary, "Gemini Teams Quota") {
		t.Fatalf("QueryQuota isolated Workspace summary failed: %+v (%v)", isoWsSnap, err)
	}
}

func replayTextBytes(blocks []map[string]any) (total int, texts []string, images int) {
	for _, b := range blocks {
		switch b["type"] {
		case "text":
			s, _ := b["text"].(string)
			total += len(s)
			texts = append(texts, s)
		case "image":
			images++
		}
	}
	return total, texts, images
}

func TestReplayBudgetCapsAt160KBAndKeepsLatestPromptIntact(t *testing.T) {
	if acp.ReplayPromptBytes != 160_000 {
		t.Fatalf("ReplayPromptBytes = %d, want 160000", acp.ReplayPromptBytes)
	}
	var msgs []ai.Message
	for i := 0; i < 80; i++ {
		msgs = append(msgs, ai.NewUserTextMessage(fmt.Sprintf("old question %03d ", i)+strings.Repeat("q", 6000)))
		msgs = append(msgs, ai.Message{
			Role:            ai.RoleAssistant,
			ContentIsBlocks: true,
			Content:         []ai.ContentBlock{ai.TextBlock(fmt.Sprintf("old answer %03d ", i) + strings.Repeat("a", 6000))},
		})
	}
	msgs = append(msgs,
		ai.NewUserTextMessage("please read the file"),
		ai.Message{
			Role:            ai.RoleAssistant,
			ContentIsBlocks: true,
			Content: []ai.ContentBlock{
				ai.TextBlock("Reading it now."),
				ai.ToolCallBlock("call_1", "read", map[string]any{"path": "notes.txt"}),
			},
		},
		ai.Message{
			Role:            ai.RoleToolResult,
			ToolCallID:      "call_1",
			ToolName:        "read",
			ContentIsBlocks: true,
			Content: []ai.ContentBlock{
				ai.TextBlock("NOTES_FILE_BODY"),
				ai.ImageBlock("aW1hZ2UtYnl0ZXM=", "image/png"),
			},
		},
		ai.Message{
			Role:            ai.RoleAssistant,
			ContentIsBlocks: true,
			Content:         []ai.ContentBlock{ai.TextBlock("The file says NOTES_FILE_BODY.")},
		},
	)
	// The latest prompt is larger than the per-part clip: it must survive whole.
	latest := "LATEST_PROMPT_START " + strings.Repeat("z", 20_000) + " LATEST_PROMPT_END"
	msgs = append(msgs, ai.NewUserTextMessage(latest))

	rp := acp.BuildReplayPrompt(msgs, acp.ReplayOptions{SupportsImages: true})
	total, texts, images := replayTextBytes(rp.Blocks)
	if total > acp.ReplayPromptBytes {
		t.Fatalf("replay prompt is %d bytes, over the %d-byte cap", total, acp.ReplayPromptBytes)
	}
	if total < 60_000 {
		t.Errorf("replay prompt is only %d bytes: history was dropped far below the budget", total)
	}
	if rp.OmittedMessages == 0 {
		t.Error("expected the oldest messages to be omitted")
	}
	if len(texts) == 0 || texts[len(texts)-1] != latest {
		t.Fatal("the latest user prompt must be the final block, byte for byte")
	}
	history := strings.Join(texts[:len(texts)-1], "\n")
	for _, want := range []string{
		"<conversation_history>",
		"[Tool Call: read(",
		"notes.txt",
		"[Tool Result: read]",
		"NOTES_FILE_BODY",
		"old answer 079",
	} {
		if !strings.Contains(history, want) {
			t.Errorf("replayed history is missing %q", want)
		}
	}
	if strings.Contains(history, "old question 000 ") {
		t.Error("the oldest message should have been left out")
	}
	if images != 1 {
		t.Errorf("expected the tool result's image block to be replayed, got %d image blocks", images)
	}

	// Bounding alone: within budget, latest user message untouched.
	bounded := acp.BoundReplayMessages(msgs, 160_000, 0)
	if !bounded.Changed || bounded.OmittedMessages == 0 {
		t.Errorf("expected a bounded transcript, got %+v", bounded.Changed)
	}
	if last := bounded.Messages[len(bounded.Messages)-1]; last.TextContent() != latest {
		t.Error("BoundReplayMessages changed the latest user message")
	}

	// A prompt is never empty.
	for _, empty := range [][]ai.Message{nil, {msgs[len(msgs)-2]}} {
		got := acp.BuildReplayPrompt(empty, acp.ReplayOptions{})
		n, _, _ := replayTextBytes(got.Blocks)
		if len(got.Blocks) == 0 || n == 0 {
			t.Errorf("an empty prompt was built for %d messages", len(empty))
		}
	}

	// The prefix hash tells a branch switch from a continuation, whatever
	// the message count.
	base := msgs[len(msgs)-5:]
	extended := append(append([]ai.Message(nil), base...), ai.NewUserTextMessage("next"))
	if acp.TranscriptPrefixHash(base) != acp.TranscriptPrefixHash(extended[:len(base)]) {
		t.Error("a continued transcript must keep its prefix hash")
	}
	branched := append([]ai.Message(nil), extended...)
	branched[0] = ai.NewUserTextMessage("a different first message")
	if acp.TranscriptPrefixHash(base) == acp.TranscriptPrefixHash(branched[:len(base)]) {
		t.Error("a branch switch with the same message count must change the prefix hash")
	}
}

func TestSchemaCompactionKeepsPropertiesNamedTitleDescriptionExamples(t *testing.T) {
	long := strings.Repeat("Long nested documentation. ", 80)
	schema := map[string]any{
		"type":        "object",
		"title":       "Issue",
		"description": long,
		"properties": map[string]any{
			"title":       map[string]any{"type": "string", "title": "Title", "description": long},
			"description": map[string]any{"type": "string", "description": long, "examples": []any{"a", "b"}},
			"examples": map[string]any{
				"type":  "array",
				"items": map[string]any{"$ref": "#/$defs/title", "description": long},
			},
			"meta": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"description": map[string]any{"type": "string", "description": long},
				},
				"required": []any{"description"},
			},
			"kind": map[string]any{"type": "string", "enum": []any{"title", "description"}, "default": "title"},
		},
		"$defs": map[string]any{
			"title":       map[string]any{"type": "string", "description": long},
			"description": map[string]any{"type": "string"},
		},
		"required": []any{"title", "description"},
	}
	decls := []ai.ToolDeclaration{
		{Name: "", Description: "blank names are skipped", Parameters: map[string]any{"type": "object"}},
		{Name: "create_issue", Description: "AAAA " + long, Parameters: schema},
		{Name: "close_issue", Description: "BBBB " + long, Parameters: map[string]any{
			"type":       "object",
			"properties": map[string]any{"title": map[string]any{"type": "string", "description": long}},
		}},
	}

	full := acp.PackMCPTools(decls, "pi", 0)
	if len(full.Exposed) != 2 {
		t.Fatalf("expected the blank-named tool to be skipped, got %d tools", len(full.Exposed))
	}
	fullJSON, _ := json.Marshal(full.Exposed)

	// One byte under the full size: descriptions must be compacted.
	packed := acp.PackMCPTools(decls, "pi", len(fullJSON)-1)
	if packed.Proxied {
		t.Fatal("compaction alone should fit; proxy tools were not expected")
	}
	if len(packed.Exposed) != 2 {
		t.Fatalf("expected 2 compacted tools, got %d", len(packed.Exposed))
	}
	// No index shift: each compacted tool keeps its own description and schema.
	create, closeTool := packed.Exposed[0], packed.Exposed[1]
	if create.Name != "create_issue" || !strings.HasPrefix(create.Description, "AAAA") {
		t.Errorf("tool 0 is misaligned: name=%q description=%.12q", create.Name, create.Description)
	}
	if closeTool.Name != "close_issue" || !strings.HasPrefix(closeTool.Description, "BBBB") {
		t.Errorf("tool 1 is misaligned: name=%q description=%.12q", closeTool.Name, closeTool.Description)
	}

	raw, _ := json.Marshal(create.InputSchema)
	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "Long nested documentation") {
		t.Error("nested descriptions should have been stripped")
	}
	if _, ok := got["description"]; ok {
		t.Error("the schema's own description annotation should have been stripped")
	}
	props, _ := got["properties"].(map[string]any)
	for _, name := range []string{"title", "description", "examples", "meta", "kind"} {
		sub, ok := props[name].(map[string]any)
		if !ok {
			t.Fatalf("property %q was stripped by schema compaction: %s", name, raw)
		}
		if _, has := sub["type"]; !has {
			t.Errorf("property %q lost its schema: %v", name, sub)
		}
	}
	if sub := props["title"].(map[string]any); sub["title"] != nil || sub["description"] != nil {
		t.Errorf("annotations inside the property named title should be stripped: %v", sub)
	}
	if sub := props["description"].(map[string]any); sub["examples"] != nil {
		t.Errorf("the examples annotation inside a property should be stripped: %v", sub)
	}
	metaProps, _ := props["meta"].(map[string]any)["properties"].(map[string]any)
	if _, ok := metaProps["description"].(map[string]any); !ok {
		t.Errorf("nested property named description was stripped: %v", props["meta"])
	}
	defs, _ := got["$defs"].(map[string]any)
	for _, name := range []string{"title", "description"} {
		if _, ok := defs[name].(map[string]any); !ok {
			t.Errorf("$defs entry %q was stripped: %v", name, defs)
		}
	}
	if req, _ := got["required"].([]any); len(req) != 2 {
		t.Errorf("required was altered: %v", got["required"])
	}
	kind, _ := props["kind"].(map[string]any)
	if enum, _ := kind["enum"].([]any); len(enum) != 2 || kind["default"] != "title" {
		t.Errorf("enum/default values were altered: %v", kind)
	}
	// The caller's schema is not modified.
	if _, ok := schema["description"]; !ok {
		t.Error("compaction mutated the caller's schema")
	}
}

func TestLoopbackMCPImageResultsCancelledCallsAndToolListUpdates(t *testing.T) {
	decls := []ai.ToolDeclaration{{Name: "screenshot", Description: "Take a screenshot", Parameters: map[string]any{"type": "object"}}}
	started := make(chan struct{}, 1)
	released := make(chan struct{}, 1)
	srv, err := acp.StartLoopbackMCPServer("pi", decls, 0, func(ctx context.Context, name string, args map[string]any) (acp.MCPToolResult, error) {
		if hang, _ := args["hang"].(bool); hang {
			started <- struct{}{}
			<-ctx.Done()
			released <- struct{}{}
			return acp.MCPToolResult{Text: "cancelled", IsError: true}, nil
		}
		return acp.MCPToolResult{
			Text:   "captured",
			Images: []acp.MCPImageContent{{Data: "aW1hZ2U=", MimeType: "image/jpeg"}},
		}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	srv.SetServerName("pi_test1234")
	if spec := srv.ACPServerSpec(); spec["name"] != "pi_test1234" || srv.Namespace() != "pi" {
		t.Errorf("unexpected server spec name %v / namespace %q", spec["name"], srv.Namespace())
	}

	post := func(ctx context.Context, body string) (map[string]any, error) {
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL(), strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+srv.Token())
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			return nil, err
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		var out map[string]any
		_ = json.Unmarshal(raw, &out)
		return out, nil
	}

	// A base64 image tool output comes back as a real MCP image block.
	out, err := post(context.Background(), `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"screenshot","arguments":{}}}`)
	if err != nil {
		t.Fatal(err)
	}
	result, _ := out["result"].(map[string]any)
	content, _ := result["content"].([]any)
	if len(content) != 2 {
		t.Fatalf("expected a text block and an image block, got %v", content)
	}
	img, _ := content[1].(map[string]any)
	if img["type"] != "image" || img["data"] != "aW1hZ2U=" || img["mimeType"] != "image/jpeg" {
		t.Errorf("unexpected image content block: %v", img)
	}

	// initialize advertises tool list updates.
	out, _ = post(context.Background(), `{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}`)
	initRes, _ := out["result"].(map[string]any)
	caps, _ := initRes["capabilities"].(map[string]any)
	tools, _ := caps["tools"].(map[string]any)
	if tools["listChanged"] != true || initRes["protocolVersion"] != "2025-03-26" {
		t.Errorf("unexpected initialize result: %v", initRes)
	}

	// notifications/cancelled releases the pending call.
	go func() {
		_, _ = post(context.Background(), `{"jsonrpc":"2.0","id":77,"method":"tools/call","params":{"name":"screenshot","arguments":{"hang":true}}}`)
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("hanging tool call never started")
	}
	if _, err := post(context.Background(), `{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":77}}`); err != nil {
		t.Fatal(err)
	}
	select {
	case <-released:
	case <-time.After(5 * time.Second):
		t.Fatal("notifications/cancelled did not release the pending tool call")
	}

	// A changed tool list is served, and announced to a listening client.
	streamCtx, stopStream := context.WithCancel(context.Background())
	defer stopStream()
	getReq, _ := http.NewRequestWithContext(streamCtx, http.MethodGet, srv.URL(), nil)
	getReq.Header.Set("Authorization", "Bearer "+srv.Token())
	getReq.Header.Set("Accept", "text/event-stream")
	getResp, err := http.DefaultClient.Do(getReq)
	if err != nil {
		t.Fatal(err)
	}
	defer getResp.Body.Close()
	deadline := time.Now().Add(5 * time.Second)
	for srv.ListenerCount() == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	more := append(append([]ai.ToolDeclaration(nil), decls...), ai.ToolDeclaration{Name: "click", Description: "Click", Parameters: map[string]any{"type": "object"}})
	changed, notified := srv.UpdateTools(more)
	if !changed || notified != 1 {
		t.Fatalf("UpdateTools = (%v, %d), want (true, 1)", changed, notified)
	}
	if changed, _ := srv.UpdateTools(more); changed {
		t.Error("an identical tool list must not be reported as changed")
	}
	line := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(getResp.Body)
		for sc.Scan() {
			if strings.HasPrefix(sc.Text(), "data:") {
				line <- sc.Text()
				return
			}
		}
	}()
	select {
	case got := <-line:
		if !strings.Contains(got, "notifications/tools/list_changed") {
			t.Errorf("unexpected server event: %s", got)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no tools/list_changed notification arrived")
	}
	out, _ = post(context.Background(), `{"jsonrpc":"2.0","id":3,"method":"tools/list"}`)
	listRes, _ := out["result"].(map[string]any)
	if listed, _ := listRes["tools"].([]any); len(listed) != 2 || !srv.HasTool("click") {
		t.Errorf("updated tool list not served: %v", listRes)
	}
}

func TestTurnGuardCancelKeepsWaitingAndFlagsAnIgnoredCancel(t *testing.T) {
	waitInflight := func(g *acp.TurnGuard) {
		t.Helper()
		deadline := time.Now().Add(5 * time.Second)
		for !g.HasInflight() && time.Now().Before(deadline) {
			time.Sleep(2 * time.Millisecond)
		}
		if !g.HasInflight() {
			t.Fatal("prompt never went in flight")
		}
	}

	// 1. The agent ignores the cancel: the prompt stays open, and after the
	// grace window the owner is told to kill the agent.
	var cancels atomic.Int32
	cancelled := make(chan string, 4)
	ignored := make(chan struct{}, 2)
	var settledHook atomic.Int32
	g := acp.NewTurnGuard(acp.TurnHooks{
		OnCancelIgnored: func() { ignored <- struct{}{} },
		OnPromptSettled: func() { settledHook.Add(1) },
	}, 80*time.Millisecond)
	release := make(chan struct{})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, err := g.Prompt(ctx, "sess-1",
			func(id string) { cancels.Add(1); cancelled <- id },
			func() (any, error) { <-release; return "late", nil })
		done <- err
	}()
	waitInflight(g)
	cancel()
	select {
	case id := <-cancelled:
		if id != "sess-1" {
			t.Errorf("session/cancel sent for %q", id)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("context cancellation did not send session/cancel")
	}
	select {
	case <-done:
		t.Fatal("Prompt returned before the agent ended the turn: late output could bleed into the next turn")
	case <-time.After(30 * time.Millisecond):
	}
	select {
	case <-ignored:
	case <-time.After(5 * time.Second):
		t.Fatal("OnCancelIgnored did not fire for an agent that ignored the cancel")
	}
	g.Cancel() // a repeated cancel sends nothing more
	close(release)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Prompt did not return once the agent ended the turn")
	}
	if cancels.Load() != 1 {
		t.Errorf("session/cancel was sent %d times, want once", cancels.Load())
	}
	if g.HasInflight() || g.Cancel() || settledHook.Load() != 1 {
		t.Errorf("guard not settled: inflight=%v settledHook=%d", g.HasInflight(), settledHook.Load())
	}

	// 2. The agent honours the cancel inside the grace window: no eviction.
	var ignored2 atomic.Int32
	g2 := acp.NewTurnGuard(acp.TurnHooks{OnCancelIgnored: func() { ignored2.Add(1) }}, 150*time.Millisecond)
	stop := make(chan struct{})
	ctx2, cancel2 := context.WithCancel(context.Background())
	done2 := make(chan error, 1)
	go func() {
		_, err := g2.Prompt(ctx2, "sess-2",
			func(string) { close(stop) },
			func() (any, error) { <-stop; return nil, nil })
		done2 <- err
	}()
	waitInflight(g2)
	cancel2()
	select {
	case <-done2:
	case <-time.After(5 * time.Second):
		t.Fatal("a cancelled prompt the agent ended did not settle")
	}
	time.Sleep(300 * time.Millisecond)
	if ignored2.Load() != 0 {
		t.Error("OnCancelIgnored fired for a prompt that settled within the grace window")
	}

	// 3. A context that ends after the prompt settled cancels nothing.
	var lateCancels atomic.Int32
	g3 := acp.NewTurnGuard(acp.TurnHooks{}, 50*time.Millisecond)
	ctx3, cancel3 := context.WithCancel(context.Background())
	if _, err := g3.Prompt(ctx3, "sess-3", func(string) { lateCancels.Add(1) }, func() (any, error) { return nil, nil }); err != nil {
		t.Fatal(err)
	}
	cancel3()
	time.Sleep(50 * time.Millisecond)
	if lateCancels.Load() != 0 {
		t.Error("session/cancel was sent for a prompt that had already ended")
	}
}

func TestLaunchFingerprintInvalidatesPooledSessions(t *testing.T) {
	base := acp.LaunchSpec{
		Cwd:          "/work/a",
		BinaryPath:   "/usr/local/bin/agy",
		ProfileDir:   "/profiles/one",
		Args:         []string{"acp"},
		MCPSignature: "loopback-http=true",
	}
	fp := acp.LaunchFingerprint(base)
	if fp == "" || fp != acp.LaunchFingerprint(base) {
		t.Fatal("LaunchFingerprint must be stable")
	}
	variants := map[string]acp.LaunchSpec{}
	v := base
	v.Cwd = "/work/b"
	variants["cwd"] = v
	v = base
	v.BinaryPath = "/opt/homebrew/bin/agy"
	variants["binaryPath"] = v
	v = base
	v.ProfileDir = "/profiles/two"
	variants["profileDir"] = v
	v = base
	v.MCPSignature = "loopback-http=false"
	variants["mcp signature"] = v
	v = base
	v.Args = []string{"acp", "--verbose"}
	variants["args"] = v
	v = base
	v.ExtraEnv = []string{"AGY_FLAG=1"}
	variants["extra env"] = v
	// Field boundaries are part of the hash.
	v = base
	v.Cwd, v.BinaryPath = "/work/a/usr", "/local/bin/agy"
	variants["shifted fields"] = v
	for name, spec := range variants {
		if acp.LaunchFingerprint(spec) == fp {
			t.Errorf("changing %s must change the launch fingerprint", name)
		}
	}

	// End to end: the agent process is reused for a continued transcript,
	// and replaced when the transcript branches or the launch changes.
	dirA, dirB := t.TempDir(), t.TempDir()
	drv, m := fakeACPDriver(t, acp.DriverConfig{Cwd: dirA})
	opts := ai.StreamOptions{SessionID: "fingerprint-session"}
	turn := func(msgs []ai.Message, o ai.StreamOptions) (ai.Message, string) {
		t.Helper()
		msg := runStream(drv.Stream(context.Background(), m, ai.NormalizeContext("", nil, msgs), o))
		if msg.StopReason != ai.StopComplete {
			t.Fatalf("turn failed: %+v", msg)
		}
		pid := answerField(msg.TextContent(), "Pid")
		if pid == "" {
			t.Fatalf("no agent pid in answer %q", msg.TextContent())
		}
		return msg, pid
	}

	u1 := ai.NewUserTextMessage("first")
	r1, pid1 := turn([]ai.Message{u1}, opts)
	u2 := ai.NewUserTextMessage("second")
	r2, pid2 := turn([]ai.Message{u1, r1, u2}, opts)
	if pid2 != pid1 {
		t.Fatalf("a continued transcript must reuse the pooled agent (pid %s -> %s)", pid1, pid2)
	}
	if drv.WarmSessionCount() != 1 {
		t.Errorf("WarmSessionCount = %d, want 1", drv.WarmSessionCount())
	}

	// Same length and more, but a different first message: a branch switch.
	u3 := ai.NewUserTextMessage("third")
	branch := []ai.Message{ai.NewUserTextMessage("a different beginning"), r1, u2, r2, u3}
	r3, pid3 := turn(branch, opts)
	if pid3 == pid2 {
		t.Fatal("a branch switch must not reuse the session that consumed the other branch")
	}

	// Same transcript, continued, but another working directory.
	u4 := ai.NewUserTextMessage("fourth")
	moved := opts
	moved.Headers = map[string]string{"x-acp-cwd": dirB}
	_, pid4 := turn(append(append([]ai.Message(nil), branch...), r3, u4), moved)
	if pid4 == pid3 {
		t.Fatal("a changed cwd must invalidate the pooled session (launch fingerprint)")
	}
	if drv.WarmSessionCount() != 1 {
		t.Errorf("stale sessions were not closed: WarmSessionCount = %d", drv.WarmSessionCount())
	}

	// The idle reaper ends the agent and parks its upstream session id.
	reaped := drv.ReapIdle(time.Now().Add(24 * time.Hour))
	if len(reaped) != 1 || reaped[0] != "fingerprint-session" || drv.WarmSessionCount() != 0 {
		t.Errorf("ReapIdle = %v, WarmSessionCount = %d", reaped, drv.WarmSessionCount())
	}
	if drv.ParkedSessionID("fingerprint-session") == "" {
		t.Error("the reaped session's upstream id was not parked for session/resume")
	}
}

func TestConcurrentTurnOnSameSessionIsBusyNotKilled(t *testing.T) {
	t.Setenv("FAKE_AGY_SCENARIO", "slow_cancel")
	drv, m := fakeACPDriver(t, acp.DriverConfig{})
	opts := ai.StreamOptions{SessionID: "busy-session"}
	prompt := ai.NormalizeContext("", nil, []ai.Message{ai.NewUserTextMessage("long task")})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	first := drv.Stream(ctx, m, prompt, opts)
	streaming := make(chan struct{})
	var once sync.Once
	go func() {
		for ev := range first.Events() {
			if ev.Type == ai.AssistantEventThinkingDelta {
				once.Do(func() { close(streaming) })
			}
		}
	}()
	select {
	case <-streaming:
	case <-time.After(10 * time.Second):
		t.Fatal("first turn never started streaming")
	}

	second := runStream(drv.Stream(context.Background(), m, prompt, opts))
	if second.StopReason != ai.StopError || !strings.Contains(second.ErrorMessage, "busy") {
		t.Fatalf("a concurrent turn must fail with a busy error, got %+v", second)
	}
	if drv.WarmSessionCount() != 1 {
		t.Errorf("the running turn's agent was disturbed: WarmSessionCount = %d", drv.WarmSessionCount())
	}

	cancel()
	if msg := first.Result(); msg.StopReason != ai.StopAborted {
		t.Fatalf("the first turn should end aborted only when its own context is cancelled, got %+v", msg)
	}
}

func TestProcessTreeSnapshotCoversDescendantsAndGroup(t *testing.T) {
	table := acp.ParsePsDetailed(strings.Join([]string{
		"    1     0     1 /sbin/launchd",
		"  100     1   100 /Users/me/.local/bin/agy",
		"  101   100   100 language_server_macos_arm",
		"  102   101   102 /bin/zsh",
		"  103   102   102 sleep",
		"  104     1   100 orphaned-helper",
		"  200     1   200 unrelated",
		"  201   200   200 unrelated-child",
		"garbage line",
		"",
	}, "\n"))
	if len(table) != 8 {
		t.Fatalf("ParsePsDetailed parsed %d rows, want 8", len(table))
	}
	if table[1].Comm != "/Users/me/.local/bin/agy" || table[1].Pgid != 100 {
		t.Errorf("unexpected row: %+v", table[1])
	}

	snap := acp.SnapshotProcessTree(100, table, 50)
	want := map[int]bool{101: true, 102: true, 103: true, 104: true}
	if len(snap.Members) != len(want) {
		t.Fatalf("snapshot members = %v, want descendants 101-103 and group member 104", snap.Members)
	}
	for _, pid := range snap.Members {
		if !want[pid] {
			t.Errorf("unexpected snapshot member %d", pid)
		}
	}
	if !snap.OwnGroup {
		t.Error("the agent leads its own process group")
	}

	// Every member is signalled, even though only pid 101 is a direct child.
	var order []int
	n := snap.Signal(func(pid int, kill bool) error {
		order = append(order, pid)
		return nil
	}, false)
	if n != 6 || len(order) != 6 || order[0] != -100 || order[len(order)-1] != 100 {
		t.Errorf("signal order = %v (n=%d), want the group, the members, then the root", order, n)
	}
	for _, pid := range order {
		if pid == 200 || pid == 201 || pid == 1 || pid == -1 {
			t.Errorf("signalled a process outside the agent's tree: %d", pid)
		}
	}

	// The host's own process group is never signalled as a group, and an
	// already-reaped root is not signalled by pid.
	same := acp.SnapshotProcessTree(100, table, 100)
	if same.OwnGroup {
		t.Error("a child sharing the host's process group must not be group-signalled")
	}
	gone := snap
	gone.RootExited = true
	order = nil
	gone.Signal(func(pid int, kill bool) error {
		order = append(order, pid)
		return nil
	}, true)
	for _, pid := range order {
		if pid == 100 {
			t.Error("a reaped root pid must not be signalled")
		}
	}
	if got := acp.DescendantsOf(200, table); len(got) != 1 || got[0] != 201 {
		t.Errorf("DescendantsOf(200) = %v", got)
	}
}

func TestSessionNewFallbackOnlyForUnsupportedMCPTransportAndCwdGuard(t *testing.T) {
	unsupported := []error{
		&acp.RPCError{Code: -32602, Message: "Invalid params: mcpServers[0]: unsupported transport type \"http\""},
		&acp.RPCError{Code: -32000, Message: "HTTP MCP servers are not supported by this agent"},
		fmt.Errorf("session/new: %w", &acp.RPCError{Code: -32602, Message: "mcp capability http not supported"}),
	}
	for _, err := range unsupported {
		if !acp.IsMCPTransportUnsupportedForTest(err) {
			t.Errorf("%v should trigger the no-MCP fallback", err)
		}
	}
	other := []error{
		errors.New("context deadline exceeded"),
		errors.New("ACP peer is closed: mcp http unsupported"), // not an RPC error from the agent
		&acp.RPCError{Code: -32000, Message: "Authentication required"},
		&acp.RPCError{Code: -32603, Message: "Internal error"},
		&acp.RPCError{Code: -32000, Message: "quota exceeded"},
		&acp.RPCError{Code: -32602, Message: "Invalid params: cwd must be an absolute path"},
		&acp.RPCError{Code: -32000, Message: "failed to connect to MCP server pi: connection refused"},
	}
	for _, err := range other {
		if acp.IsMCPTransportUnsupportedForTest(err) {
			t.Errorf("%v must not be retried without the MCP bridge", err)
		}
	}

	// The implicit cwd fallback never lands on the filesystem root.
	root := string(filepath.Separator)
	if _, err := acp.ResolveCwdWithForTest("", func() (string, error) { return root, nil }); err == nil {
		t.Error("an unconfigured cwd in the filesystem root must be refused")
	}
	if _, err := acp.ResolveCwdWithForTest("", func() (string, error) { return "", errors.New("gone") }); err == nil {
		t.Error("an unavailable working directory must be refused")
	}
	dir := t.TempDir()
	if got, err := acp.ResolveCwdWithForTest("", func() (string, error) { return dir, nil }); err != nil || got == "" {
		t.Errorf("a normal working directory must be accepted: %q %v", got, err)
	}
	if _, err := acp.ResolveCwdWithForTest(filepath.Join(dir, "missing"), nil); err == nil {
		t.Error("a configured cwd that does not exist must be refused")
	}
}

func TestLenientConfigOptionsUsageUpdatesAndStopReasons(t *testing.T) {
	var reply acp.SessionNewReply
	raw := `{"sessionId":"s","configOptions":[
		{"id":"model","category":"model","type":"select","currentValue":"gemini-4-carbon","options":[
			{"group":"Gemini","options":[{"value":"gemini-4-carbon","name":"Carbon"},{"value":"gemini-4-neon","name":"Neon"}]}]},
		{"id":"web","category":"web_search","type":"boolean","currentValue":true},
		{"id":"budget","category":"budget","currentValue":42,"options":[{"value":1,"name":"one"},"two"]},
		{"id":"odd","category":"odd","currentValue":{"a":1}}]}`
	if err := json.Unmarshal([]byte(raw), &reply); err != nil {
		t.Fatalf("a non-string currentValue must not fail the whole reply: %v", err)
	}
	if len(reply.ConfigOptions) != 4 {
		t.Fatalf("expected 4 config options, got %d", len(reply.ConfigOptions))
	}
	model, web, budget, odd := reply.ConfigOptions[0], reply.ConfigOptions[1], reply.ConfigOptions[2], reply.ConfigOptions[3]
	if model.CurrentString() != "gemini-4-carbon" || len(model.Options) != 2 || model.Options[1].Value != "gemini-4-neon" {
		t.Errorf("grouped select option misparsed: %+v", model)
	}
	if web.CurrentString() != "true" || web.CurrentValue != true {
		t.Errorf("boolean currentValue misparsed: %+v", web)
	}
	if budget.CurrentString() != "42" || len(budget.Options) != 2 || budget.Options[0].Value != "1" || budget.Options[1].Value != "two" {
		t.Errorf("numeric currentValue misparsed: %+v", budget)
	}
	if odd.CurrentString() != `{"a":1}` {
		t.Errorf("structured currentValue misparsed: %q", odd.CurrentString())
	}

	cu, ok := acp.ParseUsageUpdate(map[string]any{"sessionUpdate": "usage_update", "used": float64(52_000), "size": float64(1_048_576)})
	if !ok || cu.Used != 52_000 || cu.Size != 1_048_576 {
		t.Errorf("usage_update misparsed: %+v ok=%v", cu, ok)
	}
	if _, ok := acp.ParseUsageUpdate(map[string]any{"sessionUpdate": "agent_message_chunk"}); ok {
		t.Error("only usage_update carries context usage")
	}
	// A turn of many requests reports summed input; the context holds `used`.
	scaled := acp.ApplyContextUsed(ai.Usage{Input: 300_000, CacheRead: 100_000, Output: 500, TotalTokens: 400_500}, 100_000, ai.Model{})
	if scaled.Input+scaled.CacheRead+scaled.CacheWrite != 100_000 || scaled.CacheRead != 25_000 || scaled.Output != 500 {
		t.Errorf("summed turn usage was not scaled to the context in use: %+v", scaled)
	}
	kept := acp.ApplyContextUsed(ai.Usage{Input: 17436, CacheRead: 8112, Output: 137, TotalTokens: 25685}, 52_000, ai.Model{})
	if kept.Input != 17436 || kept.CacheRead != 8112 || kept.TotalTokens != 25685 {
		t.Errorf("usage within the context in use must be kept: %+v", kept)
	}

	cases := map[string]ai.StopReason{
		"end_turn":          ai.StopComplete,
		"max_tokens":        ai.StopLength,
		"max_turn_requests": ai.StopLength,
		"refusal":           ai.StopError,
		"cancelled":         ai.StopAborted,
	}
	for raw, want := range cases {
		got, msg := acp.MapStopReason(raw)
		if got != want {
			t.Errorf("MapStopReason(%q) = %q, want %q", raw, got, want)
		}
		if (raw == "refusal") != (msg != "") {
			t.Errorf("MapStopReason(%q) error message = %q", raw, msg)
		}
	}

	// Discovered models are folded into the provider's catalog.
	discovered := []ai.Model{
		{ID: "gemini-4-carbon", Reasoning: true, ContextWindow: 1_048_576, ThinkingLevelMap: map[string]any{"high": "high"}},
		{ID: "brand-new-model", Name: "Brand New"},
	}
	p := acp.ProviderWithModels(discovered)
	seen := map[string]ai.Model{}
	for _, m := range p.Models {
		seen[m.ID] = m
	}
	if _, ok := seen["brand-new-model"]; !ok {
		t.Error("a newly discovered model was not added to the provider")
	}
	if len(p.Models) != len(acp.BuiltinModels())+1 {
		t.Errorf("merged catalog has %d models, want built-ins + 1", len(p.Models))
	}
	if got, ok := seen["gemini-4-carbon"]; ok && got.ContextWindow != 1_048_576 {
		t.Errorf("discovered context window not applied: %+v", got)
	}

	// Secrets never reach an error message.
	red := acp.RedactSecrets("auth failed: Bearer ya29.A0ARrdaM-secret-token-value refresh 1//0gSecretRefreshTokenValue")
	if strings.Contains(red, "A0ARrdaM-secret") || strings.Contains(red, "0gSecretRefreshTokenValue") {
		t.Errorf("secrets were not redacted: %q", red)
	}
}

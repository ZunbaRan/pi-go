# pi-go

Pure Go (`CGO_ENABLED=0`) port of `@earendil-works/pi-coding-agent` (`v1.7.0`), built for zero-copy in-process Go embedding (such as `agent-lite`) as well as standalone CLI, JSONL RPC, and benchmark execution.

## Architecture & Packages

| Package | Responsibility |
| --- | --- |
| `pkg/ai` | Unified transcript model, streaming `EventStream`, partial JSON salvage/repair, schema validation, context-overflow & retryable-error classifiers, `<agentDir>/auth.json` credential storage, `pi-virtual` dynamic router models, and pluggable `APIDriver` + `Provider` registry (`models.json` compatible) |
| `pkg/ai/openai` | Streaming SSE `openai-completions` driver with provider `compat` flags |
| `pkg/ai/deepseek` | First-party DeepSeek provider (`deepseek-flash`, `deepseek-v4-flash`, `deepseek-v4-pro`, `deepseek-chat`, `deepseek-reasoner`), `thinking` mode, multi-turn `reasoning_content` replay, and prompt-cache token accounting |
| `pkg/agent` | Stateful `Agent` and multi-turn `RunAgentLoop` (`parallel` & `sequential` tool execution, `steer` & `followUp` queues, `BeforeToolCall`/`AfterToolCall` hooks, nested tool calls, `Abort`) |
| `pkg/session` | Pi v3 append-only JSONL session tree manager (`id` / `parentId`, lazy file creation, `Branch`, `BranchWithSummary`, `Fork`, `ResetLeaf`, `context_edit`, `label`, v1/v2 → v3 migration) |
| `pkg/compaction` | Context token estimation, split-turn `FindCutPoint`, iterative LLM summarization, `<read-files>` / `<modified-files>` tracking, and `SummarizeBranch` |
| `pkg/tools` | Cross-platform built-in coding tools (`read`, `write`, `edit`, `bash`, `powershell`, `grep`, `find`, `ls`), pure-Go oversized inline image downscaling (`<=2000px` / `<4.5MB`), head/tail truncation, and process-tree kill |
| `pkg/skills` | Agent Skills (`SKILL.md`) discovery across `.pi/skills`, `.agents/skills`, and `<agentDir>/skills`, frontmatter validation/collision diagnostics, `<available_skills>` XML injection, and `/skill:<name>` expansion |
| `pkg/prompts` | Markdown prompt template loader (`prompts/*.md`) with bash-style `$1`, `$@`, `${N:-default}`, and `${@:N:L}` argument substitution |
| `pkg/extensions` | 1:1 port of Pi's `ExtensionAPI`, `ExtensionRunner`, `InlineExtension` (including replaceable built-in `mcp`, `codemode`, and `tool-search` extensions), lifecycle & tool hooks, `SendMessage` (`TriggerTurn` / `DeliverAs`), and shared `EventBus` |
| `pkg/toolsearch` | Okapi BM25 tool ranker and `tool_search` dynamic deferred-tool loader |
| `pkg/mcp` | Full MCP client (`mcp.json` `stdio`, Streamable HTTP with `${ENV}` header expansion, plus zero-socket `InMemoryServer` via `mcp.NewInMemoryTransports`), `direct` / `codemode` / `deferred` exposure, `>20KB` middle truncation, and MCP resource tools |
| `pkg/codemode` | Pure-Go (`CGO_ENABLED=0`) QuickJS-WASI sandbox (`wazero` + embedded `quickjs.wasm` + Pi `prelude.js`), supporting parallel `await tools.<name>(args)`, `ALL_TOOLS`, `searchTools` / `describeTool` / `describeNamespace`, branch-scoped `store` / `load`, memory/stack limits, and preemptive timeout/abort interrupts |
| `pkg/runtime` | `SessionRuntime` + `ResourceLoader` orchestrating system prompt assembly (`SYSTEM.md`, `AGENTS.md`, `<skills>`), extension lifecycle, `NavigateTree` branch summarization, auto-retry, and threshold/overflow auto-compaction |
| `pkg/rpc` | Strict LF-only JSONL stdin/stdout server implementing Pi 1.7.0 `--mode rpc` (including `get_commands`, `navigate_tree`, `reload`, and `extension_ui_request` / `extension_ui_response`) |
| `pkg/sdk` | High-level in-process Go embedding `Backend` (matching `agent-lite`'s `agent.Backend` interface & event semantics) |
| `cmd/pi-go` | Standalone CLI supporting `--mode rpc`, `--mode json`, `-p` / `--mode text`, `--skill`, `--prompt-template`, `--no-builtin-tools`, `--tools`, `--agent-dir`, `--session-dir`, `--fork`, and `@file` attachments |
| `ext/bgworker` | Standalone optional extension implementing non-blocking Personal Agent background workers (`fresh` & `fork` context modes, explicit file contracts, live status/steer/cancel, and reactive `SendMessage` wakeup) with zero `pkg/*` core coupling |

## Build & Verify

```sh
# Pure Go unit & integration tests (zero CGO)
CGO_ENABLED=0 go test -v ./...

# Concurrency race detector
go test -race ./...

# Build standalone CLI (macOS / Linux / Windows)
CGO_ENABLED=0 go build -o bin/pi-go ./cmd/pi-go
GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -o bin/pi-go.exe ./cmd/pi-go
```

## Embedding in Go (Zero Node.js, Zero Sockets)

```go
package example

import (
	"context"

	gomcp "github.com/modelcontextprotocol/go-sdk/mcp"
	"pi-go/pkg/sdk"
)

func StartEmbedded(ctx context.Context, mcpSrv *gomcp.Server, apiKey string) (*sdk.Backend, error) {
	b := sdk.New(sdk.Config{
		Provider:       "deepseek",
		Model:          "deepseek-v4-flash",
		Thinking:       "low",
		APIKey:         apiKey,
		BuiltinTools:   false, // Disable coding tools when running inside a sandboxed app
		NoContextFiles: true,
		InMemoryMCPServers: map[string]*gomcp.Server{
			"lite": mcpSrv,
		},
		TrimToolPrefix: "mcp__lite__",
	})
	if err := b.Start(ctx); err != nil {
		return nil, err
	}
	return b, nil
}
```

## Registering Additional Model Providers

Add a new protocol driver via `reg.RegisterAPIDriver(...)` or register an OpenAI-compatible provider via Go code or `<agentDir>/models.json`:

```go
reg := runtime.DefaultRegistry()
reg.RegisterProvider(ai.Provider{
	ID:      "openrouter",
	Name:    "OpenRouter",
	BaseURL: "https://openrouter.ai/api/v1",
	API:     "openai-completions",
	EnvKeys: []string{"OPENROUTER_API_KEY"},
	Models: []ai.Model{
		{ID: "deepseek/deepseek-r1", Reasoning: true, ContextWindow: 128000, MaxTokens: 16384},
	},
})
```

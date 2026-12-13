# pi-go

Pure Go (`CGO_ENABLED=0`) port of `@earendil-works/pi-coding-agent` (`v1.9.0`), built for zero-copy in-process Go embedding (such as `agent-lite`) as well as standalone CLI, JSONL RPC, and benchmark execution.

## Architecture & Packages

| Package | Responsibility |
| --- | --- |
| `pkg/ai` | Unified transcript model, streaming `EventStream`, partial JSON salvage/repair, schema validation (`IsToolSchemaDeclarable`), context-overflow & retryable-error classifiers, `<agentDir>/auth.json` credential storage, `pi-virtual` dynamic router models, `Model.Label` & `Model.Rank` fuzzy matching, and pluggable `APIDriver` + `Provider` registry (`models.json` compatible) |
| `pkg/ai/openai` | Streaming SSE `openai-completions` driver with provider `compat` flags and OpenRouter `reasoning_details` / `reasoning_opaque` round-trip replay |
| `pkg/ai/deepseek` | First-party DeepSeek provider (`deepseek-flash`, `deepseek-v4-flash`, `deepseek-v4-pro`, `deepseek-chat`, `deepseek-reasoner`), `thinking` mode, mid-conversation system message support, multi-turn `reasoning_content` replay, and prompt-cache token accounting |
| `pkg/agent` | Stateful `Agent` and multi-turn `RunAgentLoop` (`parallel` & `sequential` tool execution, `steer` & `followUp` queues, `BeforeToolCall`/`AfterToolCall` hooks, nested tool calls, `Abort`) |
| `pkg/session` | Pi v3 append-only JSONL session tree manager (`id` / `parentId`, lazy directory & file creation, `AppendUsage`, `Branch`, `BranchWithSummary`, `Fork`, `ResetLeaf`, `context_edit`, `label`, v1/v2 → v3 migration) |
| `pkg/compaction` | Context token estimation, split-turn `FindCutPoint`, iterative LLM summarization, `<read-files>` / `<modified-files>` tracking, and `SummarizeBranch` |
| `pkg/tools` | Cross-platform built-in coding tools (`read`, `write`, `edit`, `bash`, `powershell`, `grep`, `find`, `ls`), pure-Go oversized inline image downscaling (`<=2000px` / `<4.5MB`), O(1) rolling-tail `OutputAccumulator` with 100ms throttled streaming & temp-file spill, non-blocking post-exit pipe drain (`nohup ... & disown` deadlock/zombie immune), 180s default wall-clock timeout (`PI_BASH_DEFAULT_TIMEOUT_SEC`), and `SIGTERM -> SIGKILL` process-tree termination |
| `pkg/skills` | Agent Skills (`SKILL.md`) discovery across `.pi/skills`, `.agents/skills`, and `<agentDir>/skills`, frontmatter validation/collision diagnostics, `<available_skills>` XML injection, and `/skill:<name>` expansion |
| `pkg/prompts` | Markdown prompt template loader (`prompts/*.md`) with bash-style `$1`, `$@`, `${N:-default}`, and `${@:N:L}` argument substitution |
| `pkg/extensions` | 1:1 port of Pi's `ExtensionAPI`, `ExtensionRunner`, `InlineExtension` (including replaceable built-in `mcp`, `codemode`, and `tool-search` extensions), lifecycle & tool hooks, `SendMessage` (`TriggerTurn` / `DeliverAs`), and shared `EventBus` |
| `pkg/toolsearch` | Field-weighted Okapi BM25 tool ranker (with CJK & `$ref` indexing) and `tool_search` dynamic deferred-tool loader |
| `pkg/mcp` | Full MCP client (`mcp.json` `stdio`, Streamable HTTP with `${ENV}` header expansion, stateless HTTP MCP `2026-07-28` `server/discover` + `_meta`, plus zero-socket `InMemoryServer`), `direct` / `codemode` / `deferred` exposure (with automatic `codemode` demotion for non-declarable parameter names), `>20KB` middle truncation, and MCP resource tools |
| `pkg/codemode` | Pure-Go (`CGO_ENABLED=0`) QuickJS-WASI sandbox (`wazero` + embedded `quickjs.wasm` + Pi `1.9.0` `prelude.js`), unified `api(...)` compact TypeScript signature discovery (with `McpContent` type deduplication & `>6000`-char namespace index), `<codemode>` system prompt section (`mode: "on" | "only"`), nested namespace & case-insensitive proxies, branch-scoped `store` / `load`, and preemptive timeout/abort interrupts |
| `pkg/runtime` | `SessionRuntime` + `ResourceLoader` orchestrating system prompt assembly (`SYSTEM.md`, `AGENTS.md`, `<skills>`, `<codemode>`, `<mcp_servers>`), extension lifecycle, `NavigateTreeWithResult` (`editorText` & branch summarization), `GetSessionStats` usage aggregation, auto-retry, and threshold/overflow auto-compaction |
| `pkg/rpc` | Strict LF-only JSONL stdin/stdout server implementing Pi 1.9.0 `--mode rpc` (including `get_commands`, `navigate_tree` with `editorText`, `reload`, and `extension_ui_request` / `extension_ui_response`) |
| `pkg/sdk` | High-level in-process Go embedding `Backend` (matching `agent-lite`'s `agent.Backend` interface & event semantics) |
| `cmd/pi-go` | Standalone CLI supporting `--mode rpc`, `--mode json`, `-p` / `--mode text`, `--skill`, `--prompt-template`, `--no-builtin-tools`, `--tools`, `--agent-dir`, `--session-dir`, `--fork`, and `@file` attachments |
| `ext/bgworker` | Standalone optional extension for non-blocking Personal Agent background workers (`fresh` & `fork` context modes, explicit file contracts, passive 0-token `Controller.Subscribe` progress stream, idle-aware stall/error-streak watchdog, `WorkerExtensions`, and 100% immutable Prefix KV-Cache) with zero `pkg/*` core coupling |
| `ext/fff` | Standalone pure-Go (`CGO_ENABLED=0`) port of `@ff-labs/pi-fff`: Smith-Waterman + Damerau-Levenshtein fuzzy file & content search, `definitions_only` 4-stage progressive fallback, Git dirty + frecency ranking, `read` file-not-found fuzzy path hints, and drop-in `find` / `grep` override with zero `pkg/*` core coupling |
| `ext/bgproc` | Standalone managed background OS process extension (`bg_proc_start`, `bg_proc_status`, `bg_proc_logs`, `bg_proc_stop`) for dev servers, watchers, and daemons — isolated process groups, `/dev/null` stdin, bounded O(1) log ring + disk log files, duplicate-name guard (`restart: true`), startup crash detection, and auto-cleanup on session shutdown |
| `ext/subagent` | Standalone subagent orchestration extension (`subagent` tool + `*subagent.Controller`): built-in specialist profiles (`scout`, `reviewer`, `oracle`, `planner`, `worker`, `delegate`), recursive `.pi/agents/**/*.md` frontmatter discovery, single / parallel fan-out / `{previous}` chain / async modes, 100% verbatim parent Prefix KV-Cache sharing on `context: "fork"`, retained `.jsonl` cold-resume, live `steer` / `wait` / `stop`, isolated Git worktrees, host verification `gate` commands, and 4-dimensional KV-Cache telemetry (`ComputeCacheMetrics`) |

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

## Optional Drop-In Extensions (`ext/subagent`, `ext/fff`, `ext/bgworker` & `ext/bgproc`)

`ext/subagent`, `ext/fff`, `ext/bgworker`, and `ext/bgproc` plug purely into `pkg/extensions.API` with **zero reverse imports** from `pkg/*` or `cmd/*`, keeping the core 1:1 aligned with upstream `@earendil-works/pi-coding-agent` (`v1.9.0`) while preserving 100% Prefix KV-Cache stability:

```go
package example

import (
	"pi-go/ext/bgproc"
	"pi-go/ext/bgworker"
	"pi-go/ext/fff"
	"pi-go/pkg/extensions"
	"pi-go/pkg/sdk"
)

func NewPersonalAgentBackend(cwd, apiKey string) (*sdk.Backend, *bgworker.Controller, *bgproc.Manager) {
	fffMain := fff.New(fff.Options{})
	procExt, procMgr := bgproc.NewWithManager(bgproc.Options{})
	bgExt, bgCtrl := bgworker.NewWithController(bgworker.Options{
		MaxConcurrency:   4,
		WorkerExtensions: []extensions.InlineExtension{fff.New(fff.Options{})},
	})

	// Zero-LLM-token real-time progress stream for host UIs:
	bgCtrl.Subscribe(func(ev bgworker.ProgressEvent) {
		_ = ev.Snapshot // ActiveAction, LastNote, LiveOutputTail, RecentSteps, Anomaly
	})

	b := sdk.New(sdk.Config{
		Cwd:          cwd,
		Provider:     "deepseek",
		Model:        "deepseek-flash",
		APIKey:       apiKey,
		BuiltinTools: true,
		Extensions:   []extensions.InlineExtension{fffMain, bgExt, procExt},
	})
	return b, bgCtrl, procMgr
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

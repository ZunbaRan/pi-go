# pi-go

Pure Go (`CGO_ENABLED=0`) port of `@earendil-works/pi-coding-agent` (`v1.9.0`), built for zero-copy in-process Go embedding (such as `agent-lite`) as well as standalone CLI, JSONL RPC, and benchmark execution.

## Architecture & Packages

| Package | Responsibility |
| --- | --- |
| `pkg/ai` | Unified transcript model, streaming `EventStream`, partial JSON salvage/repair, schema validation (`IsToolSchemaDeclarable`), context-overflow & retryable-error classifiers, `<agentDir>/auth.json` credential storage, `pi-virtual` dynamic router models, `Model.Label` & `Model.Rank` fuzzy matching, and pluggable `APIDriver` + `Provider` registry (`models.json` compatible) |
| `pkg/ai/openai` | Streaming SSE `openai-completions` (`/v1/chat/completions`), `openai-responses` (`/v1/responses`), and `openai-codex-responses` (`/codex/responses`) drivers, full embedded `openai` & `openai-codex` model catalogs, `authHeader: false` local gateway support, and stateless `reasoning.encrypted_content` / `reasoning_details` round-trip replay |
| `pkg/ai/oauth` | Official public-client OAuth 2.0 PKCE (`S256`) & headless Device-Code flows for OpenAI **"Sign in with ChatGPT"** (`dynamic_agent_client` + `chatgpt.tokens.use.direct` direct `/v1/responses` access) and **OpenAI Codex** (`app_EMoamEEZ73f0CkXaXp7hrann`), with automatic singleflight token refresh into `<agentDir>/auth.json` |
| `pkg/ai/acp` | 100% ToS-compliant Google Antigravity pure **Agent Client Protocol (`agy acp`)** stdio JSON-RPC 2.0 driver & provider (`antigravity`), official `agy acp --login` / `agy logout` delegation (strict URL allowlist & zero OAuth token scraping/exposure), `session/set_config_option` (`model`, `thought_level`, `mode`), and authenticated `127.0.0.1` Streamable HTTP MCP client-tool bridge (`<=13.5KB` progressive schema packer + DNS-rebinding guards) |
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
| `ext/hashline` | Standalone hash-anchored file tools (`hashline_read`, `hashline_edit`, or a drop-in `read` / `edit` override): lines are tagged `LINE#HASH:TEXT`, edits name lines by anchor instead of repeating old text, a batch is validated against the file before anything is written, and BOM, CRLF and untouched bytes are preserved |
| `ext/contextguard` | Standalone context-window guard: batched clearing of old tool outputs and offload of old images through append-only `context_edit` entries (raw content archived first, recovery note left in place), a deterministic `## Active work` header on compaction summaries, and an exported `RunawayDetector` for looping tool input |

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

## Optional Drop-In Extensions (`ext/subagent`, `ext/fff`, `ext/bgworker`, `ext/bgproc`, `ext/hashline` & `ext/contextguard`)

`ext/subagent`, `ext/fff`, `ext/bgworker`, `ext/bgproc`, `ext/hashline`, and `ext/contextguard` plug purely into `pkg/extensions.API` with **zero reverse imports** from `pkg/*` or `cmd/*`, keeping the core 1:1 aligned with upstream `@earendil-works/pi-coding-agent` (`v1.9.0`) while preserving 100% Prefix KV-Cache stability:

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

### `ext/hashline`: hash-anchored read and edit

```go
ext := hashline.New(hashline.Options{}) // or OverrideBuiltin: true to replace read / edit
```

`hashline_read` returns every line as `LINE#HASH:TEXT`:

```text
1#KY:package main
2#HM:
3#QV:func main() {
```

`HASH` is two symbols from `ZPMQVRWSNKTXJBYH`: byte 0 of the MD5 of a 4-byte little-endian seed followed by the line without whitespace. The seed is 0 for a line that holds a letter or digit, and the 1-based line number otherwise, so blank and brace-only lines differ from each other.

`hashline_edit` takes `edits`, each with an `op`:

| `op` | `pos` | Effect |
| --- | --- | --- |
| `replace` | first line (required), `end` optional | Replaces `pos` through `end` with `lines`; empty `lines` deletes |
| `append` | optional | Inserts `lines` after `pos`, or at the end of the file |
| `prepend` | optional | Inserts `lines` before `pos`, or at the beginning of the file |

All anchors refer to the file as it was read and are checked before anything is written, so a batch applies completely or not at all. When a line has changed, the error lists the current anchors, marks the changed lines with `>>>` and shows 2 lines of context around each. The file is replaced through a temp file and rename; its permissions, BOM, line endings and the bytes of untouched lines are kept.

### `ext/contextguard`: context-window guard

```go
ext := contextguard.New(contextguard.Options{ArchiveDir: ".pi/archive"})
```

| Feature | When it acts | What it does |
| --- | --- | --- |
| Tool-output clearing | Between turns, once a batch saves at least 8,000 tokens | Saves each raw output to `ArchiveDir/tool-<toolCallId>.txt`, then replaces it with a note naming that file and the `toolCallId`. The last 3 tool results, the newest 25% of the target window (at most 40,000 tokens) and outputs under 600 characters are kept |
| Image offload | When 16 or more images are inline | Saves the oldest 8 to `ArchiveDir` and replaces each with a note naming the saved file |
| Active-work header | After a compaction | Prepends a `## Active work` header to the summary, once: Original request, Done, In progress, Not done, Promised not yet delivered, Waiting on, First next action, Hard facts, and the archive path when `ArchiveDir` is set |
| `RunawayDetector` | On request (`AbortOnRunaway`, `OnRunaway`, or used directly) | Keeps the newest 16 KB of a tool call's streamed input and, every 1,024 runes, looks for a unit of 1 to 256 runes repeating at its end; `ReadableUnit` renders the unit for a message |

Edits are recorded as `context_edit` session entries and replayed on every request. An entry is edited at most once and edits happen in batches, so the prompt prefix changes only at a batch boundary and the provider's prompt cache keeps hitting in between. Without `ArchiveDir`, content is archived next to the session file (`<session>.archive/`). The header is derived from the transcript without a model call; `Options.DescribeActiveWork` can refine it.

## Built-in Providers & Custom OpenAI-Compatible APIs

### 1. Official OpenAI Auth (`openai` & `openai-codex`)

```sh
# Option A: Official "Sign in with ChatGPT" Dynamic Agent OAuth (direct https://api.openai.com/v1/responses)
pi-go --login openai
pi-go --provider openai --model gpt-5.4:high -p "Inspect go.mod"

# Option B: Official OpenAI Codex Browser PKCE or Headless Device-Code OAuth
pi-go --login openai-codex
pi-go --login openai-codex-device
pi-go --provider openai-codex --model gpt-5.3-codex -p "Run tests"

# Option C: Standard OPENAI_API_KEY
OPENAI_API_KEY=sk-... pi-go --provider openai --model gpt-5.4 -p "Hello"
```

### 2. Google Antigravity Pure ACP (`antigravity` via Official `agy acp`)

`pi-go` never scrapes, extracts, or proxies Google/Antigravity OAuth tokens. All authentication and model execution delegate strictly to the unmodified official `agy` binary over stdio Agent Client Protocol (`agy acp`):

```sh
# Official Google login via `agy acp --login`
pi-go --login antigravity
pi-go --auth-status

# Run with pi-go tools bridged over loopback Streamable HTTP MCP (<=13.5KB schema packer)
pi-go --provider antigravity --model gemini-4-carbon:high -p "Summarize pkg/ai/acp"
```

### 3. Custom API (`openai-responses` `/v1/responses` & `openai-completions` `/v1/chat/completions`)

Configure custom endpoints in `<agentDir>/models.json` (with safe third-party `CustomCompatDefaults`, `authHeader: false` for local servers, and `reasoningEfforts` / `thinkingLevelMap`) or in Go via `ai.NewCustomProvider`:

```jsonc
{
  "providers": {
    "my-responses-gw": {
      "baseUrl": "https://gateway.example.com/v1",
      "api": "openai-responses",
      "apiKey": "${MY_GW_API_KEY}",
      "models": [
        {
          "id": "gpt-5.4",
          "reasoning": true,
          "reasoningEfforts": ["low", "medium", "high", "xhigh"],
          "contextWindow": 272000,
          "maxTokens": 64000
        }
      ]
    },
    "local-vllm": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "authHeader": false,
      "models": [
        { "id": "qwen3-coder-30b", "contextWindow": 131072, "maxTokens": 16384 }
      ]
    }
  }
}
```

```go
reg := runtime.DefaultRegistry()
reg.RegisterProvider(ai.NewCustomProvider(ai.CustomProviderOptions{
	ID:      "custom-responses",
	BaseURL: "https://gateway.example.com/v1",
	API:     "openai-responses", // or "openai-completions"
	EnvKeys: []string{"CUSTOM_API_KEY"},
	Models: []ai.Model{
		{ID: "custom-model", Reasoning: true, ContextWindow: 128000, MaxTokens: 16384},
	},
}))
```

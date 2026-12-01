# pi-go

Pure Go (`CGO_ENABLED=0`) port of `@earendil-works/pi-coding-agent` (`v1.7.0` target), built for both zero-copy in-process Go embedding (e.g. `agent-lite`) and standalone CLI / RPC / benchmark execution.

## Highlights

- **Zero CGO, Cross-Platform**: Compiles cleanly with `CGO_ENABLED=0` across `darwin/{arm64,amd64}`, `windows/{amd64,arm64}`, and `linux/{amd64,amd64}`.
- **Agent Core & Lifecycle**: Multi-turn tool loop (`parallel` & `sequential`), streaming partial JSON salvage, steering & follow-up queues, abort propagation, auto-retry, and `BeforeToolCall`/`AfterToolCall` hooks.
- **Pluggable Providers (DeepSeek Built-in)**: Extensible `APIDriver` + `Provider` registry with full DeepSeek support (`thinking` mode, multi-turn `reasoning_content` replay, prompt cache accounting) and `models.json` custom OpenAI-compatible providers.
- **Session Tree v3 & Compaction**: Append-only JSONL session trees (`version: 3` wire-compatible with upstream Pi), fork/branch/resume, context edits, split-turn compaction, and context-overflow recovery.
- **Full MCP & Tool Search**: `mcp.json` (`stdio`, Streamable HTTP, and in-process `mcp.Server`), `direct` / `deferred` / `codemode` 3-state exposure, and Okapi BM25 `tool_search`.
- **QuickJS-WASI Codemode Sandbox**: Pure-Go `wazero` runtime executing embedded `quickjs.wasm` with upstream prelude lockdown, `await tools.<name>(args)`, `store`/`load` branch-scoped persistence, memory/stack caps, and preemptive interrupt/timeout cancellation.
- **Built-in Coding Tools & Dual Entrypoints**: Full `read`, `write`, `edit`, `bash`, `grep`, `find`, `ls` tools (`--no-builtin-tools` to disable), `--mode rpc` / `--mode json` / `-p` print CLI, and Go `sdk` package.

## Commands

```sh
CGO_ENABLED=0 go test ./...
go test -race ./...
GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build ./cmd/pi-go
CGO_ENABLED=0 go build -o bin/pi-go ./cmd/pi-go
```

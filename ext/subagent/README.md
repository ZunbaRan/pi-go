# `ext/subagent` — Subagent Orchestration Extension for `pi-go`

`ext/subagent` brings full subagent delegation to `pi-go` (inspired by `nicobailon/pi-subagents`, Pi's official subagent architecture, OpenAI Codex Multi-Agent V2, and DeepSeek Harness) while keeping `pkg/*` and `cmd/*` 100% 1:1 aligned with upstream `@earendil-works/pi-coding-agent` (`v1.9.0`) with **zero reverse imports** and **100% Prefix KV-Cache preservation**.

## Highlights

- **Zero-Config Built-In Specialist Agents**:
  - `scout` (aliases `explore`, `explorer`): Fast read-only codebase recon returning structured `# Code Context`.
  - `reviewer` (alias `review`): Evidence-backed read-only diff/code/plan reviewer (`P0/P1/P2` + merge verdict).
  - `oracle` (alias `advisor`): High-context decision-consistency advisor (`defaultContext: fork`), sharing the parent's exact prompt cache on Turn 1.
  - `planner` (aliases `plan`, `architect`): Read-only architecture and step-by-step implementation planner.
  - `worker` (aliases `coder`, `developer`, `implementer`): Focused implementation subagent with verification rules.
  - `delegate`: Lightweight general delegate inheriting default coding tools.
- **Recursive `.md` YAML Frontmatter Discovery**:
  - Loads `<agentDir>/agents/**/*.md` (`user`) and `.agents/**/*.md` + `.pi/agents/**/*.md` (`project`), plus Go `ExtraAgents` and `AgentOverrides`.
- **100% Verbatim Parent Prefix KV-Cache Sharing on `context: "fork"`**:
  - Keeps the parent's `RoleSystem` message, active `tools` declarations, and completed-turn message prefix 100% byte-identical, injecting `<subagent_instructions>` in the appended task message and enforcing the child's tool allowlist via `OnToolCall` guard hooks.
- **Multi-Mode Execution & Lifecycle Control via One Static `subagent` Tool**:
  - Single (`{ agent, task }`), Parallel Fan-Out (`{ tasks: [...] }`, default up to 16 tasks rate-limited by `MaxConcurrency: 4`, plus `codemode` JS `Promise.all` support), Sequential Chain (`{ chain: [...] }` with `{previous}`), and Async Background (`async: true` with append-only FollowUp wakeup).
  - Retained Cold-Resume (`{ action: "resume", id, message }`) directly from persisted `.jsonl` session files with exclusive revival leases preventing concurrent duplicate resumes.
  - Live `steer`, multi-ID batch `wait` (`id` / `ids` + `waitMode: "all" | "any"`), `status` (`view: "fleet" | "transcript"`), selective child or run `stop` / `interrupt` (with 100ms hard-detach protection against stalled SSE streams), process-group isolated host verification `gate` commands (immune to background orphan pipe deadlocks), 2-stage `maxTurns` graceful synthesis wrap-up & infinite-loop circuit breaker, and isolated Git worktrees (`worktree: true` + `action: "worktree.cleanup"`).
- **Shared Zero-Copy `*fff.Engine` & 4-Dimensional KV-Cache Telemetry (`ComputeCacheMetrics`)**:
  - Tracks `LatestHitRate` (Pi TUI `CH%`), `CumulativeHitRate` (Pi `/session`), `WarmCumulativeHitRate`, and `PrefixRetentionRate` / `AvoidableMissedTokens` (Pi 1.9.0 `cache-stats`), plus automatic parent usage aggregation via `pi.AppendUsage("subagent", ...)`.

# `ext/bgworker` — Non-Blocking Background Worker Extension for `pi-go`

`bgworker` implements a responsive **Receptionist + Background Worker Pool + Passive Telemetry + Watchdog + Reactive Wakeup** architecture purely on top of `pi-go`'s 1:1 upstream `pkg/extensions` API — **zero modifications to `pi-go` core**.

## Architecture

1. **Non-Blocking Dispatch (`bg_task_dispatch`)**:
   - Returns immediately (`< 1ms`) with a `taskId` and `outputFile` contract so the main session stays completely responsive to continuous user chat.
   - Supports two context modes:
     - `"fresh"` *(default)*: Clean, isolated worker `SessionRuntime` (protects prompt cache & avoids casual chat pollution).
     - `"fork"`: Clones a point-in-time snapshot of the main session tree into a dedicated child v3 JSONL session file.
2. **Zero-Intrusion Passive Telemetry & Host `Subscribe` API**:
   - Workers run with zero extra administrative/reporting tool overhead — semantic progress is extracted passively from worker events:
     - `ActiveAction` (e.g. `edit pkg/auth.go`, `bash: go test ./...`)
     - `LastNote` (worker's latest natural transition note)
     - `LiveOutputTail` (last 6 lines of live streaming command output)
     - `RecentSteps` (ring buffer of recent tool steps, durations, and error hints)
   - Host UIs subscribe via `ctrl.Subscribe(func(bgworker.ProgressEvent))` for throttled, zero-token real-time updates (`started`, `progress`, `anomaly`, `completed`), while the main LLM inspects details on demand via `bg_task_status`.
3. **Idle-Aware Watchdog (`StallTimeout` & `MaxErrorStreak`)**:
   - Refreshes `LastActivityAtMs` on any token/thinking delta or streaming tool output so long reasoning or active `bash` builds never false-alert.
   - Emits a single edge-triggered `bgworker.anomaly` wakeup when a worker genuinely stalls or hits `MaxErrorStreak` consecutive tool errors.
4. **100% Prefix KV-Cache Preservation**:
   - `OnBeforeAgentStart` injects only coarse lifecycle status (`queued`/`running`/`completed` — no volatile millisecond or token counters), avoiding mid-session system-delta churn while tasks run.
   - Completion (`bgworker.notification`) and watchdog (`bgworker.anomaly`) wakeups are pure tail-append messages (`pi.SendMessage`), preserving full prefix cache hits across turns.
5. **Durable Non-Polluting Ledger (`pi.AppendEntry`)**:
   - Persists `bgworker.task` metadata entries into the main v3 Session JSONL tree without consuming LLM context tokens.

## Usage with `pi-go/pkg/sdk`

```go
bgExt, bgCtrl := bgworker.NewWithController(bgworker.Options{
    MaxConcurrency: 4,
    StallTimeout:   2 * time.Minute,
    MaxErrorStreak: 4,
})

unsub := bgCtrl.Subscribe(func(ev bgworker.ProgressEvent) {
    // Push ev.Snapshot (ActiveAction, LastNote, LiveOutputTail, RecentSteps) to UI status bar (0 tokens!)
})
defer unsub()

b := sdk.New(sdk.Config{
    Cwd:          workDir,
    Provider:     "deepseek",
    Model:        "deepseek-chat",
    BuiltinTools: true,
    Extensions:   []extensions.InlineExtension{bgExt},
})
```

# `ext/bgworker` — Non-Blocking Background Worker Extension for `pi-go`

`bgworker` implements a responsive **Receptionist + Background Worker Pool + File Contract + Reactive Wakeup** architecture purely on top of `pi-go`'s 1:1 upstream `pkg/extensions` API — **zero modifications to `pi-go` core**.

## Architecture

1. **Non-Blocking Dispatch (`bg_task_dispatch`)**:
   - Returns immediately (`< 1ms`) with a `taskId` and `outputFile` contract so the main session stays completely responsive to continuous user chat.
   - Supports two context modes:
     - `"fresh"` *(default)*: Clean, isolated worker `SessionRuntime` (protects prompt cache & avoids casual chat pollution).
     - `"fork"`: Clones a point-in-time snapshot of the main session tree into a dedicated child v3 JSONL session file.
2. **Live Observability & Control**:
   - `bg_task_status`: Inspect live state (`queued`, `running`, `completed`, `failed`, `cancelled`), current tool call, turn count, token usage, elapsed time, and `outputFile`.
   - `bg_task_steer`: Inject mid-flight `steer` or `followUp` guidance into a running background worker.
   - `bg_task_cancel` & `/tasks`: Cancel one or all running background workers.
3. **Reactive Inbox Wakeup (`pi.SendMessage`)**:
   - When a worker finishes, `bgworker` calls `pi.SendMessage(..., { TriggerTurn: true, DeliverAs: DeliverFollowUp })`:
     - If the main session is **Idle**, `TriggerTurn: true` wakes the main agent immediately to report results to the user.
     - If the main session is **Busy** streaming a chat reply, `DeliverAs: DeliverFollowUp` queues the completion receipt non-disruptively into the follow-up queue.
4. **Durable Non-Polluting Ledger (`pi.AppendEntry`)**:
   - Persists `bgworker.task` metadata entries into the main v3 Session JSONL tree without consuming LLM context tokens.

## Usage with `pi-go/pkg/sdk`

```go
b := sdk.New(sdk.Config{
    Cwd:          workDir,
    Provider:     "deepseek",
    Model:        "deepseek-chat",
    BuiltinTools: true,
    Extensions: []extensions.InlineExtension{
        bgworker.New(bgworker.Options{
            MaxConcurrency: 4,
        }),
    },
})
```

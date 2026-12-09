# `ext/fff` — Pure-Go Fast File Finder & Grep Extension for `pi-go`

`ext/fff` is a **100% pure-Go (`CGO_ENABLED=0`)** port of [FFF (`dmtrKovalenko/fff` / `@ff-labs/pi-fff`)](https://github.com/dmtrKovalenko/fff) built purely on top of `pi-go`'s upstream `pkg/extensions` API — **zero modifications or reverse dependencies in `pi-go` core**.

When mounted into a `pi-go` session (`sdk.Config` or `runtime.Options`), `ext/fff` **automatically replaces built-in `find` and `grep`** (in default `ModeOverride`) with pre-indexed, git-aware, frecency-ranked, typo-tolerant fuzzy search and definition-aware content search.

## Capabilities

1. **Drop-In Search Replacement (`ModeOverride`, default)**:
   - Registers and activates `find` and `grep` directly, overriding `pi-go`'s built-in search tools without changing core `pkg/tools` (or optionally registers `fffind` / `ffgrep` in `ModeAdditive`).
2. **Whole-Path Multi-Word Fuzzy `find`**:
   - Multi-word `AND` matching across the entire repo-relative path (`"ai auth test"` → `pkg/ai/auth_virtual_test.go`), plus 1–2 character typo & transposition tolerance (`"regsitry"` → `registry.go`, `"shcema"` → `schema.go`).
   - Weak-match noise clamping (`<= 5` items when top fuzzy score is below 50% of an exact match) + opaque cursor pagination (`cursor="1"`).
3. **Definition-Aware & Self-Healing `grep`**:
   - **Zero-Hit Automatic Fuzzy Fallback**: Plain literal `grep` queries returning 0 exact hits automatically fall back in the same turn to typo/delimiter-tolerant fuzzy grep (`[0 exact matches. Maybe you meant this?]`).
   - **Invalid Regex Graceful Fallback**: Malformed regex patterns automatically fall back to literal matching with a notice instead of failing the tool turn.
   - **`definitions_only: true` 4-Stage Pipeline**: Searches declarations first (`func`, `type`, `struct`, `interface`, `class`, `fn`, `def`, including Go receiver methods `func (r *T) Method`), progressively falling back to `references` → `fuzzy_definitions` → `fuzzy_matches`, plus broader workspace suggestions when `path` scope had 0 hits.
   - **Context Hygiene**: File-grouped output (path printed once per file), inline `[modified in git]` / `[VERY often touched file]` badges, wildcard-only regex guard (`.*`), and `cursor="fff_c1"` pagination.
4. **Git-Aware + Pure-Go Cross-Session Frecency + `read` Typo Recovery**:
   - Passively tracks `read`/`write`/`edit` frequency & recency (`~/.pi/agent/fff/frecency-go.json`), boosts git-dirty files, marks index for refresh after `bash` commands, and appends `[FFF fuzzy path suggestion — did you mean: ...]` whenever `read` encounters a missing path.

## Usage with `pi-go/pkg/sdk`

```go
b := sdk.New(sdk.Config{
    Cwd:          workDir,
    Provider:     "deepseek",
    Model:        "deepseek-chat",
    BuiltinTools: true,
    Extensions: []extensions.InlineExtension{
        fff.New(fff.Options{}), // Automatically replaces built-in `find` and `grep`!
    },
})
```

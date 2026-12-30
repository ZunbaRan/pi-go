# AGENTS.md

Instructions for developers and coding agents working in `pi-go`.

## Go Toolchain

`go.mod` is the single source of truth for the Go version (`go 1.26.5`). CI reads the version directly from `go.mod` via `actions/setup-go`.

## Local Verification Commands (CI Parity)

Run these commands from the repository root before opening or updating a pull request. They match the checks executed by `.github/workflows/ci.yml`.

### 1. Zero-CGO Unit & Integration Tests

On Linux / macOS:

```sh
CGO_ENABLED=0 go test ./...
```

On Windows (PowerShell):

```powershell
$env:CGO_ENABLED = "0"
go test ./...
```

### 2. Race Detector Tests

```sh
go test -race ./...
```

### 3. Cross-Platform CLI Builds

Verify all 6 supported OS/architecture targets compile cleanly with `CGO_ENABLED=0`:

```sh
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build ./cmd/pi-go
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build ./cmd/pi-go
CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go build ./cmd/pi-go
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build ./cmd/pi-go
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./cmd/pi-go
CGO_ENABLED=0 GOOS=windows GOARCH=arm64 go build ./cmd/pi-go
```

## Guardrails

- Do not skip, disable, or weaken any existing test suites (including adversarial and stress tests under `pkg/tools`, `ext/fff`, and `ext/subagent`).
- Keep `pi-go` pure Go (`CGO_ENABLED=0`) for all standard builds and tests.
- `agent-lite/app/go.mod` embeds `pi-go` via a local replace directive; avoid breaking exported package APIs without coordinating downstream changes.

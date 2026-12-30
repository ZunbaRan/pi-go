package ai

import (
	"context"
	"crypto/sha256"
	"os"
	"os/exec"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	configCommandTimeout = 5 * time.Second
	// Successful output is reused briefly because listing models resolves every provider's
	// key repeatedly; failures are held only long enough to stop a burst of retries.
	configCommandTTL        = 30 * time.Second
	configCommandFailureTTL = 3 * time.Second
)

type configCommandResult struct {
	mu      sync.Mutex // held while the command runs, so concurrent callers share one run
	value   string
	expires time.Time
}

var (
	configCommandMu    sync.Mutex
	configCommandCache = make(map[[sha256.Size]byte]*configCommandResult)
)

// resolveCommandValue runs a "!command" config value and returns its trimmed stdout, or "" if
// it fails or takes longer than configCommandTimeout.
func resolveCommandValue(command string, env map[string]string) string {
	extraEnv := make([]string, 0, len(env)+1)
	for k, v := range env {
		extraEnv = append(extraEnv, k+"="+v)
	}
	sort.Strings(extraEnv)
	// The environment can hold secrets, so it is only kept hashed.
	key := sha256.Sum256([]byte(command + "\x00" + strings.Join(extraEnv, "\x00")))

	now := time.Now()
	configCommandMu.Lock()
	for k, r := range configCommandCache {
		if k != key && r.mu.TryLock() {
			if now.After(r.expires) {
				delete(configCommandCache, k)
			}
			r.mu.Unlock()
		}
	}
	entry := configCommandCache[key]
	if entry == nil {
		entry = &configCommandResult{}
		configCommandCache[key] = entry
	}
	configCommandMu.Unlock()

	entry.mu.Lock()
	defer entry.mu.Unlock()
	if time.Now().Before(entry.expires) {
		return entry.value
	}
	value, err := runConfigCommand(command, extraEnv)
	ttl := configCommandTTL
	if err != nil || value == "" {
		value, ttl = "", configCommandFailureTTL
	}
	entry.value = value
	entry.expires = time.Now().Add(ttl)
	return value
}

func runConfigCommand(command string, extraEnv []string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), configCommandTimeout)
	defer cancel()
	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		if bashPath, err := exec.LookPath("bash.exe"); err == nil && !strings.Contains(strings.ToLower(bashPath), `\windowsapps\`) {
			const runner = `: "${PI_BASH_COMMAND?pi: the command was not passed in PI_BASH_COMMAND}"; eval -- "unset PI_BASH_COMMAND; $PI_BASH_COMMAND"`
			cmd = exec.CommandContext(ctx, bashPath, "-c", runner)
			extraEnv = append(extraEnv, "PI_BASH_COMMAND="+command)
		} else {
			cmd = exec.CommandContext(ctx, "cmd.exe", "/d", "/s", "/c", command)
		}
	} else {
		cmd = exec.CommandContext(ctx, "sh", "-c", command)
	}
	if len(extraEnv) > 0 {
		cmd.Env = append(os.Environ(), extraEnv...)
	}
	// Do not wait on grandchildren that keep stdout open after the shell is gone.
	cmd.WaitDelay = 250 * time.Millisecond
	out, err := cmd.Output()
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

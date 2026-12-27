//go:build !(darwin || dragonfly || freebsd || linux || netbsd || openbsd)

package ai

import (
	"context"
	"os"
	"time"
)

// staleAuthLock is how old a lock file must be before it is assumed to belong to a dead process.
const staleAuthLock = 2 * time.Minute

// lockAuthFile takes an advisory lock by creating path exclusively and removing it on release.
func lockAuthFile(ctx context.Context, path string) (func(), error) {
	for {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			_ = f.Close()
			return func() { _ = os.Remove(path) }, nil
		}
		// Windows reports a file that is being deleted as a permission error.
		if !os.IsExist(err) && !os.IsPermission(err) {
			return nil, err
		}
		if fi, serr := os.Stat(path); serr == nil && time.Since(fi.ModTime()) > staleAuthLock {
			_ = os.Remove(path)
			continue
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(15 * time.Millisecond):
		}
	}
}

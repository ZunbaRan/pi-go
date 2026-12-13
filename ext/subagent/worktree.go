package subagent

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// WorktreeInfo records the isolated Git worktree state associated with a subagent run.
type WorktreeInfo struct {
	RepoRoot     string   `json:"repoRoot"`
	Path         string   `json:"path"`
	BaseRef      string   `json:"baseRef"`
	BaseCommit   string   `json:"baseCommit"`
	HeadCommit   string   `json:"headCommit,omitempty"`
	Dirty        bool     `json:"dirty"`
	ChangedFiles []string `json:"changedFiles,omitempty"`
	DiffStat     string   `json:"diffStat,omitempty"`
	Cleaned      bool     `json:"cleaned,omitempty"`
}

func validateBaseRef(ref string) (string, error) {
	r := strings.TrimSpace(ref)
	if r == "" {
		return "HEAD", nil
	}
	if strings.HasPrefix(r, "-") {
		return "", fmt.Errorf("invalid baseRef %q", ref)
	}
	if strings.ContainsAny(r, " \t\r\n~^:?*[\\") || strings.Contains(r, "..") {
		return "", fmt.Errorf("unsupported baseRef %q (use HEAD or a named branch/tag ref)", ref)
	}
	return r, nil
}

func allocateWorktree(ctx context.Context, cwd, worktreeRoot, runID, baseRef string) (*WorktreeInfo, error) {
	ref, err := validateBaseRef(baseRef)
	if err != nil {
		return nil, err
	}
	repoRoot, err := gitOutput(ctx, cwd, "rev-parse", "--show-toplevel")
	if err != nil {
		return nil, fmt.Errorf("worktree isolation requires a Git repository (%s): %w", cwd, err)
	}
	baseCommit, err := gitOutput(ctx, repoRoot, "rev-parse", "--verify", ref+"^{commit}")
	if err != nil {
		return nil, fmt.Errorf("resolving baseRef %q in %s: %w", ref, repoRoot, err)
	}

	if err := os.MkdirAll(worktreeRoot, 0o755); err != nil {
		return nil, err
	}
	wtPath := filepath.Join(worktreeRoot, runID)
	_ = os.RemoveAll(wtPath)

	if _, err := gitOutput(ctx, repoRoot, "worktree", "add", "--detach", wtPath, baseCommit); err != nil {
		return nil, fmt.Errorf("creating git worktree at %s: %w", wtPath, err)
	}

	return &WorktreeInfo{
		RepoRoot:   repoRoot,
		Path:       wtPath,
		BaseRef:    ref,
		BaseCommit: baseCommit,
		HeadCommit: baseCommit,
	}, nil
}

func inspectWorktree(ctx context.Context, info *WorktreeInfo) {
	if info == nil || info.Path == "" {
		return
	}
	if _, err := os.Stat(info.Path); err != nil {
		return
	}
	if head, err := gitOutput(ctx, info.Path, "rev-parse", "HEAD"); err == nil && head != "" {
		info.HeadCommit = head
	}
	statusOut, err := gitOutputRaw(ctx, info.Path, "status", "--porcelain")
	if err == nil {
		var files []string
		for _, line := range strings.Split(statusOut, "\n") {
			if len(line) >= 4 {
				f := strings.TrimSpace(line[3:])
				if f != "" {
					files = append(files, f)
				}
			}
		}
		info.ChangedFiles = files
		info.Dirty = len(files) > 0 || (info.HeadCommit != "" && info.HeadCommit != info.BaseCommit)
	}
	if statOut, err := gitOutput(ctx, info.Path, "diff", "--stat", info.BaseCommit); err == nil && statOut != "" {
		info.DiffStat = statOut
	}
}

func removeWorktree(ctx context.Context, info *WorktreeInfo, force bool) error {
	if info == nil || info.Path == "" {
		return errors.New("run has no managed git worktree")
	}
	if info.Cleaned {
		return nil
	}
	inspectWorktree(ctx, info)
	if info.Dirty && !force {
		return fmt.Errorf("worktree %s has uncommitted or unmerged changes (%d changed files); inspect/apply changes first or pass force=true to discard", info.Path, len(info.ChangedFiles))
	}
	args := []string{"worktree", "remove"}
	if force {
		args = append(args, "--force")
	}
	args = append(args, info.Path)
	if _, err := gitOutput(ctx, info.RepoRoot, args...); err != nil {
		if force {
			_ = os.RemoveAll(info.Path)
			_, _ = gitOutput(ctx, info.RepoRoot, "worktree", "prune")
		} else {
			return err
		}
	}
	info.Cleaned = true
	return nil
}

func gitOutput(ctx context.Context, dir string, args ...string) (string, error) {
	out, err := gitOutputRaw(ctx, dir, args...)
	return strings.TrimSpace(out), err
}

func gitOutputRaw(ctx context.Context, dir string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, "git", args...)
	cmd.Dir = dir
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return "", fmt.Errorf("git %s: %s", strings.Join(args, " "), msg)
	}
	return stdout.String(), nil
}

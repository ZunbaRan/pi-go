// Live Antigravity quota via the official `agy usage` command.
//
// Adapted from Alma (server-go/internal/acproutes/acproutes.go: ReadAgyUsage,
// ParseAgyUsage). Copyright (c) 2025-2026 yetone. Licensed under the MIT
// License.

package acp

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"
)

const (
	// QuotaWindowFiveHour and QuotaWindowWeekly are the normalized window
	// names of the two rolling limits `agy usage` reports.
	QuotaWindowFiveHour = "fiveHour"
	QuotaWindowWeekly   = "weekly"

	defaultQuotaTimeout = 20 * time.Second
)

// QuotaBucket is one row of `agy usage`: a model group's allowance within one
// rolling window.
type QuotaBucket struct {
	// Group is the model group the allowance covers (the first column).
	Group string `json:"group"`
	// Window is "fiveHour", "weekly", or agy's own label for any other window.
	Window string `json:"window"`
	// Label is the window label exactly as agy printed it.
	Label string `json:"label,omitempty"`
	// UsedPercent and RemainingPercent are within [0, 100] and sum to 100.
	UsedPercent      float64 `json:"usedPercent"`
	RemainingPercent float64 `json:"remainingPercent"`
	// ResetsAt is when the window resets (UTC); nil when agy prints none.
	ResetsAt *time.Time `json:"resetsAt,omitempty"`
}

// QuotaSnapshot is the parsed output of one `agy usage` run.
type QuotaSnapshot struct {
	// Buckets holds every row in the order agy printed them.
	Buckets []QuotaBucket `json:"buckets"`
	// FiveHour and Weekly are the most constrained (least remaining) bucket
	// of each window, nil when agy reported none.
	FiveHour *QuotaBucket `json:"fiveHour,omitempty"`
	Weekly   *QuotaBucket `json:"weekly,omitempty"`
	// FetchedAt is when the snapshot was taken (zero for ParseUsageOutput).
	FetchedAt time.Time `json:"fetchedAt"`
}

var (
	quotaPercentRe  = regexp.MustCompile(`^(\d+(?:\.\d+)?)\s*%$`)
	quotaFiveHourRe = regexp.MustCompile(`(?i)five\s*-?\s*hour|\b5\s*-?\s*h(?:ours?|rs?)?\b`)
	quotaWeekRe     = regexp.MustCompile(`(?i)week`)
	quotaColumnsRe  = regexp.MustCompile(`\s{2,}`)
)

var quotaResetLayouts = []string{
	time.RFC3339Nano,
	time.RFC3339,
	"2006-01-02T15:04:05",
	"2006-01-02 15:04:05",
	"2006-01-02",
}

func parseQuotaReset(s string) *time.Time {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	for _, layout := range quotaResetLayouts {
		if t, err := time.Parse(layout, s); err == nil {
			if t.Unix() <= 0 {
				return nil
			}
			u := t.UTC()
			return &u
		}
	}
	return nil
}

func splitQuotaColumns(line string) []string {
	var raw []string
	if strings.Contains(line, "\t") {
		raw = strings.Split(line, "\t")
	} else {
		raw = quotaColumnsRe.Split(strings.TrimSpace(line), -1)
	}
	cols := make([]string, len(raw))
	for i, c := range raw {
		cols[i] = strings.TrimSpace(c)
	}
	return cols
}

// ParseUsageOutput parses the table `agy usage` prints: one bucket per
// tab-separated row of `group, window label, remaining %, [reset time]`.
// Rows without a percentage (headers, notes) are skipped. It returns an
// error when the output holds no quota row at all.
func ParseUsageOutput(raw string) (QuotaSnapshot, error) {
	snap := QuotaSnapshot{Buckets: []QuotaBucket{}}
	for _, line := range strings.Split(StripANSI(raw), "\n") {
		line = strings.TrimSuffix(line, "\r")
		cols := splitQuotaColumns(line)
		if len(cols) < 3 || cols[0] == "" {
			continue
		}
		m := quotaPercentRe.FindStringSubmatch(cols[2])
		if m == nil {
			continue
		}
		pct, err := strconv.ParseFloat(m[1], 64)
		if err != nil {
			continue
		}
		remaining := math.Max(0, math.Min(100, pct))
		label := cols[1]
		window := label
		if quotaFiveHourRe.MatchString(label) {
			window = QuotaWindowFiveHour
		} else if quotaWeekRe.MatchString(label) {
			window = QuotaWindowWeekly
		}
		bucket := QuotaBucket{
			Group:            cols[0],
			Window:           window,
			Label:            label,
			UsedPercent:      100 - remaining,
			RemainingPercent: remaining,
		}
		if len(cols) > 3 {
			bucket.ResetsAt = parseQuotaReset(cols[3])
		}
		snap.Buckets = append(snap.Buckets, bucket)
	}
	if len(snap.Buckets) == 0 {
		return snap, errors.New("no quota in agy usage output")
	}
	for i := range snap.Buckets {
		b := snap.Buckets[i]
		switch b.Window {
		case QuotaWindowFiveHour:
			if snap.FiveHour == nil || b.RemainingPercent < snap.FiveHour.RemainingPercent {
				cp := b
				snap.FiveHour = &cp
			}
		case QuotaWindowWeekly:
			if snap.Weekly == nil || b.RemainingPercent < snap.Weekly.RemainingPercent {
				cp := b
				snap.Weekly = &cp
			}
		}
	}
	return snap, nil
}

// QueryQuota runs the official `agy usage` command and parses its 5-hour and
// weekly windows. No token is read: the CLI reports its own account's quota.
// The helper runs with AGY_CLI_DISABLE_AUTO_UPDATE=true and a 20s timeout
// (or ctx's deadline, whichever is sooner).
func QueryQuota(ctx context.Context, opts AuthOptions) (QuotaSnapshot, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	bin, err := DiscoverBinary(opts.BinaryPath, opts.Env)
	if err != nil {
		return QuotaSnapshot{}, err
	}
	runCtx, cancel := context.WithTimeout(ctx, defaultQuotaTimeout)
	defer cancel()

	isolated := strings.TrimSpace(opts.ProfileDir) != ""
	args := append([]string{"usage"}, BuildProfileArgs(opts.ProfileDir)...)
	cmd := exec.CommandContext(runCtx, bin, args...)
	cmd.Env = BuildChildEnv(os.Environ(), opts.ExtraEnv, isolated, true)
	hideChildWindow(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	cmd.WaitDelay = 2 * time.Second
	runErr := cmd.Run()

	snap, parseErr := ParseUsageOutput(stdout.String())
	if parseErr == nil {
		snap.FetchedAt = time.Now().UTC()
		return snap, nil
	}
	if ctx.Err() != nil {
		return QuotaSnapshot{}, ctx.Err()
	}
	if runCtx.Err() != nil {
		return QuotaSnapshot{}, fmt.Errorf("`agy usage` timed out after %s", defaultQuotaTimeout)
	}
	why := redactedTail(stderr.String(), 1, 400)
	switch {
	case why != "":
		return QuotaSnapshot{}, fmt.Errorf("`agy usage` failed: %s", why)
	case runErr != nil:
		return QuotaSnapshot{}, fmt.Errorf("`agy usage` failed: %w", runErr)
	default:
		return QuotaSnapshot{}, parseErr
	}
}

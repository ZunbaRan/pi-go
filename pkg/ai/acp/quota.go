// Live Antigravity quota via the official `agy usage` command (global profile)
// and short-lived `agy acp` `/usage` prompts (isolated named profiles).
//
// Adapted from Alma (server-go/internal/acproutes/acproutes.go: ReadAgyUsage,
// ParseAgyUsage). Copyright (c) 2025-2026 yetone. Licensed under the MIT
// License.

package acp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"sync"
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
	// Group is the model group the allowance covers (e.g. "Gemini Models",
	// "Claude and GPT models").
	Group string `json:"group"`
	// Window is "fiveHour", "weekly", or agy's own label for any other window.
	Window string `json:"window"`
	// Label is the window label as agy printed or named it.
	Label string `json:"label,omitempty"`
	// UsedPercent and RemainingPercent are within [0, 100] and sum to 100.
	UsedPercent      float64 `json:"usedPercent"`
	RemainingPercent float64 `json:"remainingPercent"`
	// ResetsAt is when the window resets (UTC); nil when agy prints none.
	ResetsAt *time.Time `json:"resetsAt,omitempty"`
}

// QuotaSnapshot is the parsed output of one `agy usage` or ACP `/usage` run.
type QuotaSnapshot struct {
	// Buckets holds every uncollapsed model-group bucket in the order agy
	// reported them.
	Buckets []QuotaBucket `json:"buckets"`
	// FiveHour and Weekly are the most constrained (least remaining) bucket
	// of each window, nil when agy reported none.
	FiveHour *QuotaBucket `json:"fiveHour,omitempty"`
	Weekly   *QuotaBucket `json:"weekly,omitempty"`
	// Summary holds non-percentage plan/quota messaging for accounts without
	// consumer rolling percentage windows (e.g. Google Workspace "Gemini Teams
	// Quota", "Workspace AI Credits", PAYG, or "quota info unavailable").
	Summary string `json:"summary,omitempty"`
	// FetchedAt is when the snapshot was taken (zero for pure parse helpers).
	FetchedAt time.Time `json:"fetchedAt"`
}

var (
	quotaPercentRe       = regexp.MustCompile(`^(\d+(?:\.\d+)?)\s*%$`)
	quotaBulletPctRe     = regexp.MustCompile(`^(\d+(?:\.\d+)?)\s*%(?:\s*(?:\((?:resets?\s*(?:at\s+|on\s+|in\s+)?)?([^)]+)\)|[·\-–—]\s*resets?\s*(?:at\s+|on\s+)?(.+)|\s+resets?\s*(?:at\s+|on\s+)?(.+)))?$`)
	quotaHeadingRe       = regexp.MustCompile(`^#{1,6}\s+(.+)$`)
	quotaBoldBulletRe    = regexp.MustCompile(`^\*\*(.+?)\*\*\s*:?\s*(.*)$`)
	quotaTableSepCellRe  = regexp.MustCompile(`^:?-{2,}:?$`)
	quotaFiveHourRe      = regexp.MustCompile(`(?i)five\s*-?\s*hour|\b5\s*-?\s*h(?:ours?|rs?)?\b`)
	quotaWeekRe          = regexp.MustCompile(`(?i)week`)
	quotaColumnsRe       = regexp.MustCompile(`\s{2,}`)
	quotaSpinnerPrefixRe = regexp.MustCompile(`(?i)^[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏\s]*fetching\s+usage\.{0,3}$`)
)

var quotaResetLayouts = []string{
	time.RFC3339Nano,
	time.RFC3339,
	"2006-01-02 15:04:05 MST",
	"2006-01-02 15:04 MST",
	"2006-01-02T15:04:05",
	"2006-01-02 15:04:05",
	"2006-01-02 15:04",
	"2006-01-02",
}

func parseQuotaReset(s string) *time.Time {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(strings.TrimPrefix(s, "resets "), "Resets ")
	s = strings.TrimPrefix(strings.TrimPrefix(s, "at "), "on ")
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	for _, layout := range quotaResetLayouts {
		if t, err := time.Parse(layout, s); err == nil {
			u := t.UTC()
			if u.Year() <= 1971 {
				return nil
			}
			return &u
		}
	}
	return nil
}

func normalizeQuotaWindow(window, label string) (normWindow, cleanLabel string) {
	w := strings.TrimSpace(window)
	l := strings.TrimSpace(label)
	cleanLabel = firstNonEmptyStr(l, w)
	check := func(s string) string {
		low := strings.ToLower(strings.TrimSpace(s))
		switch low {
		case "5h", "fivehour", "five_hour", "five-hour":
			return QuotaWindowFiveHour
		case "weekly", "week", "1w":
			return QuotaWindowWeekly
		}
		if quotaFiveHourRe.MatchString(s) {
			return QuotaWindowFiveHour
		}
		if quotaWeekRe.MatchString(s) {
			return QuotaWindowWeekly
		}
		return ""
	}
	if nw := check(w); nw != "" {
		return nw, cleanLabel
	}
	if nw := check(l); nw != "" {
		return nw, cleanLabel
	}
	return firstNonEmptyStr(w, cleanLabel), cleanLabel
}

func makeQuotaBucket(group, windowOrLabel string, pct float64, resetRaw string) QuotaBucket {
	remaining := math.Max(0, math.Min(100, pct))
	normWin, lbl := normalizeQuotaWindow("", windowOrLabel)
	return QuotaBucket{
		Group:            strings.TrimSpace(group),
		Window:           normWin,
		Label:            lbl,
		UsedPercent:      100 - remaining,
		RemainingPercent: remaining,
		ResetsAt:         parseQuotaReset(resetRaw),
	}
}

func populateQuotaSummaryWindows(snap *QuotaSnapshot) {
	if snap == nil {
		return
	}
	snap.FiveHour = nil
	snap.Weekly = nil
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

func isQuotaTableHeader(cols []string) bool {
	if len(cols) < 2 {
		return false
	}
	c0 := strings.ToLower(strings.Trim(strings.TrimSpace(cols[0]), "*"))
	c1 := strings.ToLower(strings.Trim(strings.TrimSpace(cols[1]), "*"))
	switch c0 {
	case "model group", "model groups", "group", "models", "model", "category", "bucket":
		switch c1 {
		case "window", "limit", "remaining", "quota", "allowance", "period", "status":
			return true
		}
	}
	return false
}

func isMarkdownTableSeparator(cells []string) bool {
	if len(cells) == 0 {
		return false
	}
	for _, c := range cells {
		if !quotaTableSepCellRe.MatchString(strings.TrimSpace(c)) {
			return false
		}
	}
	return true
}

func parsePercentCell(s string) (float64, bool) {
	m := quotaPercentRe.FindStringSubmatch(strings.TrimSpace(strings.Trim(s, "*")))
	if m == nil {
		return 0, false
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v, true
}

func parseBulletPercentAndReset(rhs string) (pct float64, resetStr string, ok bool) {
	m := quotaBulletPctRe.FindStringSubmatch(strings.TrimSpace(rhs))
	if m == nil {
		return 0, "", false
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, "", false
	}
	resetStr = firstNonEmptyStr(strings.TrimSpace(m[2]), firstNonEmptyStr(strings.TrimSpace(m[3]), strings.TrimSpace(m[4])))
	return v, resetStr, true
}

func isNonPercentQuotaSummaryText(s string) bool {
	low := strings.ToLower(strings.TrimSpace(s))
	if low == "" || quotaSpinnerPrefixRe.MatchString(low) || isACPAuthMessage(low) {
		return false
	}
	for _, kw := range []string{
		"teams quota",
		"gemini teams",
		"google workspace",
		"workspace ai",
		"team standard",
		"team premium",
		"ai credits",
		"credits remaining",
		"credit balance",
		"pay-as-you-go",
		"pay as you go",
		"payg",
		"quota info unavailable",
		"quota information unavailable",
		"quota unavailable",
		"no quota limits",
		"no personal quota",
		"unlimited quota",
		"api key",
		"vertex ai",
		"agent platform",
		"enterprise",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func isGenericConsumerUsageBoilerplate(s string) bool {
	low := strings.ToLower(strings.TrimSpace(s))
	return strings.HasPrefix(low, "within each group, models share a weekly limit") ||
		strings.HasPrefix(low, "models within this group:")
}

func appendUniqueSummary(list []string, item string) []string {
	item = strings.TrimSpace(strings.Join(strings.Fields(item), " "))
	if item == "" || quotaSpinnerPrefixRe.MatchString(item) || isGenericConsumerUsageBoilerplate(item) {
		return list
	}
	for _, existing := range list {
		if strings.EqualFold(existing, item) || strings.Contains(strings.ToLower(existing), strings.ToLower(item)) {
			return list
		}
	}
	return append(list, item)
}

type usageJSONEnvelope struct {
	Status   string           `json:"status"`
	Response string           `json:"response"`
	Error    json.RawMessage  `json:"error"`
	Message  string           `json:"message"`
	Summary  string           `json:"summary"`
	Plan     string           `json:"plan"`
	Groups   []usageJSONGroup `json:"groups"`
	Data     *usageJSONData   `json:"data"`
	Command  *struct {
		Name string         `json:"name"`
		Data *usageJSONData `json:"data"`
	} `json:"command"`
}

type usageJSONData struct {
	Description string           `json:"description"`
	Summary     string           `json:"summary"`
	Message     string           `json:"message"`
	Plan        string           `json:"plan"`
	Tier        string           `json:"tier"`
	Status      string           `json:"status"`
	Groups      []usageJSONGroup `json:"groups"`
}

type usageJSONGroup struct {
	ID          string            `json:"id"`
	Name        string            `json:"name"`
	Group       string            `json:"group"`
	Description string            `json:"description"`
	Summary     string            `json:"summary"`
	Status      string            `json:"status"`
	Buckets     []usageJSONBucket `json:"buckets"`
}

type usageJSONBucket struct {
	ID                string   `json:"id"`
	Name              string   `json:"name"`
	Label             string   `json:"label"`
	Description       string   `json:"description"`
	Window            string   `json:"window"`
	RemainingFraction *float64 `json:"remaining_fraction"`
	RemainingPercent  *float64 `json:"remaining_percent"`
	ResetTime         string   `json:"reset_time"`
	ResetsAt          string   `json:"resets_at"`
	Summary           string   `json:"summary"`
	Status            string   `json:"status"`
}

func extractJSONObjectBytes(raw []byte) ([]byte, error) {
	cleaned := bytes.TrimSpace([]byte(StripANSI(string(raw))))
	if len(cleaned) == 0 {
		return nil, errors.New("empty agy usage JSON output")
	}
	if cleaned[0] == '{' {
		return cleaned, nil
	}
	// Strip any leading terminal spinner frames (`\r...`) before the JSON object.
	if idx := bytes.IndexByte(cleaned, '{'); idx >= 0 {
		cand := bytes.TrimSpace(cleaned[idx:])
		if len(cand) > 0 && cand[len(cand)-1] == '}' {
			return cand, nil
		}
	}
	return nil, errors.New("agy usage output is not JSON")
}

func decodeUsageJSONError(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) || bytes.Equal(trimmed, []byte(`""`)) {
		return ""
	}
	var s string
	if json.Unmarshal(trimmed, &s) == nil {
		return strings.TrimSpace(s)
	}
	var obj struct {
		Message string `json:"message"`
		Error   string `json:"error"`
	}
	if json.Unmarshal(trimmed, &obj) == nil {
		return firstNonEmptyStr(strings.TrimSpace(obj.Message), strings.TrimSpace(obj.Error))
	}
	return string(trimmed)
}

// ParseUsageJSON parses the structured JSON emitted by `agy usage --json`
// (`command.data.groups[].buckets[]` or top-level `groups[]`). Every percentage
// bucket is preserved uncollapsed in snap.Buckets. When an account reports no
// consumer percentage buckets (e.g. Google Workspace Gemini Teams Quota,
// Workspace AI Credits, PAYG, or omitted/null remaining_fraction), snap.Summary
// is populated without inventing fake percentages.
func ParseUsageJSON(raw []byte) (QuotaSnapshot, error) {
	snap := QuotaSnapshot{Buckets: []QuotaBucket{}}
	jsonBytes, err := extractJSONObjectBytes(raw)
	if err != nil {
		return snap, err
	}
	var env usageJSONEnvelope
	if err := json.Unmarshal(jsonBytes, &env); err != nil {
		return snap, fmt.Errorf("parsing agy usage JSON: %w", err)
	}
	if errMsg := decodeUsageJSONError(env.Error); errMsg != "" {
		return snap, fmt.Errorf("agy usage error: %s", RedactSecrets(errMsg))
	}
	if st := strings.ToUpper(strings.TrimSpace(env.Status)); st == "ERROR" || st == "FAILED" || st == "FAILURE" {
		why := firstNonEmptyStr(strings.TrimSpace(env.Message), strings.TrimSpace(env.Response))
		if why == "" {
			why = st
		}
		return snap, fmt.Errorf("agy usage failed: %s", RedactSecrets(why))
	}

	var data usageJSONData
	if env.Command != nil && env.Command.Data != nil {
		data = *env.Command.Data
	} else if env.Data != nil {
		data = *env.Data
	}
	if len(data.Groups) == 0 && len(env.Groups) > 0 {
		data.Groups = env.Groups
	}

	var summaryParts []string
	sawNullFractionBucket := false

	for _, g := range data.Groups {
		groupName := firstNonEmptyStr(strings.TrimSpace(g.Name), firstNonEmptyStr(strings.TrimSpace(g.Group), strings.TrimSpace(g.ID)))
		if len(g.Buckets) == 0 {
			note := groupName
			if extra := firstNonEmptyStr(strings.TrimSpace(g.Summary), firstNonEmptyStr(strings.TrimSpace(g.Status), strings.TrimSpace(g.Description))); extra != "" && !isGenericConsumerUsageBoilerplate(extra) {
				if note != "" && !strings.EqualFold(note, extra) {
					note = note + " (" + extra + ")"
				} else {
					note = extra
				}
			}
			summaryParts = appendUniqueSummary(summaryParts, note)
			continue
		}

		for _, b := range g.Buckets {
			var pct float64
			hasPct := false
			if b.RemainingFraction != nil && !math.IsNaN(*b.RemainingFraction) && !math.IsInf(*b.RemainingFraction, 0) {
				hasPct = true
				pct = math.Max(0, math.Min(100, *b.RemainingFraction*100))
			} else if b.RemainingPercent != nil && !math.IsNaN(*b.RemainingPercent) && !math.IsInf(*b.RemainingPercent, 0) {
				hasPct = true
				pct = math.Max(0, math.Min(100, *b.RemainingPercent))
			}
			if hasPct {
				normWin, lbl := normalizeQuotaWindow(b.Window, firstNonEmptyStr(b.Name, b.Label))
				resetRaw := firstNonEmptyStr(b.ResetTime, b.ResetsAt)
				snap.Buckets = append(snap.Buckets, QuotaBucket{
					Group:            groupName,
					Window:           normWin,
					Label:            lbl,
					UsedPercent:      100 - pct,
					RemainingPercent: pct,
					ResetsAt:         parseQuotaReset(resetRaw),
				})
				continue
			}

			// Bucket has no remaining_fraction: record non-percentage summary info.
			sawNullFractionBucket = true
			bTitle := firstNonEmptyStr(strings.TrimSpace(b.Summary), firstNonEmptyStr(strings.TrimSpace(b.Status), firstNonEmptyStr(strings.TrimSpace(b.Description), firstNonEmptyStr(strings.TrimSpace(b.Name), strings.TrimSpace(b.Label)))))
			switch {
			case groupName != "" && bTitle != "" && !strings.EqualFold(groupName, bTitle):
				summaryParts = appendUniqueSummary(summaryParts, groupName+" · "+bTitle)
			case groupName != "":
				summaryParts = appendUniqueSummary(summaryParts, groupName)
			case bTitle != "":
				summaryParts = appendUniqueSummary(summaryParts, bTitle)
			}
		}
	}

	explicitSummary := firstNonEmptyStr(
		strings.TrimSpace(data.Summary),
		firstNonEmptyStr(
			strings.TrimSpace(env.Summary),
			firstNonEmptyStr(strings.TrimSpace(data.Plan), firstNonEmptyStr(strings.TrimSpace(env.Plan), strings.TrimSpace(data.Tier))),
		),
	)

	if len(snap.Buckets) > 0 {
		populateQuotaSummaryWindows(&snap)
		snap.Summary = explicitSummary
		return snap, nil
	}

	// No percentage buckets in `groups`. If `groups` was absent and `response`
	// holds text rows (or a text summary), delegate to ParseUsageOutput first.
	respTrim := strings.TrimSpace(StripANSI(env.Response))
	if isACPAuthMessage(strings.ToLower(respTrim)) || isACPAuthMessage(strings.ToLower(env.Message)) {
		return snap, errors.New("not signed in to agy")
	}
	if len(data.Groups) == 0 && respTrim != "" {
		if textSnap, tErr := ParseUsageOutput(respTrim); tErr == nil {
			if textSnap.Summary == "" && explicitSummary != "" {
				textSnap.Summary = explicitSummary
			}
			return textSnap, nil
		}
	}

	if explicitSummary != "" {
		summaryParts = append([]string{explicitSummary}, summaryParts...)
	}
	for _, extra := range []string{data.Message, env.Message, data.Status, respTrim, data.Description} {
		extra = strings.TrimSpace(extra)
		if extra == "" || strings.EqualFold(extra, "SUCCESS") || isGenericConsumerUsageBoilerplate(extra) {
			continue
		}
		summaryParts = appendUniqueSummary(summaryParts, extra)
	}
	summary := strings.Join(summaryParts, "; ")
	if summary == "" && (sawNullFractionBucket || len(data.Groups) > 0 || strings.EqualFold(strings.TrimSpace(env.Status), "SUCCESS")) {
		summary = "quota info unavailable"
	}
	if summary != "" {
		if isACPAuthMessage(strings.ToLower(summary)) {
			return snap, errors.New("not signed in to agy")
		}
		snap.Summary = summary
		return snap, nil
	}
	return snap, errors.New("no quota in agy usage JSON output")
}

// ParseUsageOutput parses `agy usage` TSV / space-aligned tables as well as
// `agy acp` `/usage` markdown (`### Quota` / `### Quota Limits` bullet lists
// and markdown pipe tables). When the output reports a recognized non-percentage
// plan/quota summary (e.g. Workspace Gemini Teams Quota, AI Credits, PAYG, or
// quota info unavailable), snap.Summary is populated without fake percentages.
func ParseUsageOutput(raw string) (QuotaSnapshot, error) {
	snap := QuotaSnapshot{Buckets: []QuotaBucket{}}
	var summaryParts []string
	var pendingGroupBullet string
	section := ""
	bulletGroup := ""
	sawAuthErr := false

	for _, rawLine := range strings.Split(StripANSI(raw), "\n") {
		line := strings.TrimSuffix(rawLine, "\r")
		if idx := strings.LastIndexByte(line, '\r'); idx >= 0 {
			line = line[idx+1:]
		}
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || quotaSpinnerPrefixRe.MatchString(trimmed) {
			continue
		}
		if isACPAuthMessage(strings.ToLower(trimmed)) {
			sawAuthErr = true
			continue
		}

		// Markdown section headings (e.g. `### Session`, `### Quota`, `### Quota Limits`).
		if hm := quotaHeadingRe.FindStringSubmatch(trimmed); hm != nil {
			h := strings.ToLower(strings.TrimSpace(hm[1]))
			bulletGroup = ""
			switch {
			case strings.Contains(h, "quota"), strings.Contains(h, "allowance"), strings.Contains(h, "credit"), strings.Contains(h, "plan"):
				section = "quota"
			case strings.Contains(h, "session"), strings.Contains(h, "context"), strings.Contains(h, "token"):
				section = "session"
			default:
				section = h
			}
			continue
		}
		if strings.EqualFold(trimmed, "Quota:") || strings.EqualFold(trimmed, "Quota Limits:") {
			section = "quota"
			bulletGroup = ""
			continue
		}
		if section == "session" {
			continue
		}

		// 1. Markdown pipe table rows (`| Gemini Models | 5-hour | 85% | ... |`).
		if strings.HasPrefix(trimmed, "|") && strings.Count(trimmed, "|") >= 2 {
			rawCells := strings.Split(strings.Trim(trimmed, "|"), "|")
			cells := make([]string, len(rawCells))
			for i, c := range rawCells {
				cells[i] = strings.TrimSpace(strings.Trim(strings.TrimSpace(c), "*"))
			}
			if isMarkdownTableSeparator(cells) || isQuotaTableHeader(cells) {
				continue
			}
			if len(cells) >= 3 {
				if pct, ok := parsePercentCell(cells[2]); ok {
					reset := ""
					if len(cells) > 3 {
						reset = cells[3]
					}
					snap.Buckets = append(snap.Buckets, makeQuotaBucket(cells[0], cells[1], pct, reset))
					continue
				}
				joined := strings.Join(cells, " ")
				if section == "quota" || isNonPercentQuotaSummaryText(joined) {
					var nonEmpty []string
					for _, c := range cells {
						if c != "" {
							nonEmpty = append(nonEmpty, c)
						}
					}
					summaryParts = appendUniqueSummary(summaryParts, strings.Join(nonEmpty, " · "))
					continue
				}
			} else if len(cells) == 2 {
				if pct, ok := parsePercentCell(cells[1]); ok {
					snap.Buckets = append(snap.Buckets, makeQuotaBucket(bulletGroup, cells[0], pct, ""))
					continue
				}
				if section == "quota" || isNonPercentQuotaSummaryText(cells[0]+" "+cells[1]) {
					summaryParts = appendUniqueSummary(summaryParts, cells[0]+": "+cells[1])
					continue
				}
			}
		}

		// 2. ACP `/usage` markdown bullet lines (`- **Gemini Models**` / `  - Weekly Limit Remaining: 85% (resets ...)`).
		if strings.HasPrefix(trimmed, "- ") || strings.HasPrefix(trimmed, "* ") {
			indent := len(line) - len(strings.TrimLeft(line, " \t"))
			body := strings.TrimSpace(trimmed[2:])
			if bm := quotaBoldBulletRe.FindStringSubmatch(body); bm != nil {
				grp := strings.TrimSpace(bm[1])
				rest := strings.TrimSpace(bm[2])
				if rest == "" {
					if pendingGroupBullet != "" {
						summaryParts = appendUniqueSummary(summaryParts, pendingGroupBullet)
					}
					bulletGroup = grp
					if section == "quota" || isNonPercentQuotaSummaryText(grp) {
						pendingGroupBullet = grp
					} else {
						pendingGroupBullet = ""
					}
					continue
				}
				if pct, resetStr, ok := parseBulletPercentAndReset(rest); ok {
					pendingGroupBullet = ""
					snap.Buckets = append(snap.Buckets, makeQuotaBucket("", grp, pct, resetStr))
					continue
				}
				if section == "quota" || isNonPercentQuotaSummaryText(grp+" "+rest) {
					pendingGroupBullet = ""
					summaryParts = appendUniqueSummary(summaryParts, grp+": "+rest)
				}
				continue
			}

			if lhs, rhs, hasColon := strings.Cut(body, ":"); hasColon {
				lhs = strings.TrimSpace(strings.Trim(strings.TrimSpace(lhs), "*"))
				rhs = strings.TrimSpace(rhs)
				if pct, resetStr, ok := parseBulletPercentAndReset(rhs); ok {
					pendingGroupBullet = ""
					grp := ""
					winLbl := lhs
					if indent >= 2 && bulletGroup != "" {
						grp = bulletGroup
					} else if g, w, cut := strings.Cut(lhs, " · "); cut && g != "" && w != "" {
						grp, winLbl = strings.TrimSpace(g), strings.TrimSpace(w)
					} else {
						grp = bulletGroup
					}
					snap.Buckets = append(snap.Buckets, makeQuotaBucket(grp, winLbl, pct, resetStr))
					continue
				}
				if section == "quota" || isNonPercentQuotaSummaryText(lhs+" "+rhs) {
					pendingGroupBullet = ""
					note := lhs + ": " + rhs
					if indent >= 2 && bulletGroup != "" {
						note = bulletGroup + " · " + note
					}
					summaryParts = appendUniqueSummary(summaryParts, note)
					continue
				}
			}

			cleanBody := strings.TrimSpace(strings.Trim(body, "*"))
			if section == "quota" || isNonPercentQuotaSummaryText(cleanBody) {
				pendingGroupBullet = ""
				summaryParts = appendUniqueSummary(summaryParts, cleanBody)
			}
			continue
		}

		// 3. `agy usage` TSV or 2+-space-aligned table rows.
		cols := splitQuotaColumns(line)
		if len(cols) >= 3 && cols[0] != "" {
			if isQuotaTableHeader(cols) {
				continue
			}
			if pct, ok := parsePercentCell(cols[2]); ok {
				reset := ""
				if len(cols) > 3 {
					reset = cols[3]
				}
				snap.Buckets = append(snap.Buckets, makeQuotaBucket(cols[0], cols[1], pct, reset))
				continue
			}
			joined := strings.Join(cols, " ")
			if section == "quota" || isNonPercentQuotaSummaryText(joined) {
				var nonEmpty []string
				for _, c := range cols {
					if c != "" {
						nonEmpty = append(nonEmpty, c)
					}
				}
				summaryParts = appendUniqueSummary(summaryParts, strings.Join(nonEmpty, " · "))
				continue
			}
		}

		// 4. Standalone non-percentage quota summary lines.
		if !isQuotaTableHeader(cols) && (section == "quota" || isNonPercentQuotaSummaryText(trimmed)) {
			summaryParts = appendUniqueSummary(summaryParts, trimmed)
		}
	}

	if pendingGroupBullet != "" && len(snap.Buckets) == 0 {
		summaryParts = appendUniqueSummary(summaryParts, pendingGroupBullet)
	}

	if len(snap.Buckets) > 0 {
		populateQuotaSummaryWindows(&snap)
		return snap, nil
	}
	if !sawAuthErr && len(summaryParts) > 0 {
		snap.Summary = strings.Join(summaryParts, "; ")
		return snap, nil
	}
	return snap, errors.New("no quota in agy usage output")
}

// QueryQuota queries the live Antigravity model-group quota for opts:
//   - For the global profile (`opts.ProfileDir == ""`), it runs `agy usage --json`
//     (never passing `--gemini-dir`, which `agy usage` rejects with exit code 2),
//     falling back to `agy usage` TSV parsing when an older CLI does not support `--json`.
//   - For an isolated named profile (`opts.ProfileDir != ""`), it opens a
//     short-lived `agy acp` session (`--gemini-dir <dir> --app-data-dir antigravity-acp`),
//     sends `/usage` via `session/prompt`, parses the quota limits or plan summary,
//     and closes the disposable session.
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

	if strings.TrimSpace(opts.ProfileDir) != "" {
		return queryProfileQuotaViaACP(ctx, runCtx, bin, opts)
	}
	return queryGlobalQuotaCLI(ctx, runCtx, bin, opts)
}

func queryGlobalQuotaCLI(parentCtx, runCtx context.Context, bin string, opts AuthOptions) (QuotaSnapshot, error) {
	env := BuildChildEnv(os.Environ(), opts.ExtraEnv, false, true)

	runUsage := func(args ...string) (stdout, stderr string, err error) {
		cmd := exec.CommandContext(runCtx, bin, args...)
		cmd.Env = env
		hideChildWindow(cmd)
		var outBuf, errBuf bytes.Buffer
		cmd.Stdout = &outBuf
		cmd.Stderr = &errBuf
		cmd.WaitDelay = 2 * time.Second
		runErr := cmd.Run()
		return outBuf.String(), errBuf.String(), runErr
	}

	// 1. Prefer `agy usage --json` (never with --gemini-dir!).
	jsonOut, jsonStderr, jsonErr := runUsage("usage", "--json")
	if snap, err := ParseUsageJSON([]byte(jsonOut)); err == nil {
		snap.FetchedAt = time.Now().UTC()
		return snap, nil
	}
	// If the binary ignored `--json` and printed text/TSV with exit 0, parse it directly.
	if jsonErr == nil {
		if snap, err := ParseUsageOutput(jsonOut); err == nil {
			snap.FetchedAt = time.Now().UTC()
			return snap, nil
		}
	}
	if parentCtx.Err() != nil {
		return QuotaSnapshot{}, parentCtx.Err()
	}
	if runCtx.Err() != nil {
		return QuotaSnapshot{}, fmt.Errorf("`agy usage` timed out after %s", defaultQuotaTimeout)
	}

	// 2. Fall back to plain `agy usage` TSV/text if older `agy` does not support `--json`.
	stderr := jsonStderr
	runErr := jsonErr
	parseErr := errors.New("no quota in agy usage output")
	if !isACPAuthMessage(strings.ToLower(jsonStderr + " " + jsonOut)) {
		txtOut, txtStderr, txtErr := runUsage("usage")
		if snap, err := ParseUsageOutput(txtOut); err == nil {
			snap.FetchedAt = time.Now().UTC()
			return snap, nil
		} else {
			parseErr = err
		}
		if parentCtx.Err() != nil {
			return QuotaSnapshot{}, parentCtx.Err()
		}
		if runCtx.Err() != nil {
			return QuotaSnapshot{}, fmt.Errorf("`agy usage` timed out after %s", defaultQuotaTimeout)
		}
		if txtStderr != "" || txtErr != nil {
			stderr = txtStderr
			runErr = txtErr
		}
	}

	why := redactedTail(stderr, 1, 400)
	switch {
	case why != "":
		return QuotaSnapshot{}, fmt.Errorf("`agy usage` failed: %s", why)
	case runErr != nil:
		return QuotaSnapshot{}, fmt.Errorf("`agy usage` failed: %w", runErr)
	default:
		return QuotaSnapshot{}, parseErr
	}
}

func queryProfileQuotaViaACP(parentCtx, runCtx context.Context, bin string, opts AuthOptions) (QuotaSnapshot, error) {
	cwd, cwdErr := ResolveCwd("")
	if cwdErr != nil || strings.TrimSpace(cwd) == "" {
		cwd = os.TempDir()
	}
	args := launchArgsFor(nil, opts.ProfileDir)
	envSlice := BuildChildEnv(os.Environ(), opts.ExtraEnv, true, true)

	var chunkMu sync.Mutex
	var targetSID string
	var chunks strings.Builder

	peer, err := SpawnPeer(PeerConfig{
		Command: bin,
		Args:    args,
		Dir:     cwd,
		Env:     envSlice,
		OnNotification: func(method string, params json.RawMessage) {
			if method != "session/update" {
				return
			}
			var payload struct {
				SessionID string          `json:"sessionId"`
				Update    json.RawMessage `json:"update"`
			}
			if json.Unmarshal(params, &payload) != nil || len(payload.Update) == 0 {
				return
			}
			var head struct {
				SessionUpdate string          `json:"sessionUpdate"`
				Content       json.RawMessage `json:"content"`
			}
			if json.Unmarshal(payload.Update, &head) != nil || head.SessionUpdate != "agent_message_chunk" {
				return
			}
			txt := extractACPChunkText(head.Content)
			if txt == "" {
				return
			}
			chunkMu.Lock()
			if targetSID == "" || payload.SessionID == "" || payload.SessionID == targetSID {
				chunks.WriteString(txt)
			}
			chunkMu.Unlock()
		},
	})
	if err != nil {
		return QuotaSnapshot{}, err
	}
	defer func() { _ = peer.Close(peerCloseGrace) }()

	mark := peer.StderrMark()
	var initReply json.RawMessage
	if initErr := peer.Call(runCtx, "initialize", map[string]any{
		"protocolVersion": 1,
		"clientCapabilities": map[string]any{
			"fs":       map[string]any{"readTextFile": false, "writeTextFile": false},
			"terminal": false,
			"session":  map[string]any{"compaction": map[string]any{}},
		},
		"clientInfo": map[string]any{
			"name":    "pi-go",
			"version": "1.9.2",
		},
	}, &initReply); initErr != nil {
		if parentCtx.Err() != nil {
			return QuotaSnapshot{}, parentCtx.Err()
		}
		return QuotaSnapshot{}, enrichACPError("ACP quota initialize failed", initErr, peer.StderrSince(mark))
	}

	mark = peer.StderrMark()
	var newReply SessionNewReply
	if newErr := peer.Call(runCtx, "session/new", map[string]any{
		"cwd":        cwd,
		"mcpServers": []any{},
	}, &newReply); newErr != nil {
		if parentCtx.Err() != nil {
			return QuotaSnapshot{}, parentCtx.Err()
		}
		return QuotaSnapshot{}, enrichACPError("ACP quota session/new failed", newErr, peer.StderrSince(mark))
	}
	sid := strings.TrimSpace(newReply.SessionID)
	if sid == "" {
		return QuotaSnapshot{}, errors.New("ACP quota session/new returned an empty sessionId")
	}
	chunkMu.Lock()
	targetSID = sid
	chunkMu.Unlock()

	mark = peer.StderrMark()
	var promptReply struct {
		StopReason string `json:"stopReason"`
		Response   string `json:"response"`
	}
	promptErr := peer.Call(runCtx, "session/prompt", map[string]any{
		"sessionId": sid,
		"prompt":    []map[string]any{{"type": "text", "text": "/usage"}},
	}, &promptReply)

	// Clean up the disposable session when the server advertises `session/close`.
	closeCtx, cancelClose := context.WithTimeout(context.Background(), 2*time.Second)
	_ = peer.Call(closeCtx, "session/close", map[string]any{"sessionId": sid}, nil)
	cancelClose()

	if promptErr != nil {
		if parentCtx.Err() != nil {
			return QuotaSnapshot{}, parentCtx.Err()
		}
		if runCtx.Err() != nil {
			return QuotaSnapshot{}, fmt.Errorf("ACP `/usage` timed out after %s", defaultQuotaTimeout)
		}
		return QuotaSnapshot{}, enrichACPError("ACP `/usage` prompt failed", promptErr, peer.StderrSince(mark))
	}

	chunkMu.Lock()
	usageText := chunks.String()
	chunkMu.Unlock()
	if strings.TrimSpace(usageText) == "" {
		usageText = promptReply.Response
	}
	if isACPAuthMessage(strings.ToLower(usageText)) {
		return QuotaSnapshot{}, errors.New("ACP `/usage` failed: not signed in")
	}
	if snap, parseErr := ParseUsageOutput(usageText); parseErr == nil {
		snap.FetchedAt = time.Now().UTC()
		return snap, nil
	}
	if strings.TrimSpace(usageText) != "" {
		return QuotaSnapshot{
			Buckets:   []QuotaBucket{},
			Summary:   fallbackACPUsageSummary(usageText),
			FetchedAt: time.Now().UTC(),
		}, nil
	}
	return QuotaSnapshot{}, errors.New("no quota in ACP `/usage` output")
}

func fallbackACPUsageSummary(raw string) string {
	section := ""
	var notes []string
	for _, line := range strings.Split(StripANSI(raw), "\n") {
		t := strings.TrimSpace(line)
		if t == "" {
			continue
		}
		if hm := quotaHeadingRe.FindStringSubmatch(t); hm != nil {
			h := strings.ToLower(strings.TrimSpace(hm[1]))
			if strings.Contains(h, "session") || strings.Contains(h, "context") || strings.Contains(h, "token") {
				section = "session"
			} else {
				section = h
			}
			continue
		}
		if section == "session" {
			continue
		}
		t = strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(t, "- "), "* "))
		t = strings.Trim(t, "*")
		notes = appendUniqueSummary(notes, t)
	}
	if len(notes) > 0 {
		return strings.Join(notes, "; ")
	}
	return "quota info unavailable"
}

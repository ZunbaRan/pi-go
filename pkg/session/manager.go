// Package session implements Pi's v3 append-only JSONL session tree manager
// (matching @earendil-works/pi-coding-agent/core/session-manager v1.9.0).
package session

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"pi-go/pkg/ai"
)

// CurrentVersion is the Pi JSONL session format version.
const CurrentVersion = 3

// EntryType discriminates session JSONL records.
type EntryType string

const (
	EntryTypeSession             EntryType = "session"
	EntryTypeMessage             EntryType = "message"
	EntryTypeThinkingLevelChange EntryType = "thinking_level_change"
	EntryTypeModelChange         EntryType = "model_change"
	EntryTypeUsage               EntryType = "usage"
	EntryTypeCompaction          EntryType = "compaction"
	EntryTypeBranchSummary       EntryType = "branch_summary"
	EntryTypeCustom              EntryType = "custom"
	EntryTypeCustomMessage       EntryType = "custom_message"
	EntryTypeContextEdit         EntryType = "context_edit"
	EntryTypeLabel               EntryType = "label"
	EntryTypeSessionInfo         EntryType = "session_info"
)

// Header is line 1 of a persisted session JSONL file.
type Header struct {
	Type          EntryType `json:"type"`
	Version       int       `json:"version,omitempty"`
	ID            string    `json:"id"`
	Timestamp     string    `json:"timestamp"`
	Cwd           string    `json:"cwd"`
	ParentSession string    `json:"parentSession,omitempty"`
}

// ContextReplacement replaces or omits (when nil) an earlier entry's content.
type ContextReplacement struct {
	Content json.RawMessage `json:"content"`
}

// Entry represents a single node in the append-only session tree.
type Entry struct {
	Type      EntryType `json:"type"`
	ID        string    `json:"id"`
	ParentID  *string   `json:"parentId"`
	Timestamp string    `json:"timestamp"`

	// type == "message"
	Message *ai.Message `json:"message,omitempty"`

	// type == "thinking_level_change"
	ThinkingLevel string `json:"thinkingLevel,omitempty"`

	// type == "model_change"
	Provider string `json:"provider,omitempty"`
	ModelID  string `json:"modelId,omitempty"`

	// type == "usage"
	Kind  string    `json:"kind,omitempty"`
	Model string    `json:"model,omitempty"`
	Usage *ai.Usage `json:"usage,omitempty"`
	Note  string    `json:"note,omitempty"`

	// type == "compaction" or "branch_summary"
	Summary          string      `json:"summary,omitempty"`
	FirstKeptEntryID string      `json:"firstKeptEntryId,omitempty"`
	TokensBefore     int         `json:"tokensBefore,omitempty"`
	Details          any         `json:"details,omitempty"`
	FromHook         bool        `json:"fromHook,omitempty"`
	SystemMessage    *ai.Message `json:"systemMessage,omitempty"`
	FromID           string      `json:"fromId,omitempty"`

	// type == "custom" or "custom_message"
	CustomType    string          `json:"customType,omitempty"`
	Data          any             `json:"data,omitempty"`
	CustomContent json.RawMessage `json:"content,omitempty"`
	Display       *bool           `json:"display,omitempty"`

	// type == "context_edit"
	TargetID    string              `json:"targetId,omitempty"`
	Replacement *ContextReplacement `json:"replacement"` // nil means omit from context when Type == "context_edit"

	// type == "label"
	Label string `json:"label,omitempty"`

	// type == "session_info"
	Name string `json:"name,omitempty"`
}

// MarshalJSON ensures parentId: null (and replacement: null for context_edit omissions)
// are serialized faithfully to match Pi's JSONL schema.
func (e Entry) MarshalJSON() ([]byte, error) {
	raw := map[string]any{
		"type":      e.Type,
		"id":        e.ID,
		"parentId":  e.ParentID, // nil -> JSON null
		"timestamp": e.Timestamp,
	}
	switch e.Type {
	case EntryTypeMessage:
		raw["message"] = e.Message
	case EntryTypeThinkingLevelChange:
		raw["thinkingLevel"] = e.ThinkingLevel
	case EntryTypeModelChange:
		raw["provider"] = e.Provider
		raw["modelId"] = e.ModelID
	case EntryTypeUsage:
		raw["kind"] = e.Kind
		raw["provider"] = e.Provider
		raw["model"] = e.Model
		raw["usage"] = e.Usage
		if e.Note != "" {
			raw["note"] = e.Note
		}
	case EntryTypeCompaction:
		raw["summary"] = e.Summary
		raw["firstKeptEntryId"] = e.FirstKeptEntryID
		raw["tokensBefore"] = e.TokensBefore
		if e.Details != nil {
			raw["details"] = e.Details
		}
		if e.Usage != nil {
			raw["usage"] = e.Usage
		}
		if e.FromHook {
			raw["fromHook"] = true
		}
		if e.SystemMessage != nil {
			raw["systemMessage"] = e.SystemMessage
		}
	case EntryTypeBranchSummary:
		raw["fromId"] = e.FromID
		raw["summary"] = e.Summary
		if e.Details != nil {
			raw["details"] = e.Details
		}
		if e.Usage != nil {
			raw["usage"] = e.Usage
		}
		if e.FromHook {
			raw["fromHook"] = true
		}
	case EntryTypeCustom:
		raw["customType"] = e.CustomType
		if e.Data != nil {
			raw["data"] = e.Data
		}
	case EntryTypeCustomMessage:
		raw["customType"] = e.CustomType
		if len(e.CustomContent) > 0 {
			raw["content"] = e.CustomContent
		} else {
			raw["content"] = ""
		}
		if e.Details != nil {
			raw["details"] = e.Details
		}
		if e.Display != nil {
			raw["display"] = *e.Display
		} else {
			raw["display"] = false
		}
	case EntryTypeContextEdit:
		raw["targetId"] = e.TargetID
		if e.Replacement == nil {
			raw["replacement"] = nil
		} else {
			raw["replacement"] = e.Replacement
		}
	case EntryTypeLabel:
		raw["targetId"] = e.TargetID
		if e.Label != "" {
			raw["label"] = e.Label
		}
	case EntryTypeSessionInfo:
		if e.Name != "" {
			raw["name"] = e.Name
		}
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(raw); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

// TreeNode represents a node in GetTree().
type TreeNode struct {
	Entry          Entry      `json:"entry"`
	Children       []TreeNode `json:"children"`
	Label          string     `json:"label,omitempty"`
	LabelTimestamp string     `json:"labelTimestamp,omitempty"`
}

// ProjectedEntry ties projected messages back to their source session entry.
type ProjectedEntry struct {
	SourceEntry Entry        `json:"sourceEntry"`
	Messages    []ai.Message `json:"messages"`
}

// ModelRef pairs provider + modelId in session state.
type ModelRef struct {
	Provider string `json:"provider"`
	ModelID  string `json:"modelId"`
}

// Projection holds provenance-preserving model context reconstructed from a branch.
type Projection struct {
	Entries       []ProjectedEntry `json:"entries"`
	Messages      []ai.Message     `json:"messages"`
	ThinkingLevel string           `json:"thinkingLevel"`
	Model         *ModelRef        `json:"model"`
}

// SessionContext holds finalized messages, thinking level, and model for LLM execution.
type SessionContext struct {
	Messages      []ai.Message `json:"messages"`
	ThinkingLevel string       `json:"thinkingLevel"`
	Model         *ModelRef    `json:"model"`
}

// Info summarizes a saved session file on disk.
type Info struct {
	Path              string    `json:"path"`
	ID                string    `json:"id"`
	Cwd               string    `json:"cwd"`
	Name              string    `json:"name,omitempty"`
	ParentSessionPath string    `json:"parentSessionPath,omitempty"`
	Created           time.Time `json:"created"`
	Modified          time.Time `json:"modified"`
	MessageCount      int       `json:"messageCount"`
	FirstMessage      string    `json:"firstMessage"`
}

// NewSessionOptions customizes session creation.
type NewSessionOptions struct {
	ID            string
	ParentSession string
}

var validSessionIDRe = regexp.MustCompile(`^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$`)

// ValidateSessionID verifies id is safe for session filenames.
func ValidateSessionID(id string) error {
	if !validSessionIDRe.MatchString(id) {
		return fmt.Errorf("invalid session id %q", id)
	}
	return nil
}

// newUUIDv7 generates an RFC 9562 UUIDv7 string (time-ordered, stdlib only).
func newUUIDv7() string {
	var b [16]byte
	ms := uint64(time.Now().UnixMilli())
	b[0] = byte(ms >> 40)
	b[1] = byte(ms >> 32)
	b[2] = byte(ms >> 24)
	b[3] = byte(ms >> 16)
	b[4] = byte(ms >> 8)
	b[5] = byte(ms)
	_, _ = rand.Read(b[6:])
	b[6] = (b[6] & 0x0f) | 0x70 // version 7
	b[8] = (b[8] & 0x3f) | 0x80 // variant 10
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

func generateShortID(existing map[string]int) string {
	var b [4]byte
	for i := 0; i < 100; i++ {
		_, _ = rand.Read(b[:])
		id := hex.EncodeToString(b[:])
		if _, taken := existing[id]; !taken {
			return id
		}
	}
	return newUUIDv7()
}

// DefaultSessionDir returns <agentDir>/sessions/--<encoded-cwd>-- without creating it on disk.
// The directory is created lazily when the first session file is written.
func DefaultSessionDir(cwd, agentDir string) string {
	if agentDir == "" {
		home, _ := os.UserHomeDir()
		agentDir = filepath.Join(home, ".pi", "agent")
	}
	absCwd, err := filepath.Abs(cwd)
	if err != nil {
		absCwd = cwd
	}
	trimmed := strings.TrimLeft(absCwd, `/\`)
	replacer := strings.NewReplacer("/", "-", "\\", "-", ":", "-")
	safe := "--" + replacer.Replace(trimmed) + "--"
	return filepath.Join(agentDir, "sessions", safe)
}

func pathsEqual(a, b string) bool {
	if a == "" || b == "" {
		return a == b
	}
	absA, errA := filepath.Abs(a)
	absB, errB := filepath.Abs(b)
	if errA == nil && errB == nil {
		return filepath.Clean(absA) == filepath.Clean(absB)
	}
	return filepath.Clean(a) == filepath.Clean(b)
}

func resolveSessionDirs(cwd, customSessionDir string, persist bool) (resolvedCwd, sessionDir, customDir string) {
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	if abs, err := filepath.Abs(cwd); err == nil {
		resolvedCwd = abs
	} else {
		resolvedCwd = cwd
	}
	defaultDir := DefaultSessionDir(resolvedCwd, "")
	if customSessionDir != "" && !pathsEqual(customSessionDir, defaultDir) {
		if absCustom, err := filepath.Abs(customSessionDir); err == nil {
			customDir = absCustom
		} else {
			customDir = filepath.Clean(customSessionDir)
		}
	}
	if persist {
		if customDir != "" {
			sessionDir = customDir
		} else {
			sessionDir = defaultDir
		}
	}
	return resolvedCwd, sessionDir, customDir
}

// EntryToContextMessages projects one Entry into model-visible AgentMessages.
func EntryToContextMessages(e Entry) []ai.Message {
	switch e.Type {
	case EntryTypeMessage:
		if e.Message == nil {
			return nil
		}
		return []ai.Message{e.Message.Clone()}
	case EntryTypeCustomMessage:
		disp := false
		if e.Display != nil {
			disp = *e.Display
		}
		m := ai.Message{
			Role:       ai.RoleCustom,
			CustomType: e.CustomType,
			Details:    e.Details,
			Display:    &disp,
			Timestamp:  parseISOOrNow(e.Timestamp),
		}
		trimmed := bytes.TrimSpace(e.CustomContent)
		if len(trimmed) > 0 && trimmed[0] == '[' {
			var blocks []ai.ContentBlock
			if json.Unmarshal(trimmed, &blocks) == nil {
				m.Content = blocks
				m.ContentIsBlocks = true
			}
		} else if len(trimmed) > 0 && trimmed[0] == '"' {
			var s string
			if json.Unmarshal(trimmed, &s) == nil {
				m.RawText = s
			}
		}
		return []ai.Message{m}
	case EntryTypeBranchSummary:
		if e.Summary == "" {
			return nil
		}
		return []ai.Message{{
			Role:      ai.RoleBranchSummary,
			Summary:   e.Summary,
			FromID:    e.FromID,
			Timestamp: parseISOOrNow(e.Timestamp),
		}}
	case EntryTypeCompaction:
		summaryMsg := ai.Message{
			Role:         ai.RoleCompactionSummary,
			Summary:      e.Summary,
			TokensBefore: e.TokensBefore,
			Timestamp:    parseISOOrNow(e.Timestamp),
		}
		if e.SystemMessage != nil {
			return []ai.Message{e.SystemMessage.Clone(), summaryMsg}
		}
		return []ai.Message{summaryMsg}
	default:
		return nil
	}
}

func parseISOOrNow(ts string) int64 {
	if t, err := time.Parse(time.RFC3339Nano, ts); err == nil {
		return t.UnixMilli()
	}
	return ai.NowMillis()
}

// ProjectContextEntry applies an optional ContextEditEntry to an entry's messages.
func ProjectContextEntry(entry Entry, edit *Entry) []ai.Message {
	msgs := EntryToContextMessages(entry)
	if edit == nil {
		return msgs
	}
	if edit.Replacement == nil {
		return nil
	}
	out := make([]ai.Message, 0, len(msgs))
	trimmed := bytes.TrimSpace(edit.Replacement.Content)
	for _, m := range msgs {
		cp := m.Clone()
		if cp.Role == ai.RoleUser || cp.Role == ai.RoleAssistant || cp.Role == ai.RoleToolResult || cp.Role == ai.RoleCustom {
			if len(trimmed) > 0 && trimmed[0] == '[' {
				var blocks []ai.ContentBlock
				if json.Unmarshal(trimmed, &blocks) == nil {
					cp.Content = blocks
					cp.ContentIsBlocks = true
					cp.RawText = ""
				}
			} else if len(trimmed) > 0 && trimmed[0] == '"' {
				var s string
				if json.Unmarshal(trimmed, &s) == nil {
					if cp.Role == ai.RoleAssistant || cp.Role == ai.RoleToolResult {
						cp.Content = []ai.ContentBlock{ai.TextBlock(s)}
						cp.ContentIsBlocks = true
					} else {
						cp.RawText = s
						cp.Content = nil
						cp.ContentIsBlocks = false
					}
				}
			}
		}
		out = append(out, cp)
	}
	return out
}

func buildPath(entries []Entry, leafID *string, hasExplicitLeaf bool) []Entry {
	if hasExplicitLeaf && leafID == nil {
		return nil
	}
	if len(entries) == 0 {
		return nil
	}
	byID := make(map[string]Entry, len(entries))
	for _, e := range entries {
		byID[e.ID] = e
	}
	var leaf Entry
	found := false
	if hasExplicitLeaf && leafID != nil {
		leaf, found = byID[*leafID]
	}
	if !found {
		leaf = entries[len(entries)-1]
	}
	var path []Entry
	cur := leaf
	seen := make(map[string]bool)
	for {
		if seen[cur.ID] {
			break
		}
		seen[cur.ID] = true
		path = append(path, cur)
		if cur.ParentID == nil {
			break
		}
		parent, ok := byID[*cur.ParentID]
		if !ok {
			break
		}
		cur = parent
	}
	slices.Reverse(path)
	return path
}

// BuildContextEntries builds the active compaction-aware entry path from root to leaf.
func BuildContextEntries(entries []Entry, leafID *string, hasExplicitLeaf bool) []Entry {
	path := buildPath(entries, leafID, hasExplicitLeaf)
	compactionIdx := -1
	for i, e := range path {
		if e.Type == EntryTypeCompaction {
			compactionIdx = i
		}
	}
	if compactionIdx < 0 {
		return path
	}
	comp := path[compactionIdx]
	out := []Entry{comp}
	foundFirstKept := false
	for i := 0; i < compactionIdx; i++ {
		e := path[i]
		if e.ID == comp.FirstKeptEntryID {
			foundFirstKept = true
		}
		if foundFirstKept && !(e.Type == EntryTypeMessage && e.Message != nil && e.Message.Role == ai.RoleSystem) {
			out = append(out, e)
		}
	}
	out = append(out, path[compactionIdx+1:]...)
	return out
}

// BuildSessionProjection builds provenance-preserving, compaction-aware model context.
func BuildSessionProjection(entries []Entry, leafID *string, hasExplicitLeaf bool) Projection {
	path := buildPath(entries, leafID, hasExplicitLeaf)
	thinking := "off"
	var model *ModelRef
	for _, e := range path {
		switch e.Type {
		case EntryTypeThinkingLevelChange:
			thinking = e.ThinkingLevel
		case EntryTypeModelChange:
			model = &ModelRef{Provider: e.Provider, ModelID: e.ModelID}
		case EntryTypeMessage:
			if e.Message != nil && e.Message.Role == ai.RoleAssistant && e.Message.Provider != "" && e.Message.Model != "" {
				model = &ModelRef{Provider: e.Message.Provider, ModelID: e.Message.Model}
			}
		}
	}

	ctxEntries := BuildContextEntries(entries, leafID, hasExplicitLeaf)
	edits := make(map[string]Entry)
	for _, e := range ctxEntries {
		if e.Type == EntryTypeContextEdit {
			edits[e.TargetID] = e
		}
	}

	projected := make([]ProjectedEntry, len(ctxEntries))
	var allMsgs []ai.Message
	for idx, src := range ctxEntries {
		var msgs []ai.Message
		if !(src.Type == EntryTypeCompaction && idx > 0) {
			var editPtr *Entry
			if ed, ok := edits[src.ID]; ok {
				editCopy := ed
				editPtr = &editCopy
			}
			msgs = ProjectContextEntry(src, editPtr)
		}
		projected[idx] = ProjectedEntry{
			SourceEntry: src,
			Messages:    msgs,
		}
		allMsgs = append(allMsgs, msgs...)
	}

	return Projection{
		Entries:       projected,
		Messages:      allMsgs,
		ThinkingLevel: thinking,
		Model:         model,
	}
}

// BuildSessionContext builds the finalized model context from entries and leafID.
func BuildSessionContext(entries []Entry, leafID *string, hasExplicitLeaf bool) SessionContext {
	p := BuildSessionProjection(entries, leafID, hasExplicitLeaf)
	return SessionContext{
		Messages:      p.Messages,
		ThinkingLevel: p.ThinkingLevel,
		Model:         p.Model,
	}
}

// Manager manages an append-only tree of session entries backed by JSONL or memory.
type Manager struct {
	mu              sync.RWMutex
	header          Header
	entries         []Entry
	byID            map[string]int
	labels          map[string]string
	labelTimestamps map[string]string
	leafID          *string

	cwd              string
	sessionDir       string
	customSessionDir string
	filePath         string
	persist          bool
	flushed          bool
}

// Create creates a new persisted session manager in sessionDir (or DefaultSessionDir if empty).
// The session directory is created lazily when the first conversation entry is flushed.
func Create(cwd, sessionDir string, opts *NewSessionOptions) (*Manager, error) {
	m := newEmptyManager(cwd, sessionDir, true, opts)
	return m, nil
}

// InMemory creates a non-persisted session manager.
func InMemory(cwd string, opts *NewSessionOptions) *Manager {
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	return newEmptyManager(cwd, "", false, opts)
}

func newEmptyManager(cwd, customSessionDir string, persist bool, opts *NewSessionOptions) *Manager {
	resolvedCwd, sessionDir, customDir := resolveSessionDirs(cwd, customSessionDir, persist)
	id := newUUIDv7()
	parent := ""
	if opts != nil {
		if opts.ID != "" {
			id = opts.ID
		}
		parent = opts.ParentSession
	}
	now := time.Now().UTC()
	hdr := Header{
		Type:          EntryTypeSession,
		Version:       CurrentVersion,
		ID:            id,
		Timestamp:     now.Format(time.RFC3339Nano),
		Cwd:           resolvedCwd,
		ParentSession: parent,
	}
	filePath := ""
	if persist && sessionDir != "" {
		tsPrefix := now.Format("2006-01-02T15-04-05-000Z")
		filePath = filepath.Join(sessionDir, fmt.Sprintf("%s_%s.jsonl", tsPrefix, id))
	}
	return &Manager{
		header:           hdr,
		byID:             make(map[string]int),
		labels:           make(map[string]string),
		labelTimestamps:  make(map[string]string),
		cwd:              resolvedCwd,
		sessionDir:       sessionDir,
		customSessionDir: customDir,
		filePath:         filePath,
		persist:          persist,
	}
}

// Open loads an existing JSONL session file from disk (migrating v1/v2 -> v3 if needed).
// When sessionDir is empty, /new and /fork default to DefaultSessionDir(cwd) rather than
// the parent folder of path (matching Pi 1.9.0 SessionManager.open).
func Open(path, sessionDir, cwdOverride string) (*Manager, error) {
	absPath, err := filepath.Abs(path)
	if err != nil {
		absPath = path
	}
	hdr, entries, migrated, err := LoadEntriesFromFile(absPath)
	if err != nil {
		return nil, err
	}
	cwd := hdr.Cwd
	if cwdOverride != "" {
		cwd = cwdOverride
	}
	resolvedCwd, resolvedDir, customDir := resolveSessionDirs(cwd, sessionDir, true)
	m := &Manager{
		header:           hdr,
		entries:          entries,
		byID:             make(map[string]int, len(entries)),
		labels:           make(map[string]string),
		labelTimestamps:  make(map[string]string),
		cwd:              resolvedCwd,
		sessionDir:       resolvedDir,
		customSessionDir: customDir,
		filePath:         absPath,
		persist:          true,
		flushed:          true,
	}
	m.rebuildIndexLocked()
	if migrated {
		_ = m.rewriteFileLocked()
	}
	return m, nil
}

// ContinueRecent opens the most recently modified session in sessionDir (filtering by cwd
// when a custom session directory is shared across projects), or creates a new session when none exists.
func ContinueRecent(cwd, sessionDir string) (*Manager, error) {
	resolvedCwd, resolvedDir, customDir := resolveSessionDirs(cwd, sessionDir, true)
	filterCwd := ""
	if customDir != "" {
		filterCwd = resolvedCwd
	}
	recent := FindMostRecentSession(resolvedDir, filterCwd)
	if recent != "" {
		return Open(recent, customDir, resolvedCwd)
	}
	return Create(resolvedCwd, customDir, nil)
}

// FindMostRecentSession returns the newest .jsonl session path in sessionDir.
func FindMostRecentSession(sessionDir, cwd string) string {
	dirEntries, err := os.ReadDir(sessionDir)
	if err != nil {
		return ""
	}
	type candidate struct {
		path    string
		modTime time.Time
	}
	var candidates []candidate
	absCwd := ""
	if cwd != "" {
		absCwd, _ = filepath.Abs(cwd)
	}
	for _, de := range dirEntries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".jsonl") {
			continue
		}
		p := filepath.Join(sessionDir, de.Name())
		info, err := de.Info()
		if err != nil {
			continue
		}
		hdr, ok := readHeaderOnly(p)
		if !ok {
			continue
		}
		if absCwd != "" && hdr.Cwd != "" {
			hdrAbs, _ := filepath.Abs(hdr.Cwd)
			if hdrAbs != absCwd {
				continue
			}
		}
		candidates = append(candidates, candidate{path: p, modTime: info.ModTime()})
	}
	if len(candidates) == 0 {
		return ""
	}
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].modTime.After(candidates[j].modTime)
	})
	return candidates[0].path
}

// LoadEntriesFromFile parses a Pi session JSONL file and migrates v1/v2 entries to v3.
func LoadEntriesFromFile(path string) (Header, []Entry, bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return Header{}, nil, false, err
	}
	defer f.Close()

	br := bufio.NewReaderSize(f, 256*1024)
	var rawLines [][]byte
	for {
		line, err := br.ReadBytes('\n')
		trimmed := bytes.TrimSpace(line)
		if len(trimmed) > 0 {
			rawLines = append(rawLines, append([]byte(nil), trimmed...))
		}
		if err != nil {
			if err == io.EOF {
				break
			}
			return Header{}, nil, false, err
		}
	}
	if len(rawLines) == 0 {
		return Header{}, nil, false, fmt.Errorf("empty session file: %s", path)
	}

	var hdr Header
	if err := json.Unmarshal(rawLines[0], &hdr); err != nil || hdr.Type != EntryTypeSession || hdr.ID == "" {
		return Header{}, nil, false, fmt.Errorf("invalid session header in %s", path)
	}

	migrated := false
	version := hdr.Version
	if version == 0 {
		version = 1
	}

	entries := make([]Entry, 0, len(rawLines)-1)
	for _, raw := range rawLines[1:] {
		if version < 3 {
			// v2 -> v3: hookMessage -> custom
			raw = bytes.ReplaceAll(raw, []byte(`"role":"hookMessage"`), []byte(`"role":"custom"`))
		}
		var e Entry
		if err := json.Unmarshal(raw, &e); err != nil {
			continue
		}
		entries = append(entries, e)
	}

	if version < 2 {
		used := make(map[string]int, len(entries))
		var prevID *string
		for i := range entries {
			id := generateShortID(used)
			used[id] = i
			entries[i].ID = id
			entries[i].ParentID = prevID
			idCopy := id
			prevID = &idCopy
		}
		migrated = true
	}
	if version < CurrentVersion {
		hdr.Version = CurrentVersion
		migrated = true
	}

	return hdr, entries, migrated, nil
}

func readHeaderOnly(path string) (Header, bool) {
	f, err := os.Open(path)
	if err != nil {
		return Header{}, false
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 8192)
	for i := 0; i < 8; i++ {
		line, err := br.ReadBytes('\n')
		trimmed := bytes.TrimSpace(line)
		if len(trimmed) > 0 {
			var hdr Header
			if json.Unmarshal(trimmed, &hdr) == nil && hdr.Type == EntryTypeSession && hdr.ID != "" {
				return hdr, true
			}
			return Header{}, false
		}
		if err != nil {
			break
		}
	}
	return Header{}, false
}

func (m *Manager) rebuildIndexLocked() {
	m.byID = make(map[string]int, len(m.entries))
	m.labels = make(map[string]string)
	m.labelTimestamps = make(map[string]string)
	m.leafID = nil
	for i, e := range m.entries {
		m.byID[e.ID] = i
		idCopy := e.ID
		m.leafID = &idCopy
		if e.Type == EntryTypeLabel {
			if e.Label == "" {
				delete(m.labels, e.TargetID)
				delete(m.labelTimestamps, e.TargetID)
			} else {
				m.labels[e.TargetID] = e.Label
				m.labelTimestamps[e.TargetID] = e.Timestamp
			}
		}
	}
}

// NewSession resets the manager to a brand-new session in the same directory.
func (m *Manager) NewSession(opts *NewSessionOptions) string {
	m.mu.Lock()
	defer m.mu.Unlock()
	fresh := newEmptyManager(m.cwd, m.customSessionDir, m.persist, opts)
	m.header = fresh.header
	m.entries = nil
	m.byID = make(map[string]int)
	m.labels = make(map[string]string)
	m.labelTimestamps = make(map[string]string)
	m.leafID = nil
	m.sessionDir = fresh.sessionDir
	m.customSessionDir = fresh.customSessionDir
	m.filePath = fresh.filePath
	m.flushed = false
	return m.filePath
}

// SetSessionFile switches to another existing session file on disk.
func (m *Manager) SetSessionFile(path string) error {
	m.mu.RLock()
	customDir := m.customSessionDir
	cwd := m.cwd
	m.mu.RUnlock()
	loaded, err := Open(path, customDir, cwd)
	if err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.header = loaded.header
	m.entries = loaded.entries
	m.byID = loaded.byID
	m.labels = loaded.labels
	m.labelTimestamps = loaded.labelTimestamps
	m.leafID = loaded.leafID
	m.cwd = loaded.cwd
	m.sessionDir = loaded.sessionDir
	m.customSessionDir = loaded.customSessionDir
	m.filePath = loaded.filePath
	m.persist = true
	m.flushed = true
	return nil
}

// SessionID returns the session UUID.
func (m *Manager) SessionID() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.header.ID
}

// SessionFile returns the JSONL file path (empty when in-memory).
func (m *Manager) SessionFile() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.filePath
}

// SessionDir returns the session directory where /new and /fork create files.
func (m *Manager) SessionDir() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.sessionDir
}

// CustomSessionDir returns the explicit custom session directory (or "" when using the cwd's default).
func (m *Manager) CustomSessionDir() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.customSessionDir
}

// UsesDefaultSessionDir reports whether sessions use the cwd's default directory rather than a custom directory.
func (m *Manager) UsesDefaultSessionDir() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.customSessionDir == ""
}

// Cwd returns the session's working directory.
func (m *Manager) Cwd() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.cwd
}

// Header returns a copy of the session Header.
func (m *Manager) Header() Header {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.header
}

// LeafID returns a copy of the current leaf entry ID (nil when before root).
func (m *Manager) LeafID() *string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.leafID == nil {
		return nil
	}
	s := *m.leafID
	return &s
}

// SessionName returns the display name from the latest session_info entry, if any.
func (m *Manager) SessionName() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	for i := len(m.entries) - 1; i >= 0; i-- {
		if m.entries[i].Type == EntryTypeSessionInfo {
			return m.entries[i].Name
		}
	}
	return ""
}

// Entries returns a copy of all entries (excluding header).
func (m *Manager) Entries() []Entry {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return slices.Clone(m.entries)
}

// GetEntry looks up an entry by ID.
func (m *Manager) GetEntry(id string) (Entry, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	idx, ok := m.byID[id]
	if !ok {
		return Entry{}, false
	}
	return m.entries[idx], true
}

// GetBranch returns entries along the path from root to fromID (or current leaf if empty).
func (m *Manager) GetBranch(fromID string) []Entry {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if fromID != "" {
		return buildPath(m.entries, &fromID, true)
	}
	return buildPath(m.entries, m.leafID, true)
}

// BuildContextEntries builds compaction-aware entries along the current leaf path.
func (m *Manager) BuildContextEntries() []Entry {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return BuildContextEntries(m.entries, m.leafID, true)
}

// BuildProjection returns the current branch Projection.
func (m *Manager) BuildProjection() Projection {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return BuildSessionProjection(m.entries, m.leafID, true)
}

// BuildContext returns the current branch SessionContext.
func (m *Manager) BuildContext() SessionContext {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return BuildSessionContext(m.entries, m.leafID, true)
}

// GetTree constructs a defensive tree representation of all entries.
func (m *Manager) GetTree() []TreeNode {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if len(m.entries) == 0 {
		return []TreeNode{}
	}
	childrenByParent := make(map[string][]Entry)
	var roots []Entry
	for _, e := range m.entries {
		if e.ParentID == nil {
			roots = append(roots, e)
		} else if _, ok := m.byID[*e.ParentID]; ok {
			childrenByParent[*e.ParentID] = append(childrenByParent[*e.ParentID], e)
		} else {
			roots = append(roots, e)
		}
	}
	var buildNode func(e Entry) TreeNode
	buildNode = func(e Entry) TreeNode {
		kids := childrenByParent[e.ID]
		nodes := make([]TreeNode, len(kids))
		for i, k := range kids {
			nodes[i] = buildNode(k)
		}
		return TreeNode{
			Entry:          e,
			Children:       nodes,
			Label:          m.labels[e.ID],
			LabelTimestamp: m.labelTimestamps[e.ID],
		}
	}
	out := make([]TreeNode, len(roots))
	for i, r := range roots {
		out[i] = buildNode(r)
	}
	return out
}

// Branch moves the leaf pointer to branchFromID without modifying history.
func (m *Manager) Branch(branchFromID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.byID[branchFromID]; !ok {
		return fmt.Errorf("entry %q not found", branchFromID)
	}
	idCopy := branchFromID
	m.leafID = &idCopy
	return nil
}

// ResetLeaf resets the leaf pointer to nil (before the root entry).
func (m *Manager) ResetLeaf() {
	m.mu.Lock()
	m.leafID = nil
	m.mu.Unlock()
}

// CreateBranchedSession writes a new session file containing the root->leafID path
// and switches m to that new session file (used by RPC fork/clone).
func (m *Manager) CreateBranchedSession(leafID string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	path := buildPath(m.entries, &leafID, true)
	parentFile := m.filePath
	fresh := newEmptyManager(m.cwd, m.customSessionDir, m.persist, &NewSessionOptions{
		ParentSession: parentFile,
	})
	m.header = fresh.header
	m.entries = path
	m.filePath = fresh.filePath
	m.flushed = false
	m.rebuildIndexLocked()
	if m.persist && m.hasConversationLocked() {
		if err := m.rewriteFileLocked(); err != nil {
			return "", err
		}
	}
	return m.filePath, nil
}

func (m *Manager) hasConversationLocked() bool {
	for _, e := range m.entries {
		if e.Type == EntryTypeMessage && e.Message != nil {
			if e.Message.Role == ai.RoleUser || e.Message.Role == ai.RoleAssistant {
				return true
			}
		}
	}
	return false
}

func (m *Manager) appendEntryLocked(e Entry) (Entry, error) {
	id := generateShortID(m.byID)
	e.ID = id
	if m.leafID != nil {
		p := *m.leafID
		e.ParentID = &p
	} else {
		e.ParentID = nil
	}
	if e.Timestamp == "" {
		e.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	}
	m.byID[id] = len(m.entries)
	m.entries = append(m.entries, e)
	idCopy := id
	m.leafID = &idCopy

	if e.Type == EntryTypeLabel {
		if e.Label == "" {
			delete(m.labels, e.TargetID)
			delete(m.labelTimestamps, e.TargetID)
		} else {
			m.labels[e.TargetID] = e.Label
			m.labelTimestamps[e.TargetID] = e.Timestamp
		}
	}

	if err := m.persistEntryLocked(e); err != nil {
		return e, err
	}
	return e, nil
}

func marshalJSONLine(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func (m *Manager) persistEntryLocked(e Entry) error {
	if !m.persist || m.filePath == "" {
		return nil
	}
	if !m.hasConversationLocked() {
		return nil
	}
	if !m.flushed {
		return m.rewriteFileLocked()
	}
	line, err := marshalJSONLine(e)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(m.filePath), 0o700); err != nil {
		return err
	}
	f, err := os.OpenFile(m.filePath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(line)
	return err
}

func (m *Manager) rewriteFileLocked() error {
	if !m.persist || m.filePath == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(m.filePath), 0o700); err != nil {
		return err
	}
	var buf bytes.Buffer
	hdrLine, err := marshalJSONLine(m.header)
	if err != nil {
		return err
	}
	buf.Write(hdrLine)
	for _, e := range m.entries {
		el, err := marshalJSONLine(e)
		if err != nil {
			return err
		}
		buf.Write(el)
	}
	if err := os.WriteFile(m.filePath, buf.Bytes(), 0o600); err != nil {
		return err
	}
	m.flushed = true
	return nil
}

// AppendMessage appends a message entry as child of current leaf.
func (m *Manager) AppendMessage(msg ai.Message) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	cp := msg.Clone()
	return m.appendEntryLocked(Entry{
		Type:    EntryTypeMessage,
		Message: &cp,
	})
}

// AppendThinkingLevelChange appends a thinking_level_change entry.
func (m *Manager) AppendThinkingLevelChange(level string) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.appendEntryLocked(Entry{
		Type:          EntryTypeThinkingLevelChange,
		ThinkingLevel: level,
	})
}

// AppendModelChange appends a model_change entry.
func (m *Manager) AppendModelChange(provider, modelID string) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.appendEntryLocked(Entry{
		Type:     EntryTypeModelChange,
		Provider: provider,
		ModelID:  modelID,
	})
}

// AppendUsage appends a non-context usage entry for out-of-turn model calls (e.g. extension side calls).
func (m *Manager) AppendUsage(kind, provider, model string, usage ai.Usage, note string) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	uCopy := usage
	return m.appendEntryLocked(Entry{
		Type:     EntryTypeUsage,
		Kind:     kind,
		Provider: provider,
		Model:    model,
		Usage:    &uCopy,
		Note:     note,
	})
}

// AppendCompaction appends a compaction checkpoint entry (preserving current system message state).
func (m *Manager) AppendCompaction(summary, firstKeptEntryID string, tokensBefore int, details any, fromHook bool, usage *ai.Usage) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	proj := BuildSessionProjection(m.entries, m.leafID, true)
	sysMsg := ai.GetCurrentSystemMessage(proj.Messages)
	prevLeaf := m.leafID
	prevLen := len(m.entries)
	e, err := m.appendEntryLocked(Entry{
		Type:             EntryTypeCompaction,
		Summary:          summary,
		FirstKeptEntryID: firstKeptEntryID,
		TokensBefore:     tokensBefore,
		Details:          details,
		FromHook:         fromHook,
		Usage:            usage,
		SystemMessage:    sysMsg,
	})
	if err != nil {
		// A compaction that could not be saved must not stay in the in-memory tree: it would cut the
		// context there while the session file (and the caller's live messages) still hold the full
		// branch. Drop it so a failed compaction changes nothing.
		if len(m.entries) == prevLen+1 && m.entries[prevLen].ID == e.ID {
			m.entries = m.entries[:prevLen]
			delete(m.byID, e.ID)
			m.leafID = prevLeaf
		}
		return e, err
	}
	return e, nil
}

// BranchWithSummary branches from branchFromID (nil for root) and appends a branch_summary entry.
func (m *Manager) BranchWithSummary(branchFromID *string, summary string, details any, fromHook bool, usage *ai.Usage) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	fromID := "root"
	if m.leafID != nil {
		fromID = *m.leafID
	}
	if branchFromID == nil {
		m.leafID = nil
	} else {
		if _, ok := m.byID[*branchFromID]; !ok {
			return Entry{}, fmt.Errorf("entry %q not found", *branchFromID)
		}
		idCopy := *branchFromID
		m.leafID = &idCopy
	}
	return m.appendEntryLocked(Entry{
		Type:     EntryTypeBranchSummary,
		FromID:   fromID,
		Summary:  summary,
		Details:  details,
		FromHook: fromHook,
		Usage:    usage,
	})
}

// AppendCustomEntry appends extension/state metadata (e.g. "codemode-store") that does not enter LLM context.
func (m *Manager) AppendCustomEntry(customType string, data any) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.appendEntryLocked(Entry{
		Type:       EntryTypeCustom,
		CustomType: customType,
		Data:       data,
	})
}

// AppendCustomMessageEntry appends a custom_message entry that participates in LLM context.
func (m *Manager) AppendCustomMessageEntry(customType string, content any, display bool, details any) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rawContent, err := json.Marshal(content)
	if err != nil {
		return Entry{}, err
	}
	d := display
	return m.appendEntryLocked(Entry{
		Type:          EntryTypeCustomMessage,
		CustomType:    customType,
		CustomContent: rawContent,
		Display:       &d,
		Details:       details,
	})
}

// AppendContextEdit appends a branch-local edit (or nil replacement to omit targetID from context).
func (m *Manager) AppendContextEdit(targetID string, replacement *ContextReplacement) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.appendEntryLocked(Entry{
		Type:        EntryTypeContextEdit,
		TargetID:    targetID,
		Replacement: replacement,
	})
}

// AppendLabelChange sets or clears a bookmark label on targetID.
func (m *Manager) AppendLabelChange(targetID, label string) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.appendEntryLocked(Entry{
		Type:     EntryTypeLabel,
		TargetID: targetID,
		Label:    label,
	})
}

// AppendSessionInfo records a user-facing session name.
func (m *Manager) AppendSessionInfo(name string) (Entry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.appendEntryLocked(Entry{
		Type: EntryTypeSessionInfo,
		Name: name,
	})
}

// UnfinishedTail describes whether a session's active branch ended mid-turn
// due to an abrupt process exit, crash, or container restart.
type UnfinishedTail struct {
	// MissingToolCalls lists assistant tool calls on the trailing turn that
	// have no matching RoleToolResult entry yet, in original call order.
	MissingToolCalls []ai.ContentBlock
	// EndsWithUnansweredUser is true when the last conversational message on
	// the branch is a user prompt with no assistant reply yet.
	EndsWithUnansweredUser bool
	// LastUserText holds the trailing user prompt text when EndsWithUnansweredUser is true.
	LastUserText string
}

// Interrupted reports whether the active branch was cut off mid-turn.
func (u UnfinishedTail) Interrupted() bool {
	return len(u.MissingToolCalls) > 0 || u.EndsWithUnansweredUser
}

// InspectUnfinishedTail inspects the current branch projection for dangling
// unanswered tool calls or an unanswered trailing user prompt.
func (m *Manager) InspectUnfinishedTail() UnfinishedTail {
	proj := m.BuildProjection()
	return inspectMessagesTail(proj.Messages)
}

func inspectMessagesTail(msgs []ai.Message) UnfinishedTail {
	// Find the last non-system conversational message index.
	lastConv := -1
	for i := len(msgs) - 1; i >= 0; i-- {
		switch msgs[i].Role {
		case ai.RoleUser, ai.RoleAssistant, ai.RoleToolResult:
			lastConv = i
			break
		}
		if lastConv >= 0 {
			break
		}
	}
	if lastConv < 0 {
		return UnfinishedTail{}
	}
	if msgs[lastConv].Role == ai.RoleUser {
		return UnfinishedTail{
			EndsWithUnansweredUser: true,
			LastUserText:           msgs[lastConv].TextContent(),
		}
	}

	// Walk backward across trailing toolResult messages to locate their owning assistant message.
	asstIdx := -1
	answered := make(map[string]bool)
	for i := lastConv; i >= 0; i-- {
		role := msgs[i].Role
		if role == ai.RoleToolResult {
			if msgs[i].ToolCallID != "" {
				answered[msgs[i].ToolCallID] = true
			}
			continue
		}
		if role == ai.RoleAssistant {
			asstIdx = i
		}
		break
	}
	if asstIdx < 0 {
		return UnfinishedTail{}
	}
	var missing []ai.ContentBlock
	for _, tc := range msgs[asstIdx].ToolCalls() {
		if tc.ID != "" && !answered[tc.ID] {
			missing = append(missing, tc)
		}
	}
	return UnfinishedTail{MissingToolCalls: missing}
}

// DefaultInterruptedToolReceiptText is recorded for tool calls cut off by a crash or restart.
const DefaultInterruptedToolReceiptText = "Tool execution was interrupted because the host process exited before the tool finished; its side effects may or may not have completed."

// RepairInterruptedToolCalls appends synthetic RoleToolResult ("interrupted")
// entries for any dangling unanswered tool calls at the tail of the active
// branch, ensuring strict tool_use -> tool_result pairing on Anthropic, OpenAI
// Responses, and Gemini after a crash or force-quit. It returns the appended
// repair entries (empty when no dangling tool calls exist).
func (m *Manager) RepairInterruptedToolCalls(reason string) ([]Entry, error) {
	tail := m.InspectUnfinishedTail()
	if len(tail.MissingToolCalls) == 0 {
		return nil, nil
	}
	if strings.TrimSpace(reason) == "" {
		reason = DefaultInterruptedToolReceiptText
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	appended := make([]Entry, 0, len(tail.MissingToolCalls))
	for _, tc := range tail.MissingToolCalls {
		tr := ai.Message{
			Role:            ai.RoleToolResult,
			ToolCallID:      tc.ID,
			ToolName:        tc.Name,
			Content:         []ai.ContentBlock{ai.TextBlock(reason)},
			ContentIsBlocks: true,
			Details:         map[string]any{"interrupted": true},
			IsError:         true,
			Timestamp:       ai.NowMillis(),
		}
		e, err := m.appendEntryLocked(Entry{
			Type:    EntryTypeMessage,
			Message: &tr,
		})
		if err != nil {
			return appended, err
		}
		appended = append(appended, e)
	}
	return appended, nil
}

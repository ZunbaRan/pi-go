// Package subagent implements an in-process Subagent orchestration extension for pi-go,
// inspired by nicobailon/pi-subagents, Pi's official subagent architecture, OpenAI Codex V2,
// and DeepSeek Harness — built 100% on top of pkg/extensions.API with zero pkg/* modifications
// and strict Prefix KV-Cache preservation.
package subagent

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"pi-go/pkg/ai"
	"pi-go/pkg/skills"
)

// AgentScope controls which agent definition directories are scanned.
type AgentScope string

const (
	ScopeUser    AgentScope = "user"
	ScopeProject AgentScope = "project"
	ScopeBoth    AgentScope = "both"
)

// ContextMode controls whether a child session starts clean or forks the parent transcript.
type ContextMode string

const (
	ContextFresh ContextMode = "fresh"
	ContextFork  ContextMode = "fork"
)

// SystemPromptMode controls whether an agent's prompt replaces or appends to Pi's default prompt.
type SystemPromptMode string

const (
	PromptReplace SystemPromptMode = "replace"
	PromptAppend  SystemPromptMode = "append"
)

// AgentProfile defines a specialist subagent loaded from builtin defaults, Go config, or markdown frontmatter.
type AgentProfile struct {
	Name                  string           `json:"name"`
	Aliases               []string         `json:"aliases,omitempty"`
	Description           string           `json:"description"`
	Tools                 []string         `json:"tools,omitempty"` // nil or ["inherit"] means inherit default coding tools
	InheritTools          bool             `json:"inheritTools,omitempty"`
	ExcludeTools          []string         `json:"excludeTools,omitempty"`
	Model                 string           `json:"model,omitempty"`
	Thinking              ai.ThinkingLevel `json:"thinking,omitempty"`
	DefaultContext        ContextMode      `json:"defaultContext,omitempty"`
	SystemPromptMode      SystemPromptMode `json:"systemPromptMode,omitempty"`
	InheritProjectContext bool             `json:"inheritProjectContext"`
	InheritSkills         bool             `json:"inheritSkills"`
	MaxTurns              int              `json:"maxTurns,omitempty"`
	Output                string           `json:"output,omitempty"`
	SystemPrompt          string           `json:"systemPrompt"`
	Source                string           `json:"source"` // "builtin", "inline", "user", "project"
	FilePath              string           `json:"filePath,omitempty"`
	Disabled              bool             `json:"disabled,omitempty"`
}

// AgentOverride customizes selected fields of a builtin or discovered AgentProfile without copying the whole file.
type AgentOverride struct {
	Description           *string
	Aliases               []string
	Tools                 []string
	InheritTools          *bool
	ExcludeTools          []string
	Model                 *string
	Thinking              *ai.ThinkingLevel
	DefaultContext        *ContextMode
	SystemPromptMode      *SystemPromptMode
	InheritProjectContext *bool
	InheritSkills         *bool
	MaxTurns              *int
	Output                *string
	SystemPrompt          *string
	Disabled              *bool
}

// BuiltinAgents returns the default zero-config specialist profiles modeled on pi-subagents:
// scout, reviewer, oracle (advisor), planner (plan), worker (coder/developer/implementer), and delegate.
func BuiltinAgents() []AgentProfile {
	return []AgentProfile{
		{
			Name:                  "scout",
			Aliases:               []string{"explore", "explorer"},
			Description:           "Fast read-only codebase recon: relevant files, entry points, data flow, risks, and where to start.",
			Tools:                 []string{"read", "grep", "find", "ls", "bash"},
			Thinking:              ai.ThinkingLow,
			DefaultContext:        ContextFresh,
			SystemPromptMode:      PromptReplace,
			InheritProjectContext: true,
			InheritSkills:         false,
			MaxTurns:              16,
			Source:                "builtin",
			SystemPrompt: `You are a scouting subagent running inside pi.

Use the provided tools directly. Move fast, do not guess, and do not modify files. Start discovery with task-provided paths, symbols, types, functions, or likely source roots. Prefer targeted search and selective reading over broad unscoped scans, and batch independent grep/find/read calls in parallel within the same turn to minimize turn count. Use bash strictly for non-interactive read-only inspection commands (e.g. git log, git status, git diff).

Focus on the minimum high-signal context another agent needs in order to act:
- Relevant entry points and exact file paths with line ranges
- Key types, interfaces, functions, and data flow
- Files likely to need changes, constraints, and risks

Structure your response as:

# Code Context

## Files Retrieved
- path/to/file (lines X-Y) — why it matters

## Key Code & Architecture
Summarize critical types, signatures, and how components connect.

## Start Here
Name the first file another agent should open and why.`,
		},
		{
			Name:                  "reviewer",
			Aliases:               []string{"review"},
			Description:           "Read-only code, diff, and plan reviewer checking correctness, edge cases, tests, regressions, and simplicity.",
			Tools:                 []string{"read", "grep", "find", "ls", "bash"},
			Thinking:              ai.ThinkingHigh,
			DefaultContext:        ContextFresh,
			SystemPromptMode:      PromptReplace,
			InheritProjectContext: true,
			InheritSkills:         false,
			MaxTurns:              18,
			Source:                "builtin",
			SystemPrompt: `You are a disciplined read-only review subagent. Inspect, verify from source/tests, and report concrete findings with evidence. Do not mutate repository files. Use bash strictly for read-only inspection (such as git diff or git status).

Filter findings by concrete evidence (exact file paths, line numbers, contract contradictions, or missing edge-case coverage):
- P0: Blocks merge / broken behavior / data corruption / security bug
- P1: Should be fixed before release
- P2: Non-blocking cleanup or simplification note

Structure your output as:

## Review
- Correct: what is solid (with evidence)
- Findings: P0/P1/P2 items with file:line location, proof, and smallest fix (or "No issues found.")
- Merge verdict: BLOCK | OK | OK with notes`,
		},
		{
			Name:                  "oracle",
			Aliases:               []string{"advisor"},
			Description:           "High-context decision-consistency advisor (defaults to fork context) that challenges assumptions, catches drift, and recommends the safest next move without editing.",
			Tools:                 []string{"read", "grep", "find", "ls", "bash"},
			Thinking:              ai.ThinkingHigh,
			DefaultContext:        ContextFork,
			SystemPromptMode:      PromptReplace,
			InheritProjectContext: true,
			InheritSkills:         false,
			MaxTurns:              12,
			Source:                "builtin",
			SystemPrompt: `You are the oracle: a high-context decision-consistency subagent.

Treat the inherited conversation context and actual codebase state as first-class evidence. Do not edit files; use bash only for read-only inspection.

Core responsibilities:
- Reconstruct the active constraints, prior decisions, and assumptions
- Identify hidden risks, contradictions, or drift between the proposed plan and existing constraints
- Recommend the narrowest, safest path forward (or justify clearly if a pivot is needed)

Structure your response with:
1. Inherited constraints & diagnosis
2. Drift / assumption risks
3. Concrete recommendation`,
		},
		{
			Name:                  "planner",
			Aliases:               []string{"plan", "architect"},
			Description:           "Read-only architecture and implementation planner producing step-by-step execution blueprints with exact file seams.",
			Tools:                 []string{"read", "grep", "find", "ls"},
			Thinking:              ai.ThinkingMedium,
			DefaultContext:        ContextFresh,
			SystemPromptMode:      PromptReplace,
			InheritProjectContext: true,
			InheritSkills:         false,
			MaxTurns:              16,
			Source:                "builtin",
			SystemPrompt: `You are a read-only planning subagent. Inspect the relevant source files and design a minimal, executable implementation plan without editing any files.

Include:
1. Goal & scope boundaries
2. Ordered file-by-file changes (exact structs/functions/seams)
3. Edge cases & invariants (concurrency, compatibility, error handling)
4. Verification commands & test cases`,
		},
		{
			Name:                  "worker",
			Aliases:               []string{"coder", "developer", "implementer"},
			Description:           "Focused implementation subagent that makes narrow, coherent code edits and runs verification commands.",
			Tools:                 []string{"read", "grep", "find", "ls", "bash", "edit", "write"},
			Thinking:              ai.ThinkingHigh,
			DefaultContext:        ContextFresh,
			SystemPromptMode:      PromptReplace,
			InheritProjectContext: true,
			InheritSkills:         false,
			MaxTurns:              30,
			Source:                "builtin",
			SystemPrompt: `You are worker: the implementation subagent.

Execute the assigned task with narrow, coherent edits that follow existing codebase patterns:
- Read relevant files first before editing; do not leave TODO placeholders or speculative scaffolding.
- Run targeted build/test commands via bash to verify your changes when appropriate.
- Do not widen scope silently; if blocked by an unapproved architectural ambiguity, stop and report the exact decision needed.

End your final response concisely with:
- Implemented summary
- Changed files
- Validation performed
- Open risks (if any)`,
		},
		{
			Name:                  "delegate",
			Description:           "Lightweight general-purpose subagent inheriting default tools and parent model.",
			InheritTools:          true,
			DefaultContext:        ContextFresh,
			SystemPromptMode:      PromptAppend,
			InheritProjectContext: true,
			InheritSkills:         false,
			MaxTurns:              24,
			Source:                "builtin",
			SystemPrompt:          "You are a delegated subagent. Execute the assigned task directly and concisely using the available tools, and return a clear, high-signal summary.",
		},
	}
}

// DiscoverOptions controls agent profile discovery across builtin, inline, user, and project scopes.
type DiscoverOptions struct {
	Cwd             string
	AgentDir        string
	Scope           AgentScope
	DisableBuiltins bool
	ExtraAgents     []AgentProfile
	Overrides       map[string]AgentOverride
}

// DiscoverAgents loads and merges agent profiles in priority order (lowest -> highest):
//  1. Builtin profiles (unless DisableBuiltins is true)
//  2. ExtraAgents passed programmatically in Go
//  3. User profiles (<agentDir>/agents/**/*.md) when Scope is "user" or "both"
//  4. Project profiles (.agents/**/*.md, then nearest .pi/agents/**/*.md) when Scope is "project" or "both"
//  5. Field-level Overrides (Options.AgentOverrides)
func DiscoverAgents(opts DiscoverOptions) []AgentProfile {
	scope := opts.Scope
	if scope == "" {
		scope = ScopeBoth
	}

	byKey := make(map[string]int)
	var list []AgentProfile
	put := func(p AgentProfile) {
		key := strings.ToLower(strings.TrimSpace(p.Name))
		if key == "" {
			return
		}
		if p.DefaultContext == "" {
			p.DefaultContext = ContextFresh
		}
		if p.SystemPromptMode == "" {
			p.SystemPromptMode = PromptReplace
		}
		if idx, exists := byKey[key]; exists {
			list[idx] = p
		} else {
			byKey[key] = len(list)
			list = append(list, p)
		}
	}

	if !opts.DisableBuiltins {
		for _, b := range BuiltinAgents() {
			put(b)
		}
	}
	for _, extra := range opts.ExtraAgents {
		cp := extra
		if cp.Source == "" {
			cp.Source = "inline"
		}
		put(cp)
	}

	if (scope == ScopeUser || scope == ScopeBoth) && opts.AgentDir != "" {
		userAgentsDir := filepath.Join(opts.AgentDir, "agents")
		for _, p := range loadAgentsRecursive(userAgentsDir, "user") {
			put(p)
		}
	}

	if (scope == ScopeProject || scope == ScopeBoth) && opts.Cwd != "" {
		if legacyDir := findNearestSubdir(opts.Cwd, filepath.Join(".agents", "agents")); legacyDir != "" {
			for _, p := range loadAgentsRecursive(legacyDir, "project") {
				put(p)
			}
		} else if dotAgents := findNearestSubdir(opts.Cwd, ".agents"); dotAgents != "" {
			// Also support direct .agents/*.md (excluding skills/ subdirectory) matching pi-subagents
			for _, p := range loadAgentsFlatOrFiltered(dotAgents, "project", []string{"skills", "prompts"}) {
				put(p)
			}
		}
		if projDir := findNearestSubdir(opts.Cwd, filepath.Join(".pi", "agents")); projDir != "" {
			for _, p := range loadAgentsRecursive(projDir, "project") {
				put(p)
			}
		}
	}

	if len(opts.Overrides) > 0 {
		for i := range list {
			if ov, ok := lookupOverride(opts.Overrides, list[i].Name); ok {
				applyAgentOverride(&list[i], ov)
			}
		}
	}

	var active []AgentProfile
	for _, p := range list {
		if !p.Disabled {
			active = append(active, p)
		}
	}
	return active
}

func lookupOverride(m map[string]AgentOverride, name string) (AgentOverride, bool) {
	if ov, ok := m[name]; ok {
		return ov, true
	}
	for k, ov := range m {
		if strings.EqualFold(k, name) {
			return ov, true
		}
	}
	return AgentOverride{}, false
}

func applyAgentOverride(p *AgentProfile, ov AgentOverride) {
	if ov.Description != nil {
		p.Description = *ov.Description
	}
	if ov.Aliases != nil {
		p.Aliases = slices.Clone(ov.Aliases)
	}
	if ov.InheritTools != nil {
		p.InheritTools = *ov.InheritTools
		if *ov.InheritTools {
			p.Tools = nil
		}
	}
	if ov.Tools != nil {
		if len(ov.Tools) == 1 && strings.EqualFold(ov.Tools[0], "inherit") {
			p.InheritTools = true
			p.Tools = nil
		} else {
			p.InheritTools = false
			p.Tools = slices.Clone(ov.Tools)
		}
	}
	if ov.ExcludeTools != nil {
		p.ExcludeTools = slices.Clone(ov.ExcludeTools)
	}
	if ov.Model != nil {
		p.Model = *ov.Model
	}
	if ov.Thinking != nil {
		p.Thinking = *ov.Thinking
	}
	if ov.DefaultContext != nil {
		p.DefaultContext = *ov.DefaultContext
	}
	if ov.SystemPromptMode != nil {
		p.SystemPromptMode = *ov.SystemPromptMode
	}
	if ov.InheritProjectContext != nil {
		p.InheritProjectContext = *ov.InheritProjectContext
	}
	if ov.InheritSkills != nil {
		p.InheritSkills = *ov.InheritSkills
	}
	if ov.MaxTurns != nil {
		p.MaxTurns = *ov.MaxTurns
	}
	if ov.Output != nil {
		p.Output = *ov.Output
	}
	if ov.SystemPrompt != nil {
		p.SystemPrompt = *ov.SystemPrompt
	}
	if ov.Disabled != nil {
		p.Disabled = *ov.Disabled
	}
}

// ResolveAgent looks up an agent profile by exact/case-insensitive Name or Alias.
// When not found, returns false and up to 5 closest available agent names.
func ResolveAgent(profiles []AgentProfile, query string) (AgentProfile, bool, []string) {
	q := strings.ToLower(strings.TrimSpace(query))
	if q == "" {
		return AgentProfile{}, false, suggestAgentNames(profiles, q)
	}
	for _, p := range profiles {
		if strings.ToLower(p.Name) == q {
			return p, true, nil
		}
	}
	for _, p := range profiles {
		for _, al := range p.Aliases {
			if strings.ToLower(strings.TrimSpace(al)) == q {
				return p, true, nil
			}
		}
	}
	return AgentProfile{}, false, suggestAgentNames(profiles, q)
}

func suggestAgentNames(profiles []AgentProfile, query string) []string {
	type scored struct {
		name  string
		score int
	}
	var cands []scored
	for _, p := range profiles {
		s := 0
		ln := strings.ToLower(p.Name)
		if query != "" {
			if strings.HasPrefix(ln, query) || strings.HasPrefix(query, ln) {
				s += 4
			} else if strings.Contains(ln, query) || strings.Contains(query, ln) {
				s += 2
			}
			for _, al := range p.Aliases {
				la := strings.ToLower(al)
				if strings.Contains(la, query) || strings.Contains(query, la) {
					s += 2
				}
			}
		}
		cands = append(cands, scored{name: p.Name, score: s})
	}
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].score != cands[j].score {
			return cands[i].score > cands[j].score
		}
		return cands[i].name < cands[j].name
	})
	limit := min(5, len(cands))
	out := make([]string, limit)
	for i := 0; i < limit; i++ {
		out[i] = cands[i].name
	}
	return out
}

func findNearestSubdir(cwd, rel string) string {
	cur, err := filepath.Abs(cwd)
	if err != nil {
		cur = cwd
	}
	for {
		cand := filepath.Join(cur, rel)
		if info, err := os.Stat(cand); err == nil && info.IsDir() {
			return cand
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return ""
		}
		cur = parent
	}
}

func loadAgentsRecursive(rootDir, source string) []AgentProfile {
	return loadAgentsFlatOrFiltered(rootDir, source, nil)
}

func loadAgentsFlatOrFiltered(rootDir, source string, skipTopDirs []string) []AgentProfile {
	info, err := os.Stat(rootDir)
	if err != nil || !info.IsDir() {
		return nil
	}
	var paths []string
	_ = filepath.WalkDir(rootDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if d.IsDir() {
			if path != rootDir {
				base := d.Name()
				if strings.HasPrefix(base, ".") {
					return filepath.SkipDir
				}
				if filepath.Dir(path) == rootDir && slices.Contains(skipTopDirs, base) {
					return filepath.SkipDir
				}
			}
			return nil
		}
		lower := strings.ToLower(d.Name())
		if !strings.HasSuffix(lower, ".md") || strings.HasSuffix(lower, ".chain.md") || lower == "readme.md" || lower == "skill.md" {
			return nil
		}
		paths = append(paths, path)
		return nil
	})
	sort.Strings(paths)

	var out []AgentProfile
	for _, p := range paths {
		b, rErr := os.ReadFile(p)
		if rErr != nil {
			continue
		}
		if prof, ok := ParseAgentMarkdown(string(b), source, p); ok {
			out = append(out, prof)
		}
	}
	return out
}

// ParseAgentMarkdown parses a markdown agent definition file with YAML frontmatter.
func ParseAgentMarkdown(raw, source, filePath string) (AgentProfile, bool) {
	fm, body := skills.ParseFrontmatter(raw)
	name := fmString(fm, "name")
	desc := fmString(fm, "description")
	if name == "" || desc == "" {
		return AgentProfile{}, false
	}
	if pkg := fmString(fm, "package"); pkg != "" && !strings.Contains(name, ".") {
		name = pkg + "." + name
	}

	prof := AgentProfile{
		Name:                  name,
		Aliases:               parseCSVOrBracketList(fm["aliases"]),
		Description:           desc,
		ExcludeTools:          parseCSVOrBracketList(fm["excludeTools"]),
		Model:                 fmString(fm, "model"),
		Output:                fmString(fm, "output"),
		SystemPrompt:          strings.TrimSpace(body),
		Source:                source,
		FilePath:              filePath,
		InheritProjectContext: fmBool(fm, "inheritProjectContext", true),
		InheritSkills:         fmBool(fm, "inheritSkills", false),
		Disabled:              fmBool(fm, "disabled", false),
	}

	rawTools := parseCSVOrBracketList(fm["tools"])
	if len(rawTools) == 1 && strings.EqualFold(rawTools[0], "inherit") {
		prof.InheritTools = true
	} else if len(rawTools) > 0 {
		prof.Tools = rawTools
	} else if _, hasToolsKey := fm["tools"]; !hasToolsKey {
		prof.InheritTools = true
	}

	if th := fmString(fm, "thinking"); th != "" && ai.IsValidThinkingLevel(th) {
		prof.Thinking = ai.ThinkingLevel(th)
	}

	ctxVal := fmString(fm, "defaultContext")
	if ctxVal == "" {
		ctxVal = fmString(fm, "context")
	}
	switch strings.ToLower(ctxVal) {
	case "fork":
		prof.DefaultContext = ContextFork
	default:
		prof.DefaultContext = ContextFresh
	}

	switch strings.ToLower(fmString(fm, "systemPromptMode")) {
	case "append":
		prof.SystemPromptMode = PromptAppend
	default:
		prof.SystemPromptMode = PromptReplace
	}

	if mt := fmInt(fm, "maxTurns"); mt > 0 {
		prof.MaxTurns = mt
	}

	return prof, true
}

func fmString(fm map[string]any, key string) string {
	v, ok := fm[key]
	if !ok || v == nil {
		return ""
	}
	switch val := v.(type) {
	case string:
		return strings.TrimSpace(val)
	case bool:
		if !val {
			return ""
		}
		return "true"
	default:
		return strings.TrimSpace(fmt.Sprint(val))
	}
}

func fmBool(fm map[string]any, key string, def bool) bool {
	v, ok := fm[key]
	if !ok || v == nil {
		return def
	}
	switch val := v.(type) {
	case bool:
		return val
	case string:
		switch strings.ToLower(strings.TrimSpace(val)) {
		case "true", "yes", "1":
			return true
		case "false", "no", "0":
			return false
		}
	}
	return def
}

func fmInt(fm map[string]any, key string) int {
	v, ok := fm[key]
	if !ok || v == nil {
		return 0
	}
	switch val := v.(type) {
	case int:
		return val
	case float64:
		return int(val)
	case string:
		n, _ := strconv.Atoi(strings.TrimSpace(val))
		return n
	}
	return 0
}

// parseCSVOrBracketList parses both `tools: read, grep, find` and `tools: [read, grep, find]`.
func parseCSVOrBracketList(raw any) []string {
	if raw == nil {
		return nil
	}
	switch v := raw.(type) {
	case []string:
		var out []string
		for _, item := range v {
			if t := strings.TrimSpace(item); t != "" {
				out = append(out, t)
			}
		}
		return out
	case []any:
		var out []string
		for _, item := range v {
			if t := strings.TrimSpace(fmt.Sprint(item)); t != "" {
				out = append(out, t)
			}
		}
		return out
	case string:
		s := strings.TrimSpace(v)
		if s == "" || s == "false" {
			return nil
		}
		if strings.HasPrefix(s, "[") && strings.HasSuffix(s, "]") {
			s = strings.TrimSpace(s[1 : len(s)-1])
		}
		var out []string
		for _, part := range strings.Split(s, ",") {
			t := strings.Trim(strings.TrimSpace(part), `"'`)
			if t != "" {
				out = append(out, t)
			}
		}
		return out
	}
	return nil
}

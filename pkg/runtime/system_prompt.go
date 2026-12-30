// Package runtime orchestrates Agent, SessionManager, Compaction, Built-in Tools,
// MCP servers, Tool Search, Codemode, Auto-Retry, and System Prompt assembly
// (matching @earendil-works/pi-coding-agent/core/agent-session v1.9.0).
package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"pi-go/pkg/ai"
	"pi-go/pkg/skills"
)

// ContextFile represents a loaded project instruction file (AGENTS.md or CLAUDE.md).
type ContextFile struct {
	Path    string
	Content string
}

// SystemPromptOptions configures structured system prompt generation.
type SystemPromptOptions struct {
	CustomPrompt       string
	ForceSystemPrompt  *string
	SelectedTools      []string
	HiddenTools        []string
	ToolSnippets       map[string]string
	ToolGuidelines     map[string][]string
	PromptGuidelines   []string
	AppendSystemPrompt string
	CustomSections     map[string]string
	Cwd                string
	ContextFiles       []ContextFile
	Skills             []skills.Skill
}

// CloneSystemPromptOptions returns a deep mutable copy of opts so before_agent_start hooks
// can mutate fields for a single turn without corrupting base session state.
func CloneSystemPromptOptions(opts SystemPromptOptions) SystemPromptOptions {
	cp := opts
	if opts.ForceSystemPrompt != nil {
		s := *opts.ForceSystemPrompt
		cp.ForceSystemPrompt = &s
	}
	cp.SelectedTools = slices.Clone(opts.SelectedTools)
	cp.HiddenTools = slices.Clone(opts.HiddenTools)
	if opts.ToolSnippets != nil {
		cp.ToolSnippets = make(map[string]string, len(opts.ToolSnippets))
		for k, v := range opts.ToolSnippets {
			cp.ToolSnippets[k] = v
		}
	} else {
		cp.ToolSnippets = make(map[string]string)
	}
	if opts.ToolGuidelines != nil {
		cp.ToolGuidelines = make(map[string][]string, len(opts.ToolGuidelines))
		for k, v := range opts.ToolGuidelines {
			cp.ToolGuidelines[k] = slices.Clone(v)
		}
	} else {
		cp.ToolGuidelines = make(map[string][]string)
	}
	cp.PromptGuidelines = slices.Clone(opts.PromptGuidelines)
	if opts.CustomSections != nil {
		cp.CustomSections = make(map[string]string, len(opts.CustomSections))
		for k, v := range opts.CustomSections {
			cp.CustomSections[k] = v
		}
	} else {
		cp.CustomSections = make(map[string]string)
	}
	cp.ContextFiles = slices.Clone(opts.ContextFiles)
	cp.Skills = slices.Clone(opts.Skills)
	return cp
}

var contextFileCandidates = []string{"AGENTS.override.md", "AGENTS.md", "CLAUDE.md"}

func stripUTF8BOM(s string) string {
	return strings.TrimPrefix(s, "\uFEFF")
}

func loadContextFileFromDir(dir string) *ContextFile {
	for _, name := range contextFileCandidates {
		p := filepath.Join(dir, name)
		info, err := os.Stat(p)
		if err != nil || info.IsDir() {
			continue
		}
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		return &ContextFile{
			Path:    p,
			Content: stripUTF8BOM(string(b)),
		}
	}
	return nil
}

// canonicalPathKey returns the identity of p for deduplication: its absolute path with symlinks
// resolved, so one file reached through a symlinked directory or a symlinked file counts once
// (Pi 1.10.0). A path that cannot be resolved (it does not exist, for example) is keyed by its
// cleaned absolute form.
func canonicalPathKey(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		abs = filepath.Clean(p)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return resolved
	}
	return abs
}

// LoadProjectContextFiles walks from agentDir and cwd ancestors collecting AGENTS.md / CLAUDE.md.
// A file the agent dir and an ancestor directory both reach (through a symlink) is added once.
func LoadProjectContextFiles(cwd, agentDir string) []ContextFile {
	var out []ContextFile
	seen := make(map[string]bool)

	if agentDir != "" {
		if absAgent, err := filepath.Abs(agentDir); err == nil {
			if cf := loadContextFileFromDir(absAgent); cf != nil {
				out = append(out, *cf)
				seen[canonicalPathKey(cf.Path)] = true
			}
		}
	}

	absCwd, err := filepath.Abs(cwd)
	if err != nil {
		absCwd = cwd
	}
	var ancestors []ContextFile
	cur := absCwd
	for {
		if cf := loadContextFileFromDir(cur); cf != nil {
			if key := canonicalPathKey(cf.Path); !seen[key] {
				ancestors = append([]ContextFile{*cf}, ancestors...)
				seen[key] = true
			}
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	out = append(out, ancestors...)
	return out
}

// ResolvePromptInput resolves a CLI prompt string or file path (if it points to an existing regular file).
func ResolvePromptInput(val, cwd string) string {
	if val == "" {
		return ""
	}
	cand := val
	if !filepath.IsAbs(cand) && cwd != "" {
		cand = filepath.Join(cwd, cand)
	}
	if info, err := os.Stat(cand); err == nil && !info.IsDir() {
		if b, rErr := os.ReadFile(cand); rErr == nil {
			return stripUTF8BOM(string(b))
		}
	}
	return val
}

// DiscoverSystemPromptFiles loads SYSTEM.md and APPEND_SYSTEM.md from <cwd>/.pi or <agentDir>.
func DiscoverSystemPromptFiles(cwd, agentDir string) (systemMD string, appendMD string) {
	var sysDirs []string
	if cwd != "" {
		sysDirs = append(sysDirs, filepath.Join(cwd, ".pi"))
	}
	if agentDir != "" {
		sysDirs = append(sysDirs, agentDir)
	}
	for _, d := range sysDirs {
		p := filepath.Join(d, "SYSTEM.md")
		if b, err := os.ReadFile(p); err == nil {
			systemMD = strings.TrimSpace(stripUTF8BOM(string(b)))
			break
		}
	}
	var appendParts []string
	// Global APPEND_SYSTEM.md first, then project-local .pi/APPEND_SYSTEM.md
	for i := len(sysDirs) - 1; i >= 0; i-- {
		p := filepath.Join(sysDirs[i], "APPEND_SYSTEM.md")
		if b, err := os.ReadFile(p); err == nil {
			trimmed := strings.TrimSpace(stripUTF8BOM(string(b)))
			if trimmed != "" {
				appendParts = append(appendParts, trimmed)
			}
		}
	}
	appendMD = strings.Join(appendParts, "\n\n")
	return systemMD, appendMD
}

func buildRulesSection(declaredTools []string, toolGuidelines map[string][]string, extraGuidelines []string) string {
	var rules []string
	seen := make(map[string]bool)
	addRule := func(r string) {
		norm := strings.TrimSpace(r)
		if norm == "" || seen[norm] {
			return
		}
		seen[norm] = true
		rules = append(rules, norm)
	}

	hasBash := slices.Contains(declaredTools, "bash")
	hasPS := slices.Contains(declaredTools, "powershell")
	hasGrep := slices.Contains(declaredTools, "grep")
	hasFind := slices.Contains(declaredTools, "find")
	hasLs := slices.Contains(declaredTools, "ls")
	if (hasBash || hasPS) && !hasGrep && !hasFind && !hasLs {
		switch {
		case hasBash && hasPS:
			addRule("Use bash or PowerShell for file operations like listing, searching, and finding files")
		case hasPS:
			addRule("Use PowerShell for file operations like listing, searching, and finding files")
		default:
			addRule("Use bash for file operations like ls, rg, find")
		}
	}
	for _, name := range declaredTools {
		for _, g := range toolGuidelines[name] {
			addRule(g)
		}
	}
	for _, g := range extraGuidelines {
		addRule(g)
	}
	addRule("Be concise in your responses")
	addRule("Show file paths clearly when working with files")

	lines := make([]string, len(rules))
	for i, r := range rules {
		lines[i] = "- " + r
	}
	return strings.Join(lines, "\n")
}

// BuildSystemPromptSections builds Pi 1.7.0's ordered section map (`preamble`, `tools`, `rules`, `addendum`, `project_context`, `cwd`).
// Note: Go maps are unordered, so BuildSystemPrompt renders them in canonical Pi section order while also populating Sections.
func BuildSystemPromptSections(opts SystemPromptOptions) (orderedKeys []string, sections map[string]string) {
	sections = make(map[string]string)
	var keys []string
	put := func(k, v string) {
		if k != "preamble" {
			v = fmt.Sprintf("<%s>\n%s\n</%s>", k, v, k)
		}
		if _, exists := sections[k]; !exists {
			keys = append(keys, k)
		}
		sections[k] = v
	}

	var declared []string
	for _, name := range opts.SelectedTools {
		if !slices.Contains(opts.HiddenTools, name) {
			declared = append(declared, name)
		}
	}

	if opts.CustomPrompt != "" {
		put("preamble", opts.CustomPrompt)
	} else {
		put("preamble", "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.")
		var toolLines []string
		for _, name := range declared {
			if snip := opts.ToolSnippets[name]; snip != "" {
				toolLines = append(toolLines, fmt.Sprintf("- %s: %s", name, snip))
			}
		}
		toolsBody := "(none)"
		if len(toolLines) > 0 {
			toolsBody = strings.Join(toolLines, "\n")
		}
		put("tools", toolsBody+"\n\nAdditional tools may be available.")
		put("rules", buildRulesSection(declared, opts.ToolGuidelines, opts.PromptGuidelines))
	}

	if opts.AppendSystemPrompt != "" {
		put("addendum", opts.AppendSystemPrompt)
	}
	if len(opts.ContextFiles) > 0 {
		parts := make([]string, 0, len(opts.ContextFiles)+1)
		parts = append(parts, "Project-specific instructions and guidelines:")
		for _, cf := range opts.ContextFiles {
			parts = append(parts, fmt.Sprintf("<project_instructions path=%q>\n%s\n</project_instructions>", cf.Path, cf.Content))
		}
		put("project_context", strings.Join(parts, "\n\n"))
	}
	if len(opts.Skills) > 0 {
		readTool := ""
		if slices.Contains(declared, "read") {
			readTool = "read"
		} else if slices.Contains(declared, "bash") {
			readTool = "bash"
		} else if slices.Contains(opts.SelectedTools, "read") || slices.Contains(opts.SelectedTools, "bash") {
			readTool = "indirect"
		}
		if readTool != "" {
			if skillsXML := strings.TrimSpace(skills.FormatForPrompt(opts.Skills, readTool)); skillsXML != "" {
				put("skills", skillsXML)
			}
		}
	}
	if opts.Cwd != "" {
		put("cwd", filepath.ToSlash(opts.Cwd))
	}
	if len(opts.CustomSections) > 0 {
		customKeys := make([]string, 0, len(opts.CustomSections))
		for k, v := range opts.CustomSections {
			if v != "" && k != "preamble" {
				customKeys = append(customKeys, k)
			}
		}
		slices.Sort(customKeys)
		for _, k := range customKeys {
			put(k, opts.CustomSections[k])
		}
	}
	return keys, sections
}

// BuildSystemPrompt renders the full system prompt text in Pi's canonical section order.
func BuildSystemPrompt(opts SystemPromptOptions) string {
	if opts.ForceSystemPrompt != nil {
		return *opts.ForceSystemPrompt
	}
	keys, secs := BuildSystemPromptSections(opts)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		if v := secs[k]; v != "" {
			parts = append(parts, v)
		}
	}
	return strings.Join(parts, "\n\n")
}

// CreateStructuredSystemMessage constructs the initial RoleSystem message with Sections populated.
func CreateStructuredSystemMessage(opts SystemPromptOptions, tools []ai.ToolDeclaration) ai.Message {
	if opts.ForceSystemPrompt != nil {
		return ai.Message{
			Role:       ai.RoleSystem,
			RawText:    *opts.ForceSystemPrompt,
			ToolsAdded: slices.Clone(tools),
			Timestamp:  ai.NowMillis(),
		}
	}
	_, secs := BuildSystemPromptSections(opts)
	secPtrs := make(map[string]*string, len(secs))
	for k, v := range secs {
		val := v
		secPtrs[k] = &val
	}
	return ai.Message{
		Role:       ai.RoleSystem,
		RawText:    "",
		Sections:   secPtrs,
		ToolsAdded: slices.Clone(tools),
		Timestamp:  ai.NowMillis(),
	}
}

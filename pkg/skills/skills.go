// Package skills implements Agent Skills discovery, YAML frontmatter parsing,
// validation diagnostics, XML system-prompt formatting, and /skill:<name> expansion
// (matching @earendil-works/pi-coding-agent/core/skills v1.7.0).
package skills

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

const (
	MaxNameLength        = 64
	MaxDescriptionLength = 1024
	BuiltinPathPrefix    = "builtin:"
)

// SourceScope identifies where a resource came from.
type SourceScope string

const (
	ScopeUser      SourceScope = "user"
	ScopeProject   SourceScope = "project"
	ScopeTemporary SourceScope = "temporary"
)

// SourceOrigin identifies whether a resource came from a package or top-level directory.
type SourceOrigin string

const (
	OriginTopLevel SourceOrigin = "top-level"
	OriginPackage  SourceOrigin = "package"
)

// SourceInfo matches Pi's SourceInfo metadata attached to skills, prompts, commands, and tools.
type SourceInfo struct {
	Path    string       `json:"path"`
	Source  string       `json:"source"`
	Scope   SourceScope  `json:"scope"`
	Origin  SourceOrigin `json:"origin"`
	BaseDir string       `json:"baseDir,omitempty"`
}

// CreateSyntheticSourceInfo constructs a SourceInfo with Pi's defaults (scope="temporary", origin="top-level").
func CreateSyntheticSourceInfo(p, source string, scope SourceScope, baseDir string) SourceInfo {
	if scope == "" {
		scope = ScopeTemporary
	}
	return SourceInfo{
		Path:    p,
		Source:  source,
		Scope:   scope,
		Origin:  OriginTopLevel,
		BaseDir: baseDir,
	}
}

// Collision describes a duplicate resource name collision.
type Collision struct {
	ResourceType string `json:"resourceType"`
	Name         string `json:"name"`
	WinnerPath   string `json:"winnerPath"`
	LoserPath    string `json:"loserPath"`
}

// Diagnostic reports a warning, error, or collision encountered while loading resources.
type Diagnostic struct {
	Type      string     `json:"type"` // "warning", "error", "collision"
	Message   string     `json:"message"`
	Path      string     `json:"path,omitempty"`
	Collision *Collision `json:"collision,omitempty"`
}

// Skill represents a loaded Agent Skill (SKILL.md or direct root .md).
type Skill struct {
	Name                   string     `json:"name"`
	Description            string     `json:"description"`
	FilePath               string     `json:"filePath"`
	BaseDir                string     `json:"baseDir"`
	SourceInfo             SourceInfo `json:"sourceInfo"`
	DisableModelInvocation bool       `json:"disableModelInvocation"`
}

// LoadResult holds discovered skills and any validation/collision diagnostics.
type LoadResult struct {
	Skills      []Skill
	Diagnostics []Diagnostic
}

// LoadOptions configures Load().
type LoadOptions struct {
	Cwd               string
	AgentDir          string
	SkillPaths        []string
	IncludeDefaults   bool
	IncludeUserAgents bool // When true, also scans ~/.agents/skills
}

var validSkillNameRe = regexp.MustCompile(`^[a-z0-9-]+$`)

// ParseFrontmatter extracts YAML frontmatter (--- ... ---) and markdown body in pure Go.
// Supports single-line scalars, quoted strings, booleans, and folded/literal multiline blocks (> / |).
func ParseFrontmatter(raw string) (map[string]any, string) {
	norm := strings.ReplaceAll(strings.TrimPrefix(raw, "\uFEFF"), "\r\n", "\n")
	norm = strings.ReplaceAll(norm, "\r", "\n")
	if !strings.HasPrefix(norm, "---\n") && norm != "---" {
		return map[string]any{}, norm
	}
	endIdx := strings.Index(norm[3:], "\n---")
	if endIdx < 0 {
		return map[string]any{}, norm
	}
	yamlBlock := norm[4 : 3+endIdx]
	rest := norm[3+endIdx+4:]
	if strings.HasPrefix(rest, "\n") {
		rest = rest[1:]
	}
	body := strings.TrimSpace(rest)
	return parseSimpleYAMLMap(yamlBlock), body
}

// StripFrontmatter returns the trimmed markdown body without YAML frontmatter.
func StripFrontmatter(raw string) string {
	_, body := ParseFrontmatter(raw)
	return body
}

func parseSimpleYAMLMap(yamlText string) map[string]any {
	out := make(map[string]any)
	lines := strings.Split(yamlText, "\n")
	for i := 0; i < len(lines); i++ {
		line := lines[i]
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		// Only top-level keys (no leading indentation)
		if line[0] == ' ' || line[0] == '\t' {
			continue
		}
		colon := strings.IndexByte(line, ':')
		if colon <= 0 {
			continue
		}
		key := strings.TrimSpace(line[:colon])
		valRaw := strings.TrimSpace(line[colon+1:])

		if valRaw == "|" || valRaw == "|-" || valRaw == ">" || valRaw == ">-" {
			folded := strings.HasPrefix(valRaw, ">")
			var blockLines []string
			baseIndent := -1
			for i+1 < len(lines) {
				next := lines[i+1]
				if strings.TrimSpace(next) == "" {
					blockLines = append(blockLines, "")
					i++
					continue
				}
				ind := countIndent(next)
				if ind == 0 {
					break
				}
				if baseIndent < 0 {
					baseIndent = ind
				}
				cut := min(ind, baseIndent)
				blockLines = append(blockLines, next[cut:])
				i++
			}
			for len(blockLines) > 0 && blockLines[len(blockLines)-1] == "" {
				blockLines = blockLines[:len(blockLines)-1]
			}
			if folded {
				out[key] = joinFoldedLines(blockLines)
			} else {
				out[key] = strings.Join(blockLines, "\n")
			}
			continue
		}

		// Handle continuation indented lines for plain multiline YAML values
		if valRaw == "" {
			var contLines []string
			for i+1 < len(lines) {
				next := lines[i+1]
				if strings.TrimSpace(next) == "" {
					i++
					continue
				}
				if countIndent(next) == 0 {
					break
				}
				contLines = append(contLines, strings.TrimSpace(next))
				i++
			}
			if len(contLines) > 0 {
				out[key] = strings.Join(contLines, " ")
			} else {
				out[key] = ""
			}
			continue
		}

		out[key] = parseYAMLScalar(valRaw)
	}
	return out
}

func countIndent(s string) int {
	n := 0
	for i := 0; i < len(s); i++ {
		if s[i] == ' ' {
			n++
		} else if s[i] == '\t' {
			n += 2
		} else {
			break
		}
	}
	return n
}

func joinFoldedLines(lines []string) string {
	var parts []string
	var cur []string
	for _, l := range lines {
		if l == "" {
			if len(cur) > 0 {
				parts = append(parts, strings.Join(cur, " "))
				cur = nil
			}
			parts = append(parts, "")
		} else {
			cur = append(cur, strings.TrimSpace(l))
		}
	}
	if len(cur) > 0 {
		parts = append(parts, strings.Join(cur, " "))
	}
	return strings.Join(parts, "\n")
}

func parseYAMLScalar(s string) any {
	if len(s) >= 2 && ((s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'')) {
		unq := s[1 : len(s)-1]
		if s[0] == '"' {
			unq = strings.ReplaceAll(unq, `\"`, `"`)
			unq = strings.ReplaceAll(unq, `\n`, "\n")
		} else {
			unq = strings.ReplaceAll(unq, `''`, `'`)
		}
		return unq
	}
	// Strip trailing inline comment unless inside quotes
	if idx := strings.Index(s, " #"); idx >= 0 {
		s = strings.TrimSpace(s[:idx])
	}
	switch strings.ToLower(s) {
	case "true":
		return true
	case "false":
		return false
	default:
		return s
	}
}

func validateName(name string) []string {
	var errs []string
	if len(name) > MaxNameLength {
		errs = append(errs, fmt.Sprintf("name exceeds %d characters (%d)", MaxNameLength, len(name)))
	}
	if !validSkillNameRe.MatchString(name) {
		errs = append(errs, "name contains invalid characters (must be lowercase a-z, 0-9, hyphens only)")
	}
	if strings.HasPrefix(name, "-") || strings.HasSuffix(name, "-") {
		errs = append(errs, "name must not start or end with a hyphen")
	}
	if strings.Contains(name, "--") {
		errs = append(errs, "name must not contain consecutive hyphens")
	}
	return errs
}

func validateDescription(desc string) []string {
	if strings.TrimSpace(desc) == "" {
		return []string{"description is required"}
	}
	if len(desc) > MaxDescriptionLength {
		return []string{fmt.Sprintf("description exceeds %d characters (%d)", MaxDescriptionLength, len(desc))}
	}
	return nil
}

func makeSkillSourceInfo(filePath, baseDir, source string) SourceInfo {
	switch source {
	case "user":
		return CreateSyntheticSourceInfo(filePath, "local", ScopeUser, baseDir)
	case "project":
		return CreateSyntheticSourceInfo(filePath, "local", ScopeProject, baseDir)
	case "path":
		return CreateSyntheticSourceInfo(filePath, "local", ScopeTemporary, baseDir)
	default:
		return CreateSyntheticSourceInfo(filePath, source, ScopeTemporary, baseDir)
	}
}

func loadSkillFromFile(filePath, source string) (*Skill, []Diagnostic) {
	var diags []Diagnostic
	isDeclared := filepath.Base(filePath) == "SKILL.md"
	raw, err := os.ReadFile(filePath)
	if err != nil {
		diags = append(diags, Diagnostic{Type: "warning", Message: err.Error(), Path: filePath})
		return nil, diags
	}
	fm, _ := ParseFrontmatter(string(raw))
	desc, _ := fm["description"].(string)
	hasDesc := strings.TrimSpace(desc) != ""
	if !isDeclared && !hasDesc {
		return nil, diags
	}

	skillDir := filepath.Dir(filePath)
	parentName := filepath.Base(skillDir)
	for _, e := range validateDescription(desc) {
		diags = append(diags, Diagnostic{Type: "warning", Message: e, Path: filePath})
	}
	fmName, _ := fm["name"].(string)
	name := fmName
	if name == "" {
		name = parentName
	}
	for _, e := range validateName(name) {
		diags = append(diags, Diagnostic{Type: "warning", Message: e, Path: filePath})
	}
	if !hasDesc {
		return nil, diags
	}
	disableModel, _ := fm["disable-model-invocation"].(bool)
	return &Skill{
		Name:                   name,
		Description:            desc,
		FilePath:               filePath,
		BaseDir:                skillDir,
		SourceInfo:             makeSkillSourceInfo(filePath, skillDir, source),
		DisableModelInvocation: disableModel,
	}, diags
}

// LoadFromDir scans dir according to Pi's Agent Skills discovery rules:
// - If a directory contains SKILL.md, treat it as a skill root and do not recurse further.
// - Otherwise, load direct .md children in the root and recurse into subdirectories to find SKILL.md.
func LoadFromDir(dir, source string) LoadResult {
	return loadFromDirInternal(dir, source, true)
}

func loadFromDirInternal(dir, source string, includeRootFiles bool) LoadResult {
	var res LoadResult
	entries, err := os.ReadDir(dir)
	if err != nil {
		return res
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })

	for _, entry := range entries {
		if entry.Name() != "SKILL.md" {
			continue
		}
		full := filepath.Join(dir, entry.Name())
		info, sErr := os.Stat(full)
		if sErr != nil || info.IsDir() {
			continue
		}
		sk, diags := loadSkillFromFile(full, source)
		if sk != nil {
			res.Skills = append(res.Skills, *sk)
		}
		res.Diagnostics = append(res.Diagnostics, diags...)
		return res
	}

	for _, entry := range entries {
		name := entry.Name()
		if strings.HasPrefix(name, ".") || name == "node_modules" {
			continue
		}
		full := filepath.Join(dir, name)
		info, sErr := os.Stat(full)
		if sErr != nil {
			continue
		}
		if info.IsDir() {
			sub := loadFromDirInternal(full, source, false)
			res.Skills = append(res.Skills, sub.Skills...)
			res.Diagnostics = append(res.Diagnostics, sub.Diagnostics...)
			continue
		}
		if !info.Mode().IsRegular() || !includeRootFiles || !strings.HasSuffix(name, ".md") {
			continue
		}
		sk, diags := loadSkillFromFile(full, source)
		if sk != nil {
			res.Skills = append(res.Skills, *sk)
		}
		res.Diagnostics = append(res.Diagnostics, diags...)
	}
	return res
}

func canonicalPath(p string) string {
	if real, err := filepath.EvalSymlinks(p); err == nil {
		return real
	}
	if abs, err := filepath.Abs(p); err == nil {
		return abs
	}
	return filepath.Clean(p)
}

func findGitRepoRoot(startDir string) string {
	cur := startDir
	for {
		if _, err := os.Stat(filepath.Join(cur, ".git")); err == nil {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return ""
		}
		cur = parent
	}
}

func collectAncestorAgentsSkillDirs(cwd, userAgentsSkillsDir string) []string {
	if cwd == "" {
		return nil
	}
	absCwd, err := filepath.Abs(cwd)
	if err != nil {
		absCwd = cwd
	}
	gitRoot := findGitRepoRoot(absCwd)
	var dirs []string
	cur := absCwd
	for {
		cand := filepath.Join(cur, ".agents", "skills")
		if userAgentsSkillsDir == "" || canonicalPath(cand) != canonicalPath(userAgentsSkillsDir) {
			dirs = append(dirs, cand)
		}
		if gitRoot != "" && cur == gitRoot {
			break
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	return dirs
}

// Load discovers skills across project (.pi/skills, ancestor .agents/skills), user (<agentDir>/skills,
// optional ~/.agents/skills), and explicit SkillPaths, deduplicating by canonical path and skill name.
func Load(opts LoadOptions) LoadResult {
	var allDiags []Diagnostic
	var collisionDiags []Diagnostic
	var ordered []Skill
	byName := make(map[string]Skill)
	seenReal := make(map[string]bool)

	add := func(r LoadResult) {
		allDiags = append(allDiags, r.Diagnostics...)
		for _, sk := range r.Skills {
			real := canonicalPath(sk.FilePath)
			if seenReal[real] {
				continue
			}
			if existing, dup := byName[sk.Name]; dup {
				collisionDiags = append(collisionDiags, Diagnostic{
					Type:    "collision",
					Message: fmt.Sprintf("name %q collision", sk.Name),
					Path:    sk.FilePath,
					Collision: &Collision{
						ResourceType: "skill",
						Name:         sk.Name,
						WinnerPath:   existing.FilePath,
						LoserPath:    sk.FilePath,
					},
				})
				continue
			}
			byName[sk.Name] = sk
			seenReal[real] = true
			ordered = append(ordered, sk)
		}
	}

	var userAgentsDir string
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		userAgentsDir = filepath.Join(home, ".agents", "skills")
	}

	if opts.IncludeDefaults {
		if opts.Cwd != "" {
			add(loadFromDirInternal(filepath.Join(opts.Cwd, ".pi", "skills"), "project", true))
			for _, d := range collectAncestorAgentsSkillDirs(opts.Cwd, userAgentsDir) {
				add(loadFromDirInternal(d, "project", true))
			}
		}
		if opts.AgentDir != "" {
			add(loadFromDirInternal(filepath.Join(opts.AgentDir, "skills"), "user", true))
		}
		if opts.IncludeUserAgents && userAgentsDir != "" {
			add(loadFromDirInternal(userAgentsDir, "user", true))
		}
	}

	for _, rawPath := range opts.SkillPaths {
		p := strings.TrimSpace(rawPath)
		if p == "" {
			continue
		}
		if !filepath.IsAbs(p) && opts.Cwd != "" {
			p = filepath.Join(opts.Cwd, p)
		}
		info, err := os.Stat(p)
		if err != nil {
			allDiags = append(allDiags, Diagnostic{Type: "warning", Message: "skill path does not exist", Path: p})
			continue
		}
		if info.IsDir() {
			add(loadFromDirInternal(p, "path", true))
		} else if info.Mode().IsRegular() && strings.HasSuffix(p, ".md") {
			sk, diags := loadSkillFromFile(p, "path")
			if sk != nil {
				add(LoadResult{Skills: []Skill{*sk}, Diagnostics: diags})
			} else {
				allDiags = append(allDiags, diags...)
			}
		} else {
			allDiags = append(allDiags, Diagnostic{Type: "warning", Message: "skill path is not a markdown file", Path: p})
		}
	}

	return LoadResult{
		Skills:      ordered,
		Diagnostics: append(allDiags, collisionDiags...),
	}
}

func escapeXML(s string) string {
	r := strings.NewReplacer(
		"&", "&amp;",
		"<", "&lt;",
		">", "&gt;",
		`"`, "&quot;",
		"'", "&apos;",
	)
	return r.Replace(s)
}

// FormatForPrompt renders visible skills into Pi's <available_skills> XML block.
// fileReadTool must be "read", "bash", or "indirect".
func FormatForPrompt(skillList []Skill, fileReadTool string) string {
	var visible []Skill
	for _, s := range skillList {
		if !s.DisableModelInvocation {
			visible = append(visible, s)
		}
	}
	if len(visible) == 0 {
		return ""
	}
	if fileReadTool == "" {
		fileReadTool = "read"
	}
	var readHint string
	switch fileReadTool {
	case "read":
		readHint = "Use the read tool to load a skill's file when the task matches its description."
	case "bash":
		readHint = "Use bash to load a skill's file when the task matches its description."
	default:
		readHint = "Load a skill's file when the task matches its description."
	}

	lines := []string{
		"The following skills provide specialized instructions for specific tasks.",
		readHint,
		"When a skill file references a relative path, resolve it against the skill directory (parent of SKILL.md / dirname of the path) and use that absolute path in tool commands.",
		"",
		"<available_skills>",
	}
	for _, sk := range visible {
		lines = append(lines,
			"  <skill>",
			fmt.Sprintf("    <name>%s</name>", escapeXML(sk.Name)),
			fmt.Sprintf("    <description>%s</description>", escapeXML(sk.Description)),
			fmt.Sprintf("    <location>%s</location>", escapeXML(sk.FilePath)),
			"  </skill>",
		)
	}
	lines = append(lines, "</available_skills>")
	return strings.Join(lines, "\n")
}

// ExpandCommand expands "/skill:<name> [args]" to Pi's <skill ...> XML block if <name> is found.
func ExpandCommand(text string, skillList []Skill) (string, error) {
	if !strings.HasPrefix(text, "/skill:") {
		return text, nil
	}
	rest := text[len("/skill:"):]
	skillName := rest
	args := ""
	if sp := strings.IndexByte(rest, ' '); sp >= 0 {
		skillName = rest[:sp]
		args = strings.TrimSpace(rest[sp+1:])
	}
	var target *Skill
	for i := range skillList {
		if skillList[i].Name == skillName {
			target = &skillList[i]
			break
		}
	}
	if target == nil {
		return text, nil
	}
	raw, err := os.ReadFile(target.FilePath)
	if err != nil {
		return text, err
	}
	body := StripFrontmatter(string(raw))
	block := fmt.Sprintf("<skill name=%q location=%q>\nReferences are relative to %s.\n\n%s\n</skill>",
		target.Name, target.FilePath, target.BaseDir, body)
	if args != "" {
		return block + "\n\n" + args, nil
	}
	return block, nil
}

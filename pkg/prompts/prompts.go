// Package prompts implements Pi's markdown prompt template loader, bash-style
// argument parsing ($1, $@, ${1:-default}, ${@:N:L}), and slash-command metadata
// (matching @earendil-works/pi-coding-agent/core/prompt-templates v1.7.0).
package prompts

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode"

	"pi-go/pkg/skills"
)

// Template represents a loaded markdown prompt template invokable as /<name> [args].
type Template struct {
	Name         string            `json:"name"`
	Description  string            `json:"description"`
	ArgumentHint string            `json:"argumentHint,omitempty"`
	Content      string            `json:"content"`
	SourceInfo   skills.SourceInfo `json:"sourceInfo"`
	FilePath     string            `json:"filePath"`
}

// LoadOptions configures Load().
type LoadOptions struct {
	Cwd             string
	AgentDir        string
	PromptPaths     []string
	IncludeDefaults bool
}

// LoadResult holds discovered prompt templates and diagnostics.
type LoadResult struct {
	Templates   []Template
	Diagnostics []skills.Diagnostic
}

// ParseCommandArgs splits argsString on whitespace while respecting single and double quotes.
func ParseCommandArgs(argsString string) []string {
	var args []string
	var cur strings.Builder
	var inQuote rune

	for _, r := range argsString {
		switch {
		case inQuote != 0:
			if r == inQuote {
				inQuote = 0
			} else {
				cur.WriteRune(r)
			}
		case r == '"' || r == '\'':
			inQuote = r
		case unicode.IsSpace(r):
			if cur.Len() > 0 {
				args = append(args, cur.String())
				cur.Reset()
			}
		default:
			cur.WriteRune(r)
		}
	}
	if cur.Len() > 0 {
		args = append(args, cur.String())
	}
	return args
}

var placeholderRe = regexp.MustCompile(`\$\{(\d+|ARGUMENTS|@):-([^}]*)\}|\$\{@:(\d+)(?::(\d+))?\}|\$(ARGUMENTS|@|\d+)`)

// SubstituteArgs substitutes $1..$N, $@, $ARGUMENTS, ${N:-default}, ${@:-default}, and ${@:N[:L]}
// in a single non-recursive pass (matching Pi's substituteArgs).
func SubstituteArgs(content string, args []string) string {
	allArgs := strings.Join(args, " ")
	return placeholderRe.ReplaceAllStringFunc(content, func(match string) string {
		sub := placeholderRe.FindStringSubmatch(match)
		if len(sub) == 0 {
			return match
		}
		defaultTarget, defaultVal := sub[1], sub[2]
		sliceStart, sliceLen := sub[3], sub[4]
		simple := sub[5]

		if defaultTarget != "" {
			var val string
			if defaultTarget == "@" || defaultTarget == "ARGUMENTS" {
				val = allArgs
			} else if idx, err := strconv.Atoi(defaultTarget); err == nil && idx >= 1 && idx-1 < len(args) {
				val = args[idx-1]
			}
			if val != "" {
				return val
			}
			return defaultVal
		}

		if sliceStart != "" {
			start, _ := strconv.Atoi(sliceStart)
			start--
			if start < 0 {
				start = 0
			}
			if start >= len(args) {
				return ""
			}
			if sliceLen != "" {
				length, _ := strconv.Atoi(sliceLen)
				if length <= 0 {
					return ""
				}
				end := min(start+length, len(args))
				return strings.Join(args[start:end], " ")
			}
			return strings.Join(args[start:], " ")
		}

		if simple == "ARGUMENTS" || simple == "@" {
			return allArgs
		}
		idx, err := strconv.Atoi(simple)
		if err != nil || idx < 1 || idx-1 >= len(args) {
			return ""
		}
		return args[idx-1]
	})
}

func loadTemplateFromFile(filePath string, srcInfo skills.SourceInfo) (*Template, []skills.Diagnostic) {
	raw, err := os.ReadFile(filePath)
	if err != nil {
		return nil, []skills.Diagnostic{{Type: "warning", Message: err.Error(), Path: filePath}}
	}
	fm, body := skills.ParseFrontmatter(string(raw))
	name := strings.TrimSuffix(filepath.Base(filePath), ".md")
	desc, _ := fm["description"].(string)
	if desc == "" {
		for _, line := range strings.Split(body, "\n") {
			if strings.TrimSpace(line) != "" {
				runes := []rune(line)
				if len(runes) > 60 {
					desc = string(runes[:60]) + "..."
				} else {
					desc = line
				}
				break
			}
		}
	}
	argHint, _ := fm["argument-hint"].(string)
	return &Template{
		Name:         name,
		Description:  desc,
		ArgumentHint: argHint,
		Content:      body,
		SourceInfo:   srcInfo,
		FilePath:     filePath,
	}, nil
}

func loadTemplatesFromDir(dir string, scope skills.SourceScope) LoadResult {
	var res LoadResult
	entries, err := os.ReadDir(dir)
	if err != nil {
		return res
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })
	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), ".md") {
			continue
		}
		full := filepath.Join(dir, entry.Name())
		info, sErr := os.Stat(full)
		if sErr != nil || !info.Mode().IsRegular() {
			continue
		}
		srcInfo := skills.CreateSyntheticSourceInfo(full, "local", scope, dir)
		tmpl, diags := loadTemplateFromFile(full, srcInfo)
		if tmpl != nil {
			res.Templates = append(res.Templates, *tmpl)
		}
		res.Diagnostics = append(res.Diagnostics, diags...)
	}
	return res
}

// Load discovers prompt templates from <agentDir>/prompts, <cwd>/.pi/prompts, and explicit PromptPaths.
func Load(opts LoadOptions) LoadResult {
	var res LoadResult
	byName := make(map[string]Template)
	var ordered []Template

	add := func(r LoadResult) {
		res.Diagnostics = append(res.Diagnostics, r.Diagnostics...)
		for _, t := range r.Templates {
			if existing, dup := byName[t.Name]; dup {
				res.Diagnostics = append(res.Diagnostics, skills.Diagnostic{
					Type:    "collision",
					Message: "prompt template \"" + t.Name + "\" collision",
					Path:    t.FilePath,
					Collision: &skills.Collision{
						ResourceType: "prompt",
						Name:         t.Name,
						WinnerPath:   existing.FilePath,
						LoserPath:    t.FilePath,
					},
				})
				continue
			}
			byName[t.Name] = t
			ordered = append(ordered, t)
		}
	}

	if opts.IncludeDefaults {
		if opts.Cwd != "" {
			add(loadTemplatesFromDir(filepath.Join(opts.Cwd, ".pi", "prompts"), skills.ScopeProject))
		}
		if opts.AgentDir != "" {
			add(loadTemplatesFromDir(filepath.Join(opts.AgentDir, "prompts"), skills.ScopeUser))
		}
	}

	for _, rawPath := range opts.PromptPaths {
		p := strings.TrimSpace(rawPath)
		if p == "" {
			continue
		}
		if !filepath.IsAbs(p) && opts.Cwd != "" {
			p = filepath.Join(opts.Cwd, p)
		}
		info, err := os.Stat(p)
		if err != nil {
			continue
		}
		if info.IsDir() {
			add(loadTemplatesFromDir(p, skills.ScopeTemporary))
		} else if info.Mode().IsRegular() && strings.HasSuffix(p, ".md") {
			srcInfo := skills.CreateSyntheticSourceInfo(p, "local", skills.ScopeTemporary, filepath.Dir(p))
			tmpl, diags := loadTemplateFromFile(p, srcInfo)
			if tmpl != nil {
				add(LoadResult{Templates: []Template{*tmpl}, Diagnostics: diags})
			} else {
				res.Diagnostics = append(res.Diagnostics, diags...)
			}
		}
	}

	res.Templates = ordered
	return res
}

// Expand expands "/<templateName> [args]" if text matches a template in templates.
func Expand(text string, templates []Template) string {
	if !strings.HasPrefix(text, "/") {
		return text
	}
	rest := text[1:]
	if rest == "" {
		return text
	}
	name := rest
	argsStr := ""
	if idx := strings.IndexAny(rest, " \t\r\n"); idx >= 0 {
		name = rest[:idx]
		argsStr = strings.TrimLeftFunc(rest[idx:], unicode.IsSpace)
	}
	for _, t := range templates {
		if t.Name == name {
			return SubstituteArgs(t.Content, ParseCommandArgs(argsStr))
		}
	}
	return text
}

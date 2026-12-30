package runtime

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"pi-go/pkg/extensions"
	"pi-go/pkg/prompts"
	"pi-go/pkg/skills"
)

// ResourceLoader loads and reloads Extensions, Skills, Prompt Templates, AGENTS.md/CLAUDE.md,
// and SYSTEM.md/APPEND_SYSTEM.md (matching @earendil-works/pi-coding-agent/core/resource-loader v1.7.0).
type ResourceLoader struct {
	mu sync.RWMutex

	cwd                string
	agentDir           string
	isDefaultAgentDir  bool
	noExtensions       bool
	disabledBuiltins   []string
	noSkills           bool
	skillPaths         []string
	noPromptTemplates  bool
	promptPaths        []string
	noContextFiles     bool
	hasSystemFlag      bool
	systemPromptFlag   string
	appendPromptFlags  []string
	userExtensions     []extensions.InlineExtension
	builtinFactory     func(ctx context.Context) []extensions.InlineExtension
	eventBus           *extensions.EventBus

	runner             *extensions.Runner
	skills             []skills.Skill
	prompts            []prompts.Template
	contextFiles       []ContextFile
	customPrompt       string
	forceSystemPrompt  *string
	appendSystemPrompt string
	diagnostics        []skills.Diagnostic
}

// ResourceLoaderOptions configures NewResourceLoader.
type ResourceLoaderOptions struct {
	Cwd                      string
	AgentDir                 string
	IsDefaultAgentDir        bool
	NoExtensions             bool
	DisabledBuiltinExtensions []string
	Extensions               []extensions.InlineExtension
	BuiltinFactory           func(ctx context.Context) []extensions.InlineExtension
	EventBus                 *extensions.EventBus
	NoSkills                 bool
	SkillPaths               []string
	NoPromptTemplates        bool
	PromptPaths              []string
	NoContextFiles           bool
	HasSystemPromptFlag      bool
	SystemPromptFlag         string
	AppendSystemPrompts      []string
}

// NewResourceLoader constructs a ResourceLoader and runs its initial Load(ctx, "startup").
func NewResourceLoader(ctx context.Context, opts ResourceLoaderOptions) *ResourceLoader {
	bus := opts.EventBus
	if bus == nil {
		bus = extensions.NewEventBus()
	}
	rl := &ResourceLoader{
		cwd:               opts.Cwd,
		agentDir:          opts.AgentDir,
		isDefaultAgentDir: opts.IsDefaultAgentDir,
		noExtensions:      opts.NoExtensions,
		disabledBuiltins:  slices.Clone(opts.DisabledBuiltinExtensions),
		noSkills:          opts.NoSkills,
		skillPaths:        slices.Clone(opts.SkillPaths),
		noPromptTemplates: opts.NoPromptTemplates,
		promptPaths:       slices.Clone(opts.PromptPaths),
		noContextFiles:    opts.NoContextFiles,
		hasSystemFlag:     opts.HasSystemPromptFlag,
		systemPromptFlag:  opts.SystemPromptFlag,
		appendPromptFlags: slices.Clone(opts.AppendSystemPrompts),
		userExtensions:    slices.Clone(opts.Extensions),
		builtinFactory:    opts.BuiltinFactory,
		eventBus:          bus,
	}
	rl.loadInternal(ctx, "startup")
	return rl
}

// dedupeExtensionsByFile drops extension definitions whose Path names the same file on disk as an
// earlier one, also when one of them reaches it through a symlink, so a symlinked extension file is
// loaded once (Pi 1.10.0). Definitions whose Path is not a file (inline and built-in extensions)
// are always kept.
func dedupeExtensionsByFile(defs []extensions.InlineExtension) []extensions.InlineExtension {
	seen := make(map[string]bool)
	out := make([]extensions.InlineExtension, 0, len(defs))
	for _, def := range defs {
		if def.Path != "" && filepath.IsAbs(def.Path) {
			if _, err := os.Lstat(def.Path); err == nil {
				key := canonicalPathKey(def.Path)
				if seen[key] {
					continue
				}
				seen[key] = true
			}
		}
		out = append(out, def)
	}
	return out
}

// dedupeResourcePaths drops paths that name the same entry on disk as an earlier one (resolved
// against cwd, with symlinks followed), keeping the first spelling of each.
func dedupeResourcePaths(paths []string, cwd string) []string {
	if len(paths) < 2 {
		return paths
	}
	seen := make(map[string]bool, len(paths))
	out := make([]string, 0, len(paths))
	for _, p := range paths {
		full := p
		if strings.HasPrefix(p, "~") {
			full = expandHomeForKey(p)
		}
		if !filepath.IsAbs(full) {
			full = filepath.Join(cwd, full)
		}
		key := canonicalPathKey(full)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, p)
	}
	return out
}

// expandHomeForKey expands a leading "~" in p for path identity checks.
func expandHomeForKey(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, strings.TrimLeft(p[1:], `/\`))
		}
	}
	return p
}

func (rl *ResourceLoader) loadInternal(ctx context.Context, reason string) {
	var allDefs []extensions.InlineExtension
	if !rl.noExtensions {
		allDefs = append(allDefs, dedupeExtensionsByFile(rl.userExtensions)...)
	}
	if rl.builtinFactory != nil {
		for _, b := range rl.builtinFactory(ctx) {
			if slices.Contains(rl.disabledBuiltins, b.Name) {
				continue
			}
			allDefs = append(allDefs, b)
		}
	}

	runner, extDiags := extensions.NewRunner(allDefs, rl.eventBus)
	discovered := runner.EmitResourcesDiscover(extensions.ResourcesDiscoverEvent{
		Cwd:    rl.cwd,
		Reason: reason,
	})

	var allDiags []skills.Diagnostic
	allDiags = append(allDiags, extDiags...)

	// Load Skills
	var loadedSkills []skills.Skill
	skillPaths := dedupeResourcePaths(append(slices.Clone(rl.skillPaths), discovered.SkillPaths...), rl.cwd)
	if !rl.noSkills || len(skillPaths) > 0 {
		sRes := skills.Load(skills.LoadOptions{
			Cwd:               rl.cwd,
			AgentDir:          rl.agentDir,
			SkillPaths:        skillPaths,
			IncludeDefaults:   !rl.noSkills,
			IncludeUserAgents: !rl.noSkills && rl.isDefaultAgentDir,
		})
		loadedSkills = sRes.Skills
		allDiags = append(allDiags, sRes.Diagnostics...)
	}

	// Load Prompt Templates
	var loadedPrompts []prompts.Template
	promptPaths := dedupeResourcePaths(append(slices.Clone(rl.promptPaths), discovered.PromptPaths...), rl.cwd)
	if !rl.noPromptTemplates || len(promptPaths) > 0 {
		pRes := prompts.Load(prompts.LoadOptions{
			Cwd:             rl.cwd,
			AgentDir:        rl.agentDir,
			PromptPaths:     promptPaths,
			IncludeDefaults: !rl.noPromptTemplates,
		})
		loadedPrompts = pRes.Templates
		allDiags = append(allDiags, pRes.Diagnostics...)
	}

	// Load AGENTS.md / CLAUDE.md
	var ctxFiles []ContextFile
	if !rl.noContextFiles {
		ctxFiles = LoadProjectContextFiles(rl.cwd, rl.agentDir)
	}

	// Load SYSTEM.md / APPEND_SYSTEM.md
	sysMD, appendMD := DiscoverSystemPromptFiles(rl.cwd, rl.agentDir)
	var forceSys *string
	customPrompt := ""
	if rl.hasSystemFlag {
		resolved := ResolvePromptInput(rl.systemPromptFlag, rl.cwd)
		if resolved == "" {
			empty := ""
			forceSys = &empty
		} else {
			customPrompt = resolved
		}
	} else if sysMD != "" {
		customPrompt = sysMD
	}

	var appendParts []string
	if appendMD != "" {
		appendParts = append(appendParts, appendMD)
	}
	for _, a := range rl.appendPromptFlags {
		if r := strings.TrimSpace(ResolvePromptInput(a, rl.cwd)); r != "" {
			appendParts = append(appendParts, r)
		}
	}

	rl.mu.Lock()
	rl.runner = runner
	rl.skills = loadedSkills
	rl.prompts = loadedPrompts
	rl.contextFiles = ctxFiles
	rl.customPrompt = customPrompt
	rl.forceSystemPrompt = forceSys
	rl.appendSystemPrompt = strings.Join(appendParts, "\n\n")
	rl.diagnostics = allDiags
	rl.mu.Unlock()
}

// Reload reloads skills, prompt templates, context files, and system prompt files.
func (rl *ResourceLoader) Reload(_ context.Context) {
	rl.mu.RLock()
	runner := rl.runner
	rl.mu.RUnlock()

	var discovered extensions.ResourcesDiscoverResult
	if runner != nil {
		discovered = runner.EmitResourcesDiscover(extensions.ResourcesDiscoverEvent{
			Cwd:    rl.cwd,
			Reason: "reload",
		})
	}

	var allDiags []skills.Diagnostic
	var loadedSkills []skills.Skill
	skillPaths := dedupeResourcePaths(append(slices.Clone(rl.skillPaths), discovered.SkillPaths...), rl.cwd)
	if !rl.noSkills || len(skillPaths) > 0 {
		sRes := skills.Load(skills.LoadOptions{
			Cwd:               rl.cwd,
			AgentDir:          rl.agentDir,
			SkillPaths:        skillPaths,
			IncludeDefaults:   !rl.noSkills,
			IncludeUserAgents: !rl.noSkills && rl.isDefaultAgentDir,
		})
		loadedSkills = sRes.Skills
		allDiags = append(allDiags, sRes.Diagnostics...)
	}

	var loadedPrompts []prompts.Template
	promptPaths := dedupeResourcePaths(append(slices.Clone(rl.promptPaths), discovered.PromptPaths...), rl.cwd)
	if !rl.noPromptTemplates || len(promptPaths) > 0 {
		pRes := prompts.Load(prompts.LoadOptions{
			Cwd:             rl.cwd,
			AgentDir:        rl.agentDir,
			PromptPaths:     promptPaths,
			IncludeDefaults: !rl.noPromptTemplates,
		})
		loadedPrompts = pRes.Templates
		allDiags = append(allDiags, pRes.Diagnostics...)
	}

	var ctxFiles []ContextFile
	if !rl.noContextFiles {
		ctxFiles = LoadProjectContextFiles(rl.cwd, rl.agentDir)
	}

	sysMD, appendMD := DiscoverSystemPromptFiles(rl.cwd, rl.agentDir)
	var forceSys *string
	customPrompt := ""
	if rl.hasSystemFlag {
		resolved := ResolvePromptInput(rl.systemPromptFlag, rl.cwd)
		if resolved == "" {
			empty := ""
			forceSys = &empty
		} else {
			customPrompt = resolved
		}
	} else if sysMD != "" {
		customPrompt = sysMD
	}

	var appendParts []string
	if appendMD != "" {
		appendParts = append(appendParts, appendMD)
	}
	for _, a := range rl.appendPromptFlags {
		if r := strings.TrimSpace(ResolvePromptInput(a, rl.cwd)); r != "" {
			appendParts = append(appendParts, r)
		}
	}

	rl.mu.Lock()
	rl.skills = loadedSkills
	rl.prompts = loadedPrompts
	rl.contextFiles = ctxFiles
	rl.customPrompt = customPrompt
	rl.forceSystemPrompt = forceSys
	rl.appendSystemPrompt = strings.Join(appendParts, "\n\n")
	rl.diagnostics = allDiags
	rl.mu.Unlock()
}

func (rl *ResourceLoader) Runner() *extensions.Runner {
	rl.mu.RLock()
	defer rl.mu.RUnlock()
	return rl.runner
}

func (rl *ResourceLoader) Skills() []skills.Skill {
	rl.mu.RLock()
	defer rl.mu.RUnlock()
	return slices.Clone(rl.skills)
}

func (rl *ResourceLoader) Prompts() []prompts.Template {
	rl.mu.RLock()
	defer rl.mu.RUnlock()
	return slices.Clone(rl.prompts)
}

func (rl *ResourceLoader) ContextFiles() []ContextFile {
	rl.mu.RLock()
	defer rl.mu.RUnlock()
	return slices.Clone(rl.contextFiles)
}

func (rl *ResourceLoader) Diagnostics() []skills.Diagnostic {
	rl.mu.RLock()
	defer rl.mu.RUnlock()
	return slices.Clone(rl.diagnostics)
}

func isDefaultAgentDirPath(agentDir string) bool {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return false
	}
	def := filepath.Join(home, ".pi", "agent")
	absA, errA := filepath.Abs(agentDir)
	absD, errD := filepath.Abs(def)
	if errA == nil && errD == nil {
		return absA == absD
	}
	return filepath.Clean(agentDir) == filepath.Clean(def)
}

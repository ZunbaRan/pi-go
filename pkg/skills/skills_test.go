package skills_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pi-go/pkg/prompts"
	"pi-go/pkg/skills"
)

func TestSkillsDiscoveryFrontmatterCollisionAndExpansion(t *testing.T) {
	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")

	// 1. Project skill with folded multiline YAML description
	projSkillDir := filepath.Join(work, ".pi", "skills", "code-review")
	_ = os.MkdirAll(filepath.Join(projSkillDir, "nested-ignored"), 0o755)
	_ = os.WriteFile(filepath.Join(projSkillDir, "SKILL.md"), []byte(`---
name: code-review
description: >
  Thoroughly review pull requests
  for concurrency and security bugs.
---
# Code Review Instructions
Check mutex locks & context cancellation.
`), 0o644)
	// Because projSkillDir has SKILL.md, nested-ignored/SKILL.md must NOT be recursed into!
	_ = os.WriteFile(filepath.Join(projSkillDir, "nested-ignored", "SKILL.md"), []byte("---\ndescription: should not load\n---\nbody"), 0o644)

	// 2. Hidden skill (disable-model-invocation: true) in .agents/skills
	hiddenDir := filepath.Join(work, ".agents", "skills", "secret-ops")
	_ = os.MkdirAll(hiddenDir, 0o755)
	_ = os.WriteFile(filepath.Join(hiddenDir, "SKILL.md"), []byte(`---
description: "Hidden manual skill <xml &amp;>"
disable-model-invocation: true
---
Secret runbook body.
`), 0o644)

	// 3. Colliding user skill in agentDir/skills (project wins!)
	userCollisionDir := filepath.Join(agentDir, "skills", "code-review")
	_ = os.MkdirAll(userCollisionDir, 0o755)
	_ = os.WriteFile(filepath.Join(userCollisionDir, "SKILL.md"), []byte("---\ndescription: user duplicate\n---\nuser body"), 0o644)

	res := skills.Load(skills.LoadOptions{
		Cwd:             work,
		AgentDir:        agentDir,
		IncludeDefaults: true,
	})
	if len(res.Skills) != 2 {
		t.Fatalf("expected 2 skills (code-review + secret-ops), got %d: %+v", len(res.Skills), res.Skills)
	}

	hasCollision := false
	for _, d := range res.Diagnostics {
		if d.Type == "collision" && d.Collision != nil && d.Collision.Name == "code-review" {
			hasCollision = true
		}
	}
	if !hasCollision {
		t.Errorf("expected collision diagnostic for code-review, got %+v", res.Diagnostics)
	}

	xmlPrompt := skills.FormatForPrompt(res.Skills, "read")
	if !strings.Contains(xmlPrompt, "<name>code-review</name>") ||
		!strings.Contains(xmlPrompt, "Thoroughly review pull requests for concurrency and security bugs.") {
		t.Errorf("unexpected FormatForPrompt output:\n%s", xmlPrompt)
	}
	if strings.Contains(xmlPrompt, "secret-ops") {
		t.Errorf("disable-model-invocation skill should be excluded from FormatForPrompt:\n%s", xmlPrompt)
	}

	// Explicit /skill:secret-ops invocation still works even when disable-model-invocation=true!
	expanded, err := skills.ExpandCommand("/skill:secret-ops target=prod", res.Skills)
	if err != nil {
		t.Fatalf("ExpandCommand failed: %v", err)
	}
	if !strings.Contains(expanded, `<skill name="secret-ops"`) ||
		!strings.Contains(expanded, "Secret runbook body.") ||
		!strings.HasSuffix(expanded, "\n\ntarget=prod") {
		t.Errorf("unexpected skill expansion:\n%s", expanded)
	}
}

func TestPromptTemplatesSubstitutionAndQuotes(t *testing.T) {
	work := t.TempDir()
	promptsDir := filepath.Join(work, ".pi", "prompts")
	_ = os.MkdirAll(promptsDir, 0o755)
	_ = os.WriteFile(filepath.Join(promptsDir, "deploy.md"), []byte(`---
description: Deploy service to environment
argument-hint: <service> [env]
---
Service=$1 Env=${2:-staging} Rest=${@:2} Slice=${@:1:2} All=$@
`), 0o644)

	loaded := prompts.Load(prompts.LoadOptions{
		Cwd:             work,
		IncludeDefaults: true,
	})
	if len(loaded.Templates) != 1 || loaded.Templates[0].Name != "deploy" {
		t.Fatalf("unexpected templates: %+v", loaded.Templates)
	}

	// Default value when $2 omitted + non-recursive substitution check
	out1 := prompts.Expand(`/deploy "api gateway"`, loaded.Templates)
	if !strings.Contains(out1, "Service=api gateway Env=staging") {
		t.Errorf("unexpected out1: %q", out1)
	}

	out2 := prompts.Expand(`/deploy billing prod --canary --fast`, loaded.Templates)
	want := "Service=billing Env=prod Rest=prod --canary --fast Slice=billing prod All=billing prod --canary --fast"
	if strings.TrimSpace(out2) != want {
		t.Errorf("got %q, want %q", strings.TrimSpace(out2), want)
	}
}

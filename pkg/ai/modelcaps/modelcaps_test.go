package modelcaps

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestLookup(t *testing.T) {
	for _, c := range []struct {
		id                string
		found             bool
		vision, reasoning bool
	}{
		{"grok-4-fast-non-reasoning", true, true, false},
		{"xai/grok-4-fast-non-reasoning", true, true, false},
		{"grok-4-fast-reasoning", true, true, true},
		{"some-new-model-no-thinking", true, false, false},
		{"unreasonable-model", false, false, false},
		{"claude-opus-5-6", true, true, true},
		{"anthropic/claude-opus-5.6", true, true, true},
		{"us.anthropic.claude-haiku-4-5-20251001-v1:0", true, true, true},
		{"gpt-4o-mini-2024-07-18", true, true, false},
		{"deepseek-chat", true, false, false},
		{"", false, false, false},
	} {
		got, ok := Lookup(c.id)
		if ok != c.found || (ok && c.id != "deepseek-chat" && (got.Vision != c.vision || got.Reasoning != c.reasoning)) {
			t.Errorf("Lookup(%q) = %+v, %v", c.id, got, ok)
		}
	}
	a, _ := Lookup("claude-opus-5-6")
	b, _ := Lookup("global.anthropic.claude-opus-5-6-20261221-v1:0")
	if a.ContextWindow != 1_000_000 || !a.HasCost || a.Cost.Output != 20 || b.ContextWindow != a.ContextWindow {
		t.Errorf("spellings differ: %+v vs %+v", a, b)
	}
	// An unlisted version must not inherit another version's price or limits.
	if c, ok := Lookup("gpt-5.99"); !ok || c.HasCost {
		t.Errorf("gpt-5.99 = %+v, %v", c, ok)
	}
}

func TestReadCodexCatalog(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "models_cache.json")
	if _, err := ReadCodexCatalog(file); !errors.Is(err, ErrNoCodexCatalog) {
		t.Fatalf("missing file: %v", err)
	}
	write := func(path, s string) {
		if err := os.WriteFile(path, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(file, `{"models":"nope"}`)
	if _, err := ReadCodexCatalog(file); !errors.Is(err, ErrNoCodexCatalog) {
		t.Fatalf("malformed file: %v", err)
	}
	write(file, `{"models":[
		{"slug":"gpt-x","display_name":"GPT X","context_window":123,"visibility":"list","input_modalities":["text","image"],
		 "supported_reasoning_levels":[{"effort":"low"},{"effort":"xhigh"}],"service_tiers":[{"id":"priority"}]},
		7, {"slug":""}, {"slug":"gpt-x"}, {"slug":"gpt-hidden","visibility":"hide"}]}`)
	got, err := ReadCodexCatalog(file)
	if err != nil || len(got) != 2 {
		t.Fatalf("got %+v, %v", got, err)
	}
	m := got[0]
	if m.Name != "GPT X" || !m.Fast || m.ContextWindow != 123 || m.Vision == nil || !*m.Vision || !slices.Equal(m.ReasoningLevels, []string{"low", "xhigh"}) {
		t.Errorf("model = %+v", m)
	}
	if !got[1].Hidden || got[1].Vision != nil {
		t.Errorf("hidden model = %+v", got[1])
	}

	if p := CodexCatalogPath(dir, ""); p != file {
		t.Errorf("path = %q", p)
	}
	custom := filepath.Join(dir, "custom.json")
	write(custom, `{}`)
	write(filepath.Join(dir, "config.toml"), "model_catalog_json = \""+filepath.ToSlash(custom)+"\"\n")
	if p := CodexCatalogPath(dir, ""); filepath.Clean(p) != custom {
		t.Errorf("custom path = %q", p)
	}
}

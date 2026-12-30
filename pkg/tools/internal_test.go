package tools

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestNormalizeFuzzyWithMapOffsets(t *testing.T) {
	samples := []string{
		"",
		"plain ascii\n",
		"trailing spaces  \t\nnext\n",
		"标题：“你好”——世界\n\u3000\u3000全角  \nit\u2019s \u2014 done\u00A0",
		"no newline at end   ",
		"\n\n  \n",
		"bad \xff utf8 \xe2\x80 tail  \n",
	}
	for _, s := range samples {
		norm, offsets := normalizeFuzzyWithMap(s)
		if len(offsets) != len(norm)+1 {
			t.Fatalf("%q: len(offsets) = %d, want %d", s, len(offsets), len(norm)+1)
		}
		if offsets[len(norm)] != len(s) {
			t.Errorf("%q: offsets[len(norm)] = %d, want %d", s, offsets[len(norm)], len(s))
		}
		for i := 0; i < len(norm); i++ {
			if i > 0 && offsets[i] <= offsets[i-1] {
				t.Fatalf("%q: offsets not strictly increasing at %d: %v", s, i, offsets)
			}
			if offsets[i] < 0 || offsets[i] >= len(s) {
				t.Fatalf("%q: offsets[%d] = %d out of range", s, i, offsets[i])
			}
			// A byte that was copied maps to the same byte; a folded character maps to its first byte.
			if src := s[offsets[i]]; src != norm[i] && src < 0x80 {
				t.Errorf("%q: norm[%d] = %q came from %q", s, i, norm[i], src)
			}
		}
		// Lines keep their count, and no line of norm ends in a space or tab that s did not fold in.
		if strings.Count(norm, "\n") != strings.Count(s, "\n") {
			t.Errorf("%q: newline count changed in %q", s, norm)
		}
		if normalizeFuzzy(s) != norm {
			t.Errorf("%q: normalizeFuzzy disagrees with normalizeFuzzyWithMap", s)
		}
	}

	norm, offsets := normalizeFuzzyWithMap("a “b”  \nc")
	if norm != "a \"b\"\nc" {
		t.Fatalf("norm = %q", norm)
	}
	// a, space, “ (3 bytes), b, ” (3 bytes), 2 trimmed spaces, newline, c
	want := []int{0, 1, 2, 5, 6, 11, 12, 13}
	if len(offsets) != len(want) {
		t.Fatalf("offsets = %v, want %v", offsets, want)
	}
	for i := range want {
		if offsets[i] != want[i] {
			t.Fatalf("offsets = %v, want %v", offsets, want)
		}
	}
	if start, end := fuzzySpanToOriginal("a “b”  \nc", offsets, 2, 5); start != 2 || end != 9 {
		t.Errorf("span of the quoted text = [%d,%d), want [2,9)", start, end)
	}
}

func TestToNFDAndPathSpellingVariants(t *testing.T) {
	cases := [][2]string{
		{"plain.txt", "plain.txt"},
		{"caf\u00e9", "cafe\u0301"},
		// ệ carries two marks, which come out in canonical order.
		{"\u1ec7", "e\u0323\u0302"},
		// 한글 is decomposed algorithmically.
		{"\ud55c\uae00", "\u1112\u1161\u11ab\u1100\u1173\u11af"},
		// ガ
		{"\u30ac", "\u30ab\u3099"},
		{"会議\u3000メモ.md", "会議\u3000メモ.md"},
	}
	for _, c := range cases {
		if got := toNFD(c[0]); got != c[1] {
			t.Errorf("toNFD(%q) = %q, want %q", c[0], got, c[1])
		}
	}

	variants := pathSpellingVariants("Caf\u00e9\u3000it's at 9.00 AM.png")
	for _, v := range variants {
		if v == "Caf\u00e9\u3000it's at 9.00 AM.png" {
			t.Errorf("the path as written must not be listed as a variant")
		}
	}
	wantFirst := []string{
		"Caf\u00e9\u3000it's at 9.00\u202fAM.png",
		"Cafe\u0301\u3000it's at 9.00 AM.png",
		"Caf\u00e9\u3000it\u2019s at 9.00 AM.png",
		"Cafe\u0301\u3000it\u2019s at 9.00 AM.png",
		"Caf\u00e9 it's at 9.00 AM.png",
	}
	if len(variants) < len(wantFirst) {
		t.Fatalf("variants = %q", variants)
	}
	for i, w := range wantFirst {
		if variants[i] != w {
			t.Errorf("variants[%d] = %q, want %q", i, variants[i], w)
		}
	}
}

func TestPowerShellTelemetryOptOutAndShellPathCache(t *testing.T) {
	env := withPowerShellTelemetryOptOut([]string{"PATH=/bin"})
	if len(env) != 2 || env[1] != "POWERSHELL_TELEMETRY_OPTOUT=1" {
		t.Errorf("opt-out not added: %v", env)
	}
	for _, preset := range []string{"POWERSHELL_TELEMETRY_OPTOUT=0", "POWERSHELL_TELEMETRY_OPTOUT="} {
		env = withPowerShellTelemetryOptOut([]string{"PATH=/bin", preset})
		if len(env) != 2 || env[1] != preset {
			t.Errorf("a value set in the environment must be kept: %v", env)
		}
	}

	dir := t.TempDir()
	shell := filepath.Join(dir, "fake-shell")
	if err := os.WriteFile(shell, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	lookups := 0
	resolve := func() string {
		lookups++
		return shell
	}
	key := "test-" + filepath.Base(dir)
	for i := 0; i < 3; i++ {
		if got := cachedShellPath(key, resolve); got != shell {
			t.Fatalf("cachedShellPath = %q", got)
		}
	}
	if lookups != 1 {
		t.Errorf("shell looked up %d times while its file exists, want 1", lookups)
	}
	if err := os.Remove(shell); err != nil {
		t.Fatal(err)
	}
	other := filepath.Join(dir, "other-shell")
	if err := os.WriteFile(other, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	resolve = func() string {
		lookups++
		return other
	}
	if got := cachedShellPath(key, resolve); got != other || lookups != 2 {
		t.Errorf("after the cached file is gone: got %q after %d lookups, want %q after 2", got, lookups, other)
	}
	// A bare command name (nothing was found on disk) is not remembered.
	bare := 0
	for i := 0; i < 2; i++ {
		cachedShellPath(key+"-bare", func() string { bare++; return "powershell" })
	}
	if bare != 2 {
		t.Errorf("a bare command name was cached (%d lookups, want 2)", bare)
	}
}

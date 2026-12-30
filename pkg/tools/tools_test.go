package tools_test

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"pi-go/pkg/tools"
)

func TestBuiltinToolsReadWriteEditLsFindGrepBash(t *testing.T) {
	dir := t.TempDir()
	ctx := context.Background()

	writeT := tools.NewWriteTool(dir)
	if _, err := writeT.Execute(ctx, "w1", map[string]any{
		"path":    "sub/hello.txt",
		"content": "alpha\nbeta\ngamma\ndelta\n",
	}, nil, nil); err != nil {
		t.Fatalf("write: %v", err)
	}

	editT := tools.NewEditTool(dir)
	// Test PrepareArguments legacy single-edit conversion + multi-edit
	prepared := editT.PrepareArguments(map[string]any{
		"path":    "sub/hello.txt",
		"oldText": "beta",
		"newText": "BETA_UPDATED",
	})
	if _, err := editT.Execute(ctx, "e1", prepared, nil, nil); err != nil {
		t.Fatalf("edit: %v", err)
	}

	readT := tools.NewReadTool(dir)
	res, err := readT.Execute(ctx, "r1", map[string]any{"path": "sub/hello.txt", "offset": 2, "limit": 2}, nil, nil)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	txt := res.Content[0].Text
	if !strings.Contains(txt, "BETA_UPDATED\ngamma") || !strings.Contains(txt, "Use offset=4") {
		t.Errorf("unexpected read output: %q", txt)
	}

	lsT := tools.NewLsTool(dir)
	lsRes, err := lsT.Execute(ctx, "l1", map[string]any{}, nil, nil)
	if err != nil || !strings.Contains(lsRes.Content[0].Text, "sub/") {
		t.Errorf("ls = %+v, err=%v", lsRes, err)
	}

	findT := tools.NewFindTool(dir)
	findRes, err := findT.Execute(ctx, "f1", map[string]any{"pattern": "**/*.txt"}, nil, nil)
	if err != nil || !strings.Contains(findRes.Content[0].Text, "sub/hello.txt") {
		t.Errorf("find = %+v, err=%v", findRes, err)
	}

	grepT := tools.NewGrepTool(dir)
	grepRes, err := grepT.Execute(ctx, "g1", map[string]any{"pattern": "BETA_.*", "context": 1}, nil, nil)
	if err != nil || !strings.Contains(grepRes.Content[0].Text, "sub/hello.txt:2: BETA_UPDATED") {
		t.Errorf("grep = %+v, err=%v", grepRes, err)
	}

	// Verify PNG image reading produces ImageContent + structuredContent
	pngBytes := []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00, 0x00, 0x00, 0x00}
	if err := os.WriteFile(filepath.Join(dir, "dot.png"), pngBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	imgRes, err := readT.Execute(ctx, "r2", map[string]any{"path": "dot.png"}, nil, nil)
	if err != nil || len(imgRes.Content) != 2 || imgRes.Content[1].MimeType != "image/png" {
		t.Errorf("image read = %+v, err=%v", imgRes, err)
	}
	// Pi 1.11.0: the image note names the file as the model gave it.
	if len(imgRes.Content) > 0 && !strings.HasPrefix(imgRes.Content[0].Text, "Read image file dot.png [image/png]") {
		t.Errorf("image note = %q, want prefix %q", imgRes.Content[0].Text, "Read image file dot.png [image/png]")
	}

	bashT := tools.NewBashTool(dir)
	bashRes, err := bashT.Execute(ctx, "b1", map[string]any{"command": "echo hello-bash"}, nil, nil)
	if err != nil || !strings.Contains(bashRes.Content[0].Text, "hello-bash") {
		t.Errorf("bash = %+v, err=%v", bashRes, err)
	}
}

func editFile(t *testing.T, dir, path, oldText, newText string) error {
	t.Helper()
	editT := tools.NewEditTool(dir)
	_, err := editT.Execute(context.Background(), "e", map[string]any{
		"path":  path,
		"edits": []any{map[string]any{"oldText": oldText, "newText": newText}},
	}, nil, nil)
	return err
}

// A fuzzy match (oldText typed with ASCII quotes against a file that has curly ones) must change
// only the matched span: typographic quotes, em-dashes, U+3000 indents and Markdown trailing double
// spaces on every other line stay byte-identical.
func TestEditFuzzyMatchPreservesUntouchedBytes(t *testing.T) {
	dir := t.TempDir()
	lines := []string{
		"标题：“你好”——世界",
		"\u3000\u3000全角缩进的一行",
		"Markdown hard break  ",
		"const msg = “hello”;",
		"tail — dash\u00A0nbsp  ",
		"",
	}
	original := strings.Join(lines, "\n")
	file := filepath.Join(dir, "doc.md")
	if err := os.WriteFile(file, []byte(original), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. The whole line, typed with ASCII quotes: located fuzzily, replaced in place.
	if err := editFile(t, dir, "doc.md", `const msg = "hello";`, `const msg = "bye";`); err != nil {
		t.Fatalf("fuzzy edit: %v", err)
	}
	want := strings.Replace(original, "const msg = “hello”;", `const msg = "bye";`, 1)
	got, _ := os.ReadFile(file)
	if string(got) != want {
		t.Fatalf("fuzzy edit rewrote bytes outside the match:\n got %q\nwant %q", got, want)
	}

	// 2. A match that starts and ends on folded multi-byte characters covers them completely.
	if err := os.WriteFile(file, []byte(original), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := editFile(t, dir, "doc.md", `"hello"`, `'x'`); err != nil {
		t.Fatalf("fuzzy edit on quotes: %v", err)
	}
	want = strings.Replace(original, "“hello”", `'x'`, 1)
	got, _ = os.ReadFile(file)
	if string(got) != want {
		t.Fatalf("fuzzy edit on quotes:\n got %q\nwant %q", got, want)
	}

	// 3. A match at the end of a line leaves the trailing whitespace after it alone, and a match
	// spanning lines replaces exactly the span between its first and last character.
	if err := os.WriteFile(file, []byte(original), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := editFile(t, dir, "doc.md", "tail - dash nbsp", "TAIL"); err != nil {
		t.Fatalf("fuzzy edit at line end: %v", err)
	}
	want = strings.Replace(original, "tail — dash\u00A0nbsp  ", "TAIL  ", 1)
	got, _ = os.ReadFile(file)
	if string(got) != want {
		t.Fatalf("fuzzy edit at line end:\n got %q\nwant %q", got, want)
	}
	if err := editFile(t, dir, "doc.md", "Markdown hard break\nconst msg = \"hello\";", "joined"); err != nil {
		t.Fatalf("fuzzy multi-line edit: %v", err)
	}
	want = strings.Replace(want, "Markdown hard break  \nconst msg = “hello”;", "joined", 1)
	got, _ = os.ReadFile(file)
	if string(got) != want {
		t.Fatalf("fuzzy multi-line edit:\n got %q\nwant %q", got, want)
	}

	// 4. Ambiguous and missing fuzzy matches are still refused, and refusing writes nothing.
	if err := os.WriteFile(file, []byte("a “b”\na “b”\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := editFile(t, dir, "doc.md", `a "b"`, "c"); err == nil || !strings.Contains(err.Error(), "Found 2 occurrences") {
		t.Errorf("ambiguous fuzzy match: err=%v", err)
	}
	if err := editFile(t, dir, "doc.md", "   ", "c"); err == nil || !strings.Contains(err.Error(), "Could not find") {
		t.Errorf("whitespace-only oldText: err=%v", err)
	}
	got, _ = os.ReadFile(file)
	if string(got) != "a “b”\na “b”\n" {
		t.Errorf("refused edits changed the file: %q", got)
	}
}

func TestEditWritesAtomicallyAndKeepsPermissions(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "run.sh")
	if err := os.WriteFile(file, []byte("#!/bin/sh\necho one\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(file, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := editFile(t, dir, "run.sh", "echo one", "echo two"); err != nil {
		t.Fatalf("edit: %v", err)
	}
	got, _ := os.ReadFile(file)
	if string(got) != "#!/bin/sh\necho two\n" {
		t.Errorf("content = %q", got)
	}
	if runtime.GOOS != "windows" {
		st, err := os.Stat(file)
		if err != nil {
			t.Fatal(err)
		}
		if st.Mode().Perm() != 0o755 {
			t.Errorf("permissions = %o, want 755", st.Mode().Perm())
		}
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 || entries[0].Name() != "run.sh" {
		names := make([]string, len(entries))
		for i, e := range entries {
			names[i] = e.Name()
		}
		t.Errorf("temp files left behind: %v", names)
	}

	if runtime.GOOS == "windows" {
		return
	}
	// A symlink keeps pointing at its target, which receives the new content.
	link := filepath.Join(dir, "link.sh")
	if err := os.Symlink(file, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if err := editFile(t, dir, "link.sh", "echo two", "echo three"); err != nil {
		t.Fatalf("edit through symlink: %v", err)
	}
	if li, err := os.Lstat(link); err != nil || li.Mode()&os.ModeSymlink == 0 {
		t.Errorf("symlink was replaced by a regular file (err=%v)", err)
	}
	got, _ = os.ReadFile(file)
	if string(got) != "#!/bin/sh\necho three\n" {
		t.Errorf("symlink target content = %q", got)
	}

	// A read-only file is refused, as a direct write would be (root can write anything, so skip there).
	if os.Geteuid() != 0 {
		ro := filepath.Join(dir, "ro.txt")
		if err := os.WriteFile(ro, []byte("keep\n"), 0o444); err != nil {
			t.Fatal(err)
		}
		if err := tools.WriteFileAtomic(ro, []byte("changed\n"), 0o644); err == nil {
			t.Errorf("WriteFileAtomic replaced a read-only file")
		}
		got, _ = os.ReadFile(ro)
		if string(got) != "keep\n" {
			t.Errorf("read-only file content = %q", got)
		}
	}
}

// Pi 1.11.0: paths are used as written. A leading "@" and Unicode spaces are part of the name.
func TestResolvePathKeepsAtPrefixAndUnicodeSpaces(t *testing.T) {
	dir := t.TempDir()
	ctx := context.Background()

	if got, want := tools.ResolvePath("@types/global.d.ts", dir), filepath.Join(dir, "@types", "global.d.ts"); got != want {
		t.Errorf("ResolvePath(@types/global.d.ts) = %q, want %q", got, want)
	}
	wide := "会議\u3000メモ.md"
	if got, want := tools.ResolvePath(wide, dir), filepath.Join(dir, wide); got != want {
		t.Errorf("ResolvePath(%q) = %q, want %q", wide, got, want)
	}

	writeT := tools.NewWriteTool(dir)
	readT := tools.NewReadTool(dir)
	for _, p := range []string{"@types/global.d.ts", wide} {
		if _, err := writeT.Execute(ctx, "w", map[string]any{"path": p, "content": "declare const x: number;\n"}, nil, nil); err != nil {
			t.Fatalf("write %q: %v", p, err)
		}
		if _, err := os.Stat(filepath.Join(dir, filepath.FromSlash(p))); err != nil {
			t.Errorf("write %q did not create the path as written: %v", p, err)
		}
		res, err := readT.Execute(ctx, "r", map[string]any{"path": p}, nil, nil)
		if err != nil || !strings.Contains(res.Content[0].Text, "declare const x") {
			t.Errorf("read %q: res=%+v err=%v", p, res, err)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "types")); err == nil {
		t.Errorf("write of @types/... created a types/ directory")
	}
	if err := editFile(t, dir, wide, "number", "string"); err != nil {
		t.Errorf("edit %q: %v", wide, err)
	}
}

func TestResolveExistingPathTriesSpellingVariantsOnlyWhenMissing(t *testing.T) {
	dir := t.TempDir()
	ctx := context.Background()
	readT := tools.NewReadTool(dir)
	mustWrite := func(name, content string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	read := func(name string) string {
		t.Helper()
		res, err := readT.Execute(ctx, "r", map[string]any{"path": name}, nil, nil)
		if err != nil {
			t.Fatalf("read %q: %v", name, err)
		}
		return res.Content[0].Text
	}

	// NFD on disk (as macOS stores names), NFC asked for.
	mustWrite("cafe\u0301.txt", "nfd")
	if got := read("caf\u00e9.txt"); got != "nfd" {
		t.Errorf("NFD variant: read %q", got)
	}
	// A curly apostrophe on disk, a plain one asked for.
	mustWrite("it\u2019s.txt", "curly")
	if got := read("it's.txt"); got != "curly" {
		t.Errorf("curly apostrophe variant: read %q", got)
	}
	if got := filepath.Base(tools.ResolveExistingPath("it's.txt", dir)); got != "it\u2019s.txt" {
		t.Errorf("ResolveExistingPath(it's.txt) base = %q", got)
	}
	// U+202F before AM/PM (macOS screenshot names), a plain space asked for.
	mustWrite("Shot at 10.00.00\u202FAM.txt", "narrow")
	if got := read("Shot at 10.00.00 AM.txt"); got != "narrow" {
		t.Errorf("narrow no-break space variant: read %q", got)
	}
	// A Unicode space asked for, plain spaces on disk: the last fallback.
	mustWrite("plain space.txt", "plain")
	if got := read("plain\u3000space.txt"); got != "plain" {
		t.Errorf("plain space fallback: read %q", got)
	}

	// The path as written always wins over a variant.
	mustWrite("it's.txt", "exact")
	if got := read("it's.txt"); got != "exact" {
		t.Errorf("exact path must win: read %q", got)
	}
	if got, want := tools.ResolveExistingPath("it's.txt", dir), filepath.Join(dir, "it's.txt"); got != want {
		t.Errorf("ResolveExistingPath exact = %q, want %q", got, want)
	}
	// Nothing by any spelling: the exact path comes back, so errors name what was asked for.
	if got, want := tools.ResolveExistingPath("missing's.txt", dir), filepath.Join(dir, "missing's.txt"); got != want {
		t.Errorf("ResolveExistingPath missing = %q, want %q", got, want)
	}
	// Only the spelling given varies, never the cwd: a variant of the cwd's own name is not tried.
	cwd := filepath.Join(dir, "it's dir")
	if err := os.MkdirAll(filepath.Join(dir, "it\u2019s dir"), 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(filepath.Join("it\u2019s dir", "a.txt"), "other dir")
	if got, want := tools.ResolveExistingPath("a.txt", cwd), filepath.Join(cwd, "a.txt"); got != want {
		t.Errorf("ResolveExistingPath varied the cwd: %q, want %q", got, want)
	}

	// write keeps the exact path even when a variant exists.
	writeT := tools.NewWriteTool(dir)
	if _, err := writeT.Execute(ctx, "w", map[string]any{"path": "new's.txt", "content": "w"}, nil, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "new's.txt")); err != nil {
		t.Errorf("write did not use the exact path: %v", err)
	}
}

package hashline_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"pi-go/ext/hashline"
	"pi-go/pkg/agent"
	"pi-go/pkg/extensions"
	piruntime "pi-go/pkg/runtime"
)

func TestLineHashReferenceVectors(t *testing.T) {
	// Reference values computed independently: MD5(uint32le(seed) || line without whitespace)[0],
	// high nibble first, in the alphabet ZPMQVRWSNKTXJBYH.
	cases := []struct {
		line int
		text string
		want string
	}{
		{1, "package main", "KY"},
		{2, "", "HM"},
		{3, "func main() {", "QV"},
		{4, "\tfmt.Println(\"hi\")", "WK"},
		{5, "}", "PM"},
		{7, "}", "XQ"},
		{12, "---", "XS"},
		{1, "你好，世界", "VQ"},
	}
	for _, c := range cases {
		if got := hashline.LineHash(c.line, c.text); got != c.want {
			t.Errorf("LineHash(%d, %q) = %q, want %q", c.line, c.text, got, c.want)
		}
	}
	// Whitespace does not change the hash, and a line with letters or digits hashes the same anywhere.
	if a, b := hashline.LineHash(4, "\tfmt.Println(\"hi\")"), hashline.LineHash(9, "   fmt.Println(\"hi\")  \r"); a != b {
		t.Errorf("indentation or line number changed the hash of a line with letters: %q vs %q", a, b)
	}
	// Lines without letters or digits are told apart by their line number.
	if hashline.LineHash(5, "}") == hashline.LineHash(7, "}") {
		t.Errorf("two brace-only lines share a hash")
	}
	for _, r := range hashline.LineHash(1, "x") {
		if !strings.ContainsRune(hashline.Alphabet, r) {
			t.Errorf("hash symbol %q is outside the alphabet", r)
		}
	}
	if got := hashline.FormatLine(3, "func main() {"); got != "3#QV:func main() {" {
		t.Errorf("FormatLine = %q", got)
	}
	if got := hashline.FormatContent("package main\r\n\r\nfunc main() {\r\n", 1); got != "1#KY:package main\n2#HM:\n3#QV:func main() {" {
		t.Errorf("FormatContent = %q", got)
	}
}

func anchor(content string, line int) string {
	lines := strings.Split(strings.ReplaceAll(content, "\r\n", "\n"), "\n")
	return hashline.Anchor(line, lines[line-1])
}

func TestApplyEditsReplaceAppendPrependBatch(t *testing.T) {
	src := "one\ntwo\nthree\nfour\nfive\n"
	out, err := hashline.ApplyEdits([]byte(src), []hashline.Edit{
		{Op: "replace", Pos: anchor(src, 2), End: anchor(src, 3), Lines: []string{"TWO", "THREE", "extra"}},
		{Op: "append", Pos: anchor(src, 5), Lines: []string{"six"}},
		{Op: "prepend", Pos: anchor(src, 1), Lines: []string{"zero"}},
		{Op: "append", Lines: []string{"eof"}},
		{Op: "prepend", Lines: []string{"bof"}},
		{Op: "replace", Pos: anchor(src, 4)}, // delete line 4
	}, "f.txt")
	if err != nil {
		t.Fatalf("ApplyEdits: %v", err)
	}
	want := "bof\nzero\none\nTWO\nTHREE\nextra\nfive\nsix\neof\n"
	if string(out) != want {
		t.Errorf("batch result:\n got %q\nwant %q", out, want)
	}

	// Inserts next to a replaced range are fine at its edges and refused inside it.
	out, err = hashline.ApplyEdits([]byte(src), []hashline.Edit{
		{Op: "replace", Pos: anchor(src, 2), End: anchor(src, 4), Lines: []string{"X"}},
		{Op: "prepend", Pos: anchor(src, 2), Lines: []string{"before"}},
		{Op: "append", Pos: anchor(src, 4), Lines: []string{"after"}},
	}, "f.txt")
	if err != nil || string(out) != "one\nbefore\nX\nafter\nfive\n" {
		t.Errorf("inserts at range edges: out=%q err=%v", out, err)
	}
	for _, bad := range [][]hashline.Edit{
		{{Op: "replace", Pos: anchor(src, 2), End: anchor(src, 4), Lines: []string{"X"}}, {Op: "append", Pos: anchor(src, 3), Lines: []string{"in"}}},
		{{Op: "replace", Pos: anchor(src, 1), End: anchor(src, 3), Lines: []string{"X"}}, {Op: "replace", Pos: anchor(src, 3), Lines: []string{"Y"}}},
		{{Op: "replace", Pos: anchor(src, 3), End: anchor(src, 2), Lines: []string{"X"}}},
		{{Op: "replace", Lines: []string{"X"}}},
		{{Op: "append", Pos: anchor(src, 1)}},
		{{Op: "move", Pos: anchor(src, 1), Lines: []string{"X"}}},
		{{Op: "replace", Pos: "99#ZZ", Lines: []string{"X"}}},
		{{Op: "replace", Pos: "two", Lines: []string{"X"}}},
		{{Op: "replace", Pos: anchor(src, 2), Lines: []string{"two"}}}, // no change
		{},
	} {
		got, err := hashline.ApplyEdits([]byte(src), bad, "f.txt")
		if err == nil {
			t.Errorf("edits %+v: expected an error", bad)
		}
		if string(got) != src {
			t.Errorf("edits %+v: content changed despite the error", bad)
		}
	}

	// Anchors may be pasted as whole tagged lines, and tagged new content is untagged.
	out, err = hashline.ApplyEdits([]byte(src), []hashline.Edit{
		{Op: "replace", Pos: hashline.FormatLine(2, "two"), Lines: []string{hashline.FormatLine(2, "deux")}},
	}, "f.txt")
	if err != nil || string(out) != "one\ndeux\nthree\nfour\nfive\n" {
		t.Errorf("tagged anchor and content: out=%q err=%v", out, err)
	}
}

func TestApplyEditsPreservesBOMCRLFAndUntouchedBytes(t *testing.T) {
	// BOM, CRLF endings, one stray LF-only line, trailing spaces, a tab-indented line, and no final newline.
	src := "\xEF\xBB\xBFalpha  \r\n\tbeta\r\ngamma\nd\u00e9lta “quoted”\r\nlast"
	plain := strings.TrimPrefix(src, "\xEF\xBB\xBF")
	out, err := hashline.ApplyEdits([]byte(src), []hashline.Edit{
		{Op: "replace", Pos: anchor(plain, 2), Lines: []string{"\tBETA", "\tbeta2"}},
		{Op: "append", Lines: []string{"appended"}},
	}, "f.txt")
	if err != nil {
		t.Fatalf("ApplyEdits: %v", err)
	}
	want := "\xEF\xBB\xBFalpha  \r\n\tBETA\r\n\tbeta2\r\ngamma\nd\u00e9lta “quoted”\r\nlast\r\nappended"
	if string(out) != want {
		t.Errorf("BOM/CRLF result:\n got %q\nwant %q", out, want)
	}

	// A file that ends with a newline keeps ending with one; an empty file gains its first lines.
	out, err = hashline.ApplyEdits([]byte("a\nb\n"), []hashline.Edit{{Op: "replace", Pos: hashline.Anchor(2, "b")}}, "f.txt")
	if err != nil || string(out) != "a\n" {
		t.Errorf("delete last line: out=%q err=%v", out, err)
	}
	out, err = hashline.ApplyEdits(nil, []hashline.Edit{{Op: "append", Lines: []string{"first", "second"}}}, "f.txt")
	if err != nil || string(out) != "first\nsecond\n" {
		t.Errorf("append to empty file: out=%q err=%v", out, err)
	}
}

func TestHashMismatchShowsCurrentAnchorsAndWritesNothing(t *testing.T) {
	read := "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\n"
	stale := anchor(read, 4)
	alsoFine := anchor(read, 8)
	current := strings.Replace(read, "l4", "l4 changed", 1)

	out, err := hashline.ApplyEdits([]byte(current), []hashline.Edit{
		{Op: "replace", Pos: alsoFine, Lines: []string{"L8"}},
		{Op: "replace", Pos: stale, Lines: []string{"L4"}},
	}, "f.txt")
	if string(out) != current {
		t.Fatalf("a stale anchor must leave the content untouched, got %q", out)
	}
	var mm *hashline.MismatchError
	if !errors.As(err, &mm) {
		t.Fatalf("expected *MismatchError, got %v", err)
	}
	if len(mm.Mismatches) != 1 || mm.Mismatches[0].Line != 4 || mm.Mismatches[0].Actual != hashline.LineHash(4, "l4 changed") {
		t.Errorf("mismatches = %+v", mm.Mismatches)
	}
	msg := err.Error()
	wantLines := []string{
		"    " + hashline.FormatLine(2, "l2"),
		"    " + hashline.FormatLine(3, "l3"),
		">>> " + hashline.FormatLine(4, "l4 changed"),
		"    " + hashline.FormatLine(5, "l5"),
		"    " + hashline.FormatLine(6, "l6"),
	}
	if !strings.Contains(msg, strings.Join(wantLines, "\n")) {
		t.Errorf("mismatch message lacks the current anchors with 2 lines of context:\n%s", msg)
	}
	for _, absent := range []string{hashline.FormatLine(1, "l1"), hashline.FormatLine(7, "l7")} {
		if strings.Contains(msg, absent) {
			t.Errorf("mismatch message shows more than 2 lines of context (%q):\n%s", absent, msg)
		}
	}

	// The anchors shown in the error work on retry.
	out, err = hashline.ApplyEdits([]byte(current), []hashline.Edit{
		{Op: "replace", Pos: ">>> " + hashline.FormatLine(4, "l4 changed"), Lines: []string{"L4"}},
	}, "f.txt")
	if err != nil || !strings.Contains(string(out), "l3\nL4\nl5") {
		t.Errorf("retry with the anchor from the error: out=%q err=%v", out, err)
	}
}

func TestReadFileWindowsAndLimits(t *testing.T) {
	var sb strings.Builder
	for i := 1; i <= 10; i++ {
		sb.WriteString("line ")
		sb.WriteString(strings.Repeat("x", i))
		sb.WriteString("\n")
	}
	data := []byte(sb.String())

	res, err := hashline.ReadFile(data, 0, 0, 0, 0)
	if err != nil || res.TotalLines != 10 || res.StartLine != 1 || res.EndLine != 10 || res.Truncated {
		t.Fatalf("full read: %+v err=%v", res, err)
	}
	if !strings.HasPrefix(res.Text, hashline.FormatLine(1, "line x")+"\n"+hashline.FormatLine(2, "line xx")) {
		t.Errorf("full read text: %q", res.Text)
	}

	res, err = hashline.ReadFile(data, 4, 2, 0, 0)
	if err != nil || res.StartLine != 4 || res.EndLine != 5 {
		t.Fatalf("window read: %+v err=%v", res, err)
	}
	if !strings.HasPrefix(res.Text, hashline.FormatLine(4, "line xxxx")) || !strings.Contains(res.Text, "[5 more lines in file. Use offset=6 to continue.]") {
		t.Errorf("window read text: %q", res.Text)
	}

	res, err = hashline.ReadFile(data, 1, 0, 3, 0)
	if err != nil || !res.Truncated || res.EndLine != 3 || !strings.Contains(res.Text, "[Showing lines 1-3 of 10. Use offset=4 to continue.]") {
		t.Errorf("line-limited read: %+v err=%v", res, err)
	}
	if _, err := hashline.ReadFile(data, 11, 0, 0, 0); err == nil {
		t.Errorf("offset beyond the end must fail")
	}
}

func findTool(t *testing.T, rt *piruntime.SessionRuntime, name string) agent.Tool {
	t.Helper()
	for _, tl := range rt.Agent().Tools() {
		if tl.Name == name {
			return tl
		}
	}
	t.Fatalf("tool %q not registered", name)
	return agent.Tool{}
}

func newRuntime(t *testing.T, ws string, ext extensions.InlineExtension) *piruntime.SessionRuntime {
	t.Helper()
	rt, err := piruntime.New(context.Background(), piruntime.Options{
		Cwd:        ws,
		NoSession:  true,
		Provider:   "deepseek",
		Model:      "deepseek-chat",
		NoMCP:      true,
		NoSkills:   true,
		Extensions: []extensions.InlineExtension{ext},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = rt.Close() })
	return rt
}

func TestExtensionToolsReadThenEditOnDisk(t *testing.T) {
	ctx := context.Background()
	ws := t.TempDir()
	file := filepath.Join(ws, "main.go")
	src := "package main\r\n\r\nfunc main() {\r\n\tprintln(\"hi\")\r\n}\r\n"
	if err := os.WriteFile(file, []byte(src), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(file, 0o755); err != nil {
		t.Fatal(err)
	}

	rt := newRuntime(t, ws, hashline.New(hashline.Options{}))
	readT := findTool(t, rt, hashline.ReadToolName)
	editT := findTool(t, rt, hashline.EditToolName)
	// The built-in tools stay as they are.
	if builtin := findTool(t, rt, "read"); strings.Contains(builtin.Description, "LINE#HASH") {
		t.Errorf("built-in read was replaced without OverrideBuiltin")
	}

	callCtx := &agent.ToolCallContext{Cwd: ws}
	res, err := readT.Execute(ctx, "r1", map[string]any{"path": "main.go"}, nil, callCtx)
	if err != nil {
		t.Fatalf("hashline_read: %v", err)
	}
	listing := res.Content[0].Text
	wantListing := strings.Join([]string{
		"1#KY:package main",
		"2#HM:",
		"3#QV:func main() {",
		hashline.FormatLine(4, "\tprintln(\"hi\")"),
		"5#PM:}",
	}, "\n")
	if listing != wantListing {
		t.Fatalf("hashline_read output:\n got %q\nwant %q", listing, wantListing)
	}

	// The model's arguments go through PrepareArguments like in the agent loop: `lines` as one string.
	args := editT.PrepareArguments(map[string]any{
		"path": "main.go",
		"edits": []any{
			map[string]any{"op": "replace", "pos": strings.SplitN(strings.Split(listing, "\n")[3], ":", 2)[0], "lines": "\tprintln(\"hello\")\n\tprintln(\"world\")"},
			map[string]any{"op": "prepend", "pos": "3#QV", "lines": []any{"// main prints a greeting."}},
		},
	})
	if _, err := editT.Execute(ctx, "e1", args, nil, callCtx); err != nil {
		t.Fatalf("hashline_edit: %v", err)
	}
	got, _ := os.ReadFile(file)
	want := "package main\r\n\r\n// main prints a greeting.\r\nfunc main() {\r\n\tprintln(\"hello\")\r\n\tprintln(\"world\")\r\n}\r\n"
	if string(got) != want {
		t.Fatalf("file after edit:\n got %q\nwant %q", got, want)
	}
	if runtime.GOOS != "windows" {
		st, err := os.Stat(file)
		if err != nil {
			t.Fatal(err)
		}
		if st.Mode().Perm() != 0o755 {
			t.Errorf("permissions not preserved: %o", st.Mode().Perm())
		}
	}
	entries, _ := os.ReadDir(ws)
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp-") {
			t.Errorf("temp file left behind: %s", e.Name())
		}
	}

	// The anchors of the first read are stale now: the edit is refused, names the current anchors,
	// and leaves the file alone.
	_, err = editT.Execute(ctx, "e2", editT.PrepareArguments(map[string]any{
		"path":  "main.go",
		"edits": []any{map[string]any{"op": "replace", "pos": "3#QV", "lines": []any{"func main() { // stale"}}},
	}), nil, callCtx)
	if err == nil || !strings.Contains(err.Error(), ">>> "+hashline.FormatLine(3, "// main prints a greeting.")) {
		t.Errorf("stale edit: err=%v", err)
	}
	after, _ := os.ReadFile(file)
	if string(after) != want {
		t.Errorf("stale edit changed the file: %q", after)
	}
}

func TestOverrideBuiltinReplacesReadAndEdit(t *testing.T) {
	ctx := context.Background()
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "a.txt"), []byte("first\nsecond\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	png := []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00, 0x00, 0x00, 0x00}
	if err := os.WriteFile(filepath.Join(ws, "dot.png"), png, 0o644); err != nil {
		t.Fatal(err)
	}

	rt := newRuntime(t, ws, hashline.New(hashline.Options{OverrideBuiltin: true}))
	readT := findTool(t, rt, "read")
	editT := findTool(t, rt, "edit")
	for _, tl := range rt.Agent().Tools() {
		if tl.Name == hashline.ReadToolName || tl.Name == hashline.EditToolName {
			t.Errorf("%s registered although the built-ins are overridden", tl.Name)
		}
	}
	callCtx := &agent.ToolCallContext{Cwd: ws}

	res, err := readT.Execute(ctx, "r1", map[string]any{"path": "a.txt"}, nil, callCtx)
	if err != nil || res.Content[0].Text != hashline.FormatLine(1, "first")+"\n"+hashline.FormatLine(2, "second") {
		t.Fatalf("overridden read: res=%+v err=%v", res, err)
	}
	// Images still go through Pi's image pipeline.
	img, err := readT.Execute(ctx, "r2", map[string]any{"path": "dot.png"}, nil, callCtx)
	if err != nil || len(img.Content) != 2 || img.Content[1].MimeType != "image/png" {
		t.Errorf("overridden read of an image: res=%+v err=%v", img, err)
	}

	args := editT.PrepareArguments(map[string]any{
		"path":  "a.txt",
		"edits": map[string]any{"op": "append", "pos": hashline.Anchor(2, "second"), "lines": []any{"third"}},
	})
	if _, err := editT.Execute(ctx, "e1", args, nil, callCtx); err != nil {
		t.Fatalf("overridden edit: %v", err)
	}
	if got, _ := os.ReadFile(filepath.Join(ws, "a.txt")); string(got) != "first\nsecond\nthird\n" {
		t.Errorf("file after overridden edit: %q", got)
	}
}

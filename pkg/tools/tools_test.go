package tools_test

import (
	"context"
	"os"
	"path/filepath"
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

	bashT := tools.NewBashTool(dir)
	bashRes, err := bashT.Execute(ctx, "b1", map[string]any{"command": "echo hello-bash"}, nil, nil)
	if err != nil || !strings.Contains(bashRes.Content[0].Text, "hello-bash") {
		t.Errorf("bash = %+v, err=%v", bashRes, err)
	}
}

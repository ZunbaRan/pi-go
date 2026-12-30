package rpc_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/extensions"
	"pi-go/pkg/rpc"
	"pi-go/pkg/runtime"
)

func TestRPCProtocolLifecycleForkAndAutoRetry(t *testing.T) {
	var reqCount atomic.Int32

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := reqCount.Add(1)
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)

		// Request #1: simulate transient 503 overload to exercise session-level auto-retry!
		if n == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":{"message":"503 server overloaded"}}`))
			return
		}

		w.Header().Set("Content-Type", "text/event-stream")
		chunk := func(delta map[string]any, finish any) {
			b, _ := json.Marshal(map[string]any{
				"id": "cmpl_1", "object": "chat.completion.chunk", "model": "fake-reasoner",
				"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}},
				"usage":   map[string]any{"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35},
			})
			fmt.Fprintf(w, "data: %s\n\n", b)
			w.(http.Flusher).Flush()
		}
		chunk(map[string]any{"role": "assistant", "reasoning_content": "thinking..."}, nil)
		chunk(map[string]any{"content": "Hello\u2028RPC world!"}, nil)
		chunk(map[string]any{}, "stop")
		fmt.Fprint(w, "data: [DONE]\n\n")
	})}
	go srv.Serve(ln)
	t.Cleanup(func() { srv.Close() })

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	modelsJSON, _ := json.Marshal(map[string]any{
		"providers": map[string]any{
			"fake": map[string]any{
				"baseUrl": "http://" + ln.Addr().String() + "/v1",
				"api":     "openai-completions",
				"apiKey":  "test-key",
				"models": []any{
					map[string]any{"id": "fake-reasoner", "reasoning": true, "contextWindow": 32000, "maxTokens": 1024},
				},
			},
		},
	})
	_ = os.WriteFile(filepath.Join(agentDir, "models.json"), modelsJSON, 0o600)
	_ = os.WriteFile(filepath.Join(agentDir, "SYSTEM.md"), []byte("Custom RPC system prompt."), 0o600)

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		Provider:       "fake",
		Model:          "fake-reasoner",
		ThinkingLevel:  ai.ThinkingLow,
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoMCP:          true,
		RetrySettings: &runtime.RetrySettings{
			Enabled:    true,
			MaxRetries: 2,
			BaseDelay:  20, // fast 20ms backoff for unit test
			MaxDelay:   100,
		},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	rpcSrv := rpc.NewServer(rt, outW)

	doneSrv := make(chan error, 1)
	go func() {
		err := rpcSrv.Serve(ctx, inR)
		_ = outW.Close()
		doneSrv <- err
	}()

	linesCh := make(chan map[string]any, 128)
	go func() {
		br := bufio.NewReader(outR)
		for {
			raw, err := br.ReadBytes('\n')
			raw = bytes.TrimSpace(raw)
			if len(raw) > 0 {
				var m map[string]any
				if json.Unmarshal(raw, &m) == nil {
					linesCh <- m
				}
			}
			if err != nil {
				close(linesCh)
				return
			}
		}
	}()

	send := func(m map[string]any) {
		b, _ := json.Marshal(m)
		_, _ = inW.Write(append(b, '\n'))
	}

	waitResp := func(id string) map[string]any {
		t.Helper()
		for m := range linesCh {
			if m["type"] == "response" && m["id"] == id {
				return m
			}
		}
		t.Fatalf("EOF waiting for response %s", id)
		return nil
	}

	// 1. get_state
	send(map[string]any{"id": "1", "type": "get_state"})
	stResp := waitResp("1")
	if stResp["success"] != true {
		t.Fatalf("get_state failed: %+v", stResp)
	}

	// 2. prompt -> triggers 503 -> auto_retry_start -> retry -> auto_retry_end -> text_delta -> agent_settled!
	send(map[string]any{"id": "2", "type": "prompt", "message": "ping\u2028line"})

	var sawRetryStart, sawRetryEnd, sawTextDelta bool
	var collectedText strings.Builder
	for m := range linesCh {
		switch m["type"] {
		case "auto_retry_start":
			sawRetryStart = true
		case "auto_retry_end":
			if m["success"] == true {
				sawRetryEnd = true
			}
		case "message_update":
			ame, _ := m["assistantMessageEvent"].(map[string]any)
			if ame["type"] == "text_delta" {
				sawTextDelta = true
				s, _ := ame["delta"].(string)
				collectedText.WriteString(s)
			}
		case "agent_settled":
			if m["aborted"] != false {
				t.Errorf("expected aborted=false on agent_settled, got %+v", m)
			}
			goto settled
		}
	}
settled:
	if !sawRetryStart || !sawRetryEnd {
		t.Errorf("expected auto_retry_start and auto_retry_end, got start=%v end=%v", sawRetryStart, sawRetryEnd)
	}
	if !sawTextDelta || collectedText.String() != "Hello\u2028RPC world!" {
		t.Errorf("unexpected streamed text: %q", collectedText.String())
	}

	// 3. get_fork_messages & fork & get_session_stats
	send(map[string]any{"id": "3", "type": "get_fork_messages"})
	fmResp := waitResp("3")
	fmData, _ := fmResp["data"].(map[string]any)
	fMsgs, _ := fmData["messages"].([]any)
	if len(fMsgs) != 1 {
		t.Fatalf("expected 1 forkable user message, got %+v", fMsgs)
	}
	entryID := fMsgs[0].(map[string]any)["entryId"].(string)

	send(map[string]any{"id": "4", "type": "get_session_stats"})
	statsResp := waitResp("4")
	if statsResp["success"] != true {
		t.Fatalf("get_session_stats failed: %+v", statsResp)
	}

	send(map[string]any{"id": "5", "type": "fork", "entryId": entryID})
	forkResp := waitResp("5")
	if forkResp["success"] != true {
		t.Fatalf("fork failed: %+v", forkResp)
	}

	_ = inW.Close()
	if err := <-doneSrv; err != nil {
		t.Errorf("rpc server returned error: %v", err)
	}
}

func startTestRPCServer(t *testing.T, ctx context.Context, rt *runtime.SessionRuntime) (send func(map[string]any), closeIn func(), linesCh <-chan map[string]any, doneSrv <-chan error) {
	t.Helper()
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	rpcSrv := rpc.NewServer(rt, outW)

	done := make(chan error, 1)
	go func() {
		err := rpcSrv.Serve(ctx, inR)
		_ = outW.Close()
		done <- err
	}()

	ch := make(chan map[string]any, 256)
	go func() {
		br := bufio.NewReader(outR)
		for {
			raw, err := br.ReadBytes('\n')
			raw = bytes.TrimSpace(raw)
			if len(raw) > 0 {
				var m map[string]any
				if json.Unmarshal(raw, &m) == nil {
					ch <- m
				}
			}
			if err != nil {
				close(ch)
				return
			}
		}
	}()

	send = func(m map[string]any) {
		b, _ := json.Marshal(m)
		_, _ = inW.Write(append(b, '\n'))
	}
	closeIn = func() {
		_ = inW.Close()
	}
	return send, closeIn, ch, done
}

func TestRPCAbortBashDuringActiveBash(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoMCP:          true,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	send, closeIn, linesCh, doneSrv := startTestRPCServer(t, ctx, rt)

	marker := filepath.Join(work, "bash_started")
	send(map[string]any{
		"id":      "bash-1",
		"type":    "bash",
		"command": fmt.Sprintf("touch %q && sleep 30", marker),
	})

	deadline := time.Now().Add(5 * time.Second)
	for {
		if _, err := os.Stat(marker); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for bash command to start")
		}
		time.Sleep(10 * time.Millisecond)
	}

	abortStart := time.Now()
	send(map[string]any{"id": "abort-1", "type": "abort_bash"})

	var abortResp, bashResp map[string]any
	for abortResp == nil || bashResp == nil {
		select {
		case m, ok := <-linesCh:
			if !ok {
				t.Fatalf("EOF before receiving abort_bash and bash responses")
			}
			if m["type"] == "response" {
				switch m["id"] {
				case "abort-1":
					abortResp = m
				case "bash-1":
					bashResp = m
				}
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for abort_bash/bash responses (abort=%v bash=%v)", abortResp != nil, bashResp != nil)
		}
	}

	elapsed := time.Since(abortStart)
	if elapsed > 2*time.Second {
		t.Errorf("expected abort_bash to cancel bash quickly, took %v", elapsed)
	}
	if abortResp["success"] != true {
		t.Fatalf("expected abort_bash success=true, got %+v", abortResp)
	}
	if bashResp["success"] != true {
		t.Fatalf("expected bash response success=true, got %+v", bashResp)
	}
	data, _ := bashResp["data"].(map[string]any)
	if data["cancelled"] != true {
		t.Errorf("expected bash data.cancelled=true, got %+v", bashResp)
	}

	closeIn()
	if err := <-doneSrv; err != nil {
		t.Errorf("rpc server returned error: %v", err)
	}
}

func TestRPCExtensionUIDialogsDuringSyncCommands(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	var bashConfirmed atomic.Bool
	var switchConfirmed atomic.Bool
	var forkEditorText atomic.Value
	var treeConfirmed atomic.Bool

	ext := extensions.NewExtension("rpc-sync-ui-dialogs", func(pi extensions.API) error {
		pi.OnUserBash(func(ectx extensions.Context, ev extensions.UserBashEvent) (*extensions.UserBashResult, error) {
			ok, err := ectx.UI().Confirm(context.Background(), "Run Bash?", ev.Command, nil)
			if err != nil {
				return nil, err
			}
			bashConfirmed.Store(ok)
			return &extensions.UserBashResult{
				Handled:  true,
				Output:   "handled-after-confirm",
				ExitCode: 0,
			}, nil
		})
		pi.OnSessionBeforeSwitch(func(ectx extensions.Context, _ extensions.SessionBeforeSwitchEvent) (*extensions.SessionBeforeSwitchResult, error) {
			ok, err := ectx.UI().Confirm(context.Background(), "Switch Session?", "Proceed?", nil)
			if err != nil {
				return nil, err
			}
			switchConfirmed.Store(ok)
			return &extensions.SessionBeforeSwitchResult{Cancel: !ok}, nil
		})
		pi.OnSessionBeforeFork(func(ectx extensions.Context, _ extensions.SessionBeforeForkEvent) (*extensions.SessionBeforeForkResult, error) {
			val, ok, err := ectx.UI().Editor(context.Background(), "Fork Note", "prefill")
			if err != nil {
				return nil, err
			}
			if ok {
				forkEditorText.Store(val)
			}
			return &extensions.SessionBeforeForkResult{Cancel: !ok}, nil
		})
		pi.OnSessionBeforeTree(func(ectx extensions.Context, _ extensions.SessionBeforeTreeEvent) (*extensions.SessionBeforeTreeResult, error) {
			ok, err := ectx.UI().Confirm(context.Background(), "Navigate Tree?", "Confirm branch switch?", nil)
			if err != nil {
				return nil, err
			}
			treeConfirmed.Store(ok)
			return &extensions.SessionBeforeTreeResult{Cancel: !ok}, nil
		})
		return nil
	})

	streamFn := func(_ context.Context, model ai.Model, _ ai.TranscriptContext, _ ai.StreamOptions) *ai.EventStream {
		s := ai.NewEventStream(4)
		go func() {
			msg := ai.Message{
				Role:            ai.RoleAssistant,
				Content:         []ai.ContentBlock{ai.TextBlock("ok")},
				ContentIsBlocks: true,
				Provider:        model.Provider,
				Model:           model.ID,
				StopReason:      ai.StopComplete,
				Timestamp:       ai.NowMillis(),
			}
			s.Push(ai.AssistantMessageEvent{Type: ai.AssistantEventDone, Reason: msg.StopReason, Message: &msg})
			s.End(&msg)
		}()
		return s
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		Provider:       "deepseek",
		Model:          "deepseek-chat",
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoMCP:          true,
		Extensions:     []extensions.InlineExtension{ext},
		StreamFn:       streamFn,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	send, closeIn, linesCh, doneSrv := startTestRPCServer(t, ctx, rt)

	waitRespWithUI := func(id string) map[string]any {
		t.Helper()
		for {
			select {
			case m, ok := <-linesCh:
				if !ok {
					t.Fatalf("EOF waiting for response %s", id)
				}
				if m["type"] == "extension_ui_request" {
					reqID, _ := m["id"].(string)
					switch m["method"] {
					case "confirm":
						send(map[string]any{
							"type":      "extension_ui_response",
							"id":        reqID,
							"confirmed": true,
						})
					case "editor":
						send(map[string]any{
							"type":  "extension_ui_response",
							"id":    reqID,
							"value": "approved-fork-note",
						})
					}
				}
				if m["type"] == "response" && m["id"] == id {
					return m
				}
			case <-time.After(5 * time.Second):
				t.Fatalf("timed out waiting for response %s", id)
			}
		}
	}

	// Seed two turns so fork and navigate_tree have entries to target.
	send(map[string]any{"id": "p1", "type": "prompt", "message": "first message"})
	for m := range linesCh {
		if m["type"] == "agent_settled" {
			break
		}
	}
	send(map[string]any{"id": "p2", "type": "prompt", "message": "second message"})
	for m := range linesCh {
		if m["type"] == "agent_settled" {
			break
		}
	}

	// 1. bash with OnUserBash confirm dialog
	send(map[string]any{"id": "u-bash", "type": "bash", "command": "echo hi"})
	bashResp := waitRespWithUI("u-bash")
	if bashResp["success"] != true {
		t.Fatalf("bash failed: %+v", bashResp)
	}
	if !bashConfirmed.Load() {
		t.Errorf("expected OnUserBash confirm dialog to resolve true")
	}

	// Fetch forkable user entry IDs
	send(map[string]any{"id": "fm", "type": "get_fork_messages"})
	fmResp := waitRespWithUI("fm")
	fmData, _ := fmResp["data"].(map[string]any)
	fMsgs, _ := fmData["messages"].([]any)
	if len(fMsgs) < 2 {
		t.Fatalf("expected at least 2 forkable messages, got %+v", fMsgs)
	}
	firstEntryID := fMsgs[0].(map[string]any)["entryId"].(string)

	// 2. navigate_tree with OnSessionBeforeTree confirm dialog
	send(map[string]any{"id": "u-tree", "type": "navigate_tree", "targetId": firstEntryID})
	treeResp := waitRespWithUI("u-tree")
	if treeResp["success"] != true {
		t.Fatalf("navigate_tree failed: %+v", treeResp)
	}
	if !treeConfirmed.Load() {
		t.Errorf("expected OnSessionBeforeTree confirm dialog to resolve true")
	}

	// 3. fork with OnSessionBeforeFork editor dialog (no timeout!)
	send(map[string]any{"id": "u-fork", "type": "fork", "entryId": firstEntryID})
	forkResp := waitRespWithUI("u-fork")
	if forkResp["success"] != true {
		t.Fatalf("fork failed: %+v", forkResp)
	}
	if got, _ := forkEditorText.Load().(string); got != "approved-fork-note" {
		t.Errorf("expected OnSessionBeforeFork editor dialog value %q, got %q", "approved-fork-note", got)
	}

	// 4. new_session with OnSessionBeforeSwitch confirm dialog
	send(map[string]any{"id": "u-new", "type": "new_session"})
	newResp := waitRespWithUI("u-new")
	if newResp["success"] != true {
		t.Fatalf("new_session failed: %+v", newResp)
	}
	if !switchConfirmed.Load() {
		t.Errorf("expected OnSessionBeforeSwitch confirm dialog to resolve true")
	}

	closeIn()
	if err := <-doneSrv; err != nil {
		t.Errorf("rpc server returned error: %v", err)
	}
}

func TestRPCPipelinedFIFOOrderAndEOFDrain(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoMCP:          true,
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	send, closeIn, linesCh, doneSrv := startTestRPCServer(t, ctx, rt)

	// Pipeline multiple state-mutating and read commands and immediately close stdin.
	send(map[string]any{"id": "1", "type": "set_session_name", "name": "alpha"})
	send(map[string]any{"id": "2", "type": "get_state"})
	send(map[string]any{"id": "3", "type": "set_session_name", "name": "beta"})
	send(map[string]any{"id": "4", "type": "get_state"})
	send(map[string]any{"id": "5", "type": "set_session_name", "name": "gamma"})
	send(map[string]any{"id": "6", "type": "get_state"})
	closeIn()

	var responses []map[string]any
	for m := range linesCh {
		if m["type"] == "response" {
			responses = append(responses, m)
		}
	}

	if err := <-doneSrv; err != nil {
		t.Fatalf("rpc server returned error: %v", err)
	}
	if len(responses) != 6 {
		t.Fatalf("expected 6 drained responses, got %d: %+v", len(responses), responses)
	}

	expectedIDs := []string{"1", "2", "3", "4", "5", "6"}
	for i, wantID := range expectedIDs {
		if responses[i]["id"] != wantID || responses[i]["success"] != true {
			t.Errorf("response[%d] = %+v, want id=%s success=true", i, responses[i], wantID)
		}
	}

	checkStateName := func(idx int, want string) {
		t.Helper()
		data, _ := responses[idx]["data"].(map[string]any)
		if got, _ := data["sessionName"].(string); got != want {
			t.Errorf("response[%d] sessionName = %q, want %q", idx, got, want)
		}
	}
	checkStateName(1, "alpha")
	checkStateName(3, "beta")
	checkStateName(5, "gamma")
}

func TestRPCShutdownUnblocksPendingDialogAndWorker(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	work := t.TempDir()
	agentDir := filepath.Join(work, "agent")
	sessDir := filepath.Join(work, "sessions")
	_ = os.MkdirAll(agentDir, 0o700)

	ext := extensions.NewExtension("blocking-editor-ui", func(pi extensions.API) error {
		pi.OnUserBash(func(ectx extensions.Context, _ extensions.UserBashEvent) (*extensions.UserBashResult, error) {
			// Indefinite dialog (Editor has no timeout and uses context.Background()).
			_, _, _ = ectx.UI().Editor(context.Background(), "Indefinite Dialog", "")
			return &extensions.UserBashResult{Handled: true, Cancelled: true, ExitCode: 1}, nil
		})
		return nil
	})

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:            work,
		AgentDir:       agentDir,
		SessionDir:     sessDir,
		NoBuiltinTools: true,
		NoContextFiles: true,
		NoMCP:          true,
		Extensions:     []extensions.InlineExtension{ext},
	})
	if err != nil {
		t.Fatalf("runtime.New failed: %v", err)
	}
	defer rt.Close()

	srvCtx, cancelSrv := context.WithCancel(ctx)
	send, closeIn, linesCh, doneSrv := startTestRPCServer(t, srvCtx, rt)

	send(map[string]any{"id": "b1", "type": "bash", "command": "echo blocked"})
	send(map[string]any{"id": "s1", "type": "get_state"})

	// Wait until the indefinite editor dialog request has been emitted.
	for {
		select {
		case m, ok := <-linesCh:
			if !ok {
				t.Fatalf("EOF before extension_ui_request")
			}
			if m["type"] == "extension_ui_request" && m["method"] == "editor" {
				goto dialogOpen
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for extension_ui_request")
		}
	}

dialogOpen:
	// Cancel server context and close stdin without ever replying to the dialog.
	cancelSrv()
	closeIn()

	// Drain output pipe so writeObj cannot block on the unbuffered io.Pipe.
	go func() {
		for range linesCh {
		}
	}()

	select {
	case err := <-doneSrv:
		if err != nil {
			t.Errorf("expected nil error on shutdown, got %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for Serve to exit after cancellation with pending dialog")
	}
}

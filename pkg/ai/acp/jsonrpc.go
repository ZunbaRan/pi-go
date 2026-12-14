// Package acp implements a 100% ToS-compliant Agent Client Protocol (ACP v1)
// provider over stdio JSON-RPC 2.0 for Google Antigravity (`agy acp`), aligned
// with Fei-Craft/DS-Bot's local-agent architecture.
//
// Compliance invariant: pi-go NEVER extracts, scrapes, spoofs, or proxies
// Antigravity/Google OAuth tokens or client secrets. All authentication and
// model requests execute strictly through the unmodified official `agy` CLI.
package acp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	maxStderrTailBytes = 16 * 1024
	maxJSONRPCLineSize = 32 * 1024 * 1024
)

// RPCError represents a JSON-RPC 2.0 error object.
type RPCError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

func (e *RPCError) Error() string {
	if e == nil {
		return ""
	}
	if len(e.Data) > 0 && string(e.Data) != "null" {
		var detail string
		if json.Unmarshal(e.Data, &detail) == nil && detail != "" {
			return fmt.Sprintf("%s (%s)", e.Message, detail)
		}
		var obj map[string]any
		if json.Unmarshal(e.Data, &obj) == nil {
			if d, ok := obj["details"].(string); ok && d != "" && !strings.Contains(e.Message, d) {
				return fmt.Sprintf("%s: %s", e.Message, d)
			}
		}
	}
	return e.Message
}

type rpcEnvelope struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *RPCError       `json:"error,omitempty"`
}

type pendingRPC struct {
	resCh chan rpcReply
}

type rpcReply struct {
	result json.RawMessage
	err    error
}

// PeerConfig configures a stdio JSON-RPC 2.0 ACP subprocess peer.
type PeerConfig struct {
	Command        string
	Args           []string
	Dir            string
	Env            []string
	OnNotification func(method string, params json.RawMessage)
	OnRequest      func(ctx context.Context, method string, params json.RawMessage) (any, *RPCError)
}

// Peer manages a bidirectional newline-delimited JSON-RPC 2.0 session over a child process's stdio.
type Peer struct {
	cmd        *exec.Cmd
	stdin      *os.File
	stdoutRead *os.File
	stderrRead *os.File

	writeMu sync.Mutex
	mu      sync.Mutex
	nextID  atomic.Int64
	pending map[string]pendingRPC
	closed  bool
	closeCh chan struct{}
	exited  chan struct{}

	stderrMu  sync.Mutex
	stderrBuf []byte
	closeErr  error

	onNotification func(method string, params json.RawMessage)
	onRequest      func(ctx context.Context, method string, params json.RawMessage) (any, *RPCError)
}

// SpawnPeer starts the ACP subprocess with explicit os.Pipe() descriptors (avoiding StdoutPipe/Wait deadlocks)
// and begins pumping JSON-RPC 2.0 messages.
func SpawnPeer(cfg PeerConfig) (*Peer, error) {
	if strings.TrimSpace(cfg.Command) == "" {
		return nil, errors.New("ACP command is empty")
	}

	stdinR, stdinW, err := os.Pipe()
	if err != nil {
		return nil, fmt.Errorf("creating ACP stdin pipe: %w", err)
	}
	stdoutR, stdoutW, err := os.Pipe()
	if err != nil {
		_ = stdinR.Close()
		_ = stdinW.Close()
		return nil, fmt.Errorf("creating ACP stdout pipe: %w", err)
	}
	stderrR, stderrW, err := os.Pipe()
	if err != nil {
		_ = stdinR.Close()
		_ = stdinW.Close()
		_ = stdoutR.Close()
		_ = stdoutW.Close()
		return nil, fmt.Errorf("creating ACP stderr pipe: %w", err)
	}

	cmd := exec.Command(cfg.Command, cfg.Args...)
	if cfg.Dir != "" {
		cmd.Dir = cfg.Dir
	}
	if len(cfg.Env) > 0 {
		cmd.Env = cfg.Env
	}
	cmd.Stdin = stdinR
	cmd.Stdout = stdoutW
	cmd.Stderr = stderrW
	configureProcessGroup(cmd)

	if err := cmd.Start(); err != nil {
		_ = stdinR.Close()
		_ = stdinW.Close()
		_ = stdoutR.Close()
		_ = stdoutW.Close()
		_ = stderrR.Close()
		_ = stderrW.Close()
		return nil, fmt.Errorf("starting ACP process %q: %w", cfg.Command, err)
	}
	// Close child ends in parent immediately so EOF propagates accurately.
	_ = stdinR.Close()
	_ = stdoutW.Close()
	_ = stderrW.Close()

	p := &Peer{
		cmd:            cmd,
		stdin:          stdinW,
		stdoutRead:     stdoutR,
		stderrRead:     stderrR,
		pending:        make(map[string]pendingRPC),
		closeCh:        make(chan struct{}),
		exited:         make(chan struct{}),
		onNotification: cfg.OnNotification,
		onRequest:      cfg.OnRequest,
	}

	var stderrDone = make(chan struct{})
	go func() {
		defer close(stderrDone)
		p.readStderrLoop()
	}()
	go p.readStdoutLoop()
	go func() {
		waitErr := cmd.Wait()
		close(p.exited)
		// Allow stdout/stderr up to 250ms to drain buffered output before failing pending RPCs.
		select {
		case <-stderrDone:
		case <-time.After(250 * time.Millisecond):
		}
		_ = stderrR.Close()
		time.AfterFunc(250*time.Millisecond, func() {
			_ = stdoutR.Close()
		})
		errMsg := "ACP process exited"
		if waitErr != nil {
			errMsg = fmt.Sprintf("ACP process exited: %v", waitErr)
		}
		if tail := strings.TrimSpace(p.LastStderr()); tail != "" {
			errMsg = errMsg + ": " + tail
		}
		p.failAll(errors.New(errMsg))
	}()

	return p, nil
}

func (p *Peer) readStderrLoop() {
	buf := make([]byte, 4096)
	for {
		n, err := p.stderrRead.Read(buf)
		if n > 0 {
			p.stderrMu.Lock()
			p.stderrBuf = append(p.stderrBuf, buf[:n]...)
			if len(p.stderrBuf) > maxStderrTailBytes {
				p.stderrBuf = append([]byte(nil), p.stderrBuf[len(p.stderrBuf)-maxStderrTailBytes:]...)
			}
			p.stderrMu.Unlock()
		}
		if err != nil {
			return
		}
	}
}

// LastStderr returns the bounded stderr tail captured from the ACP process (ANSI-stripped).
func (p *Peer) LastStderr() string {
	p.stderrMu.Lock()
	raw := string(p.stderrBuf)
	p.stderrMu.Unlock()
	return strings.TrimSpace(StripANSI(raw))
}

func (p *Peer) readStdoutLoop() {
	scanner := bufio.NewScanner(p.stdoutRead)
	scanner.Buffer(make([]byte, 64*1024), maxJSONRPCLineSize)
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		var env rpcEnvelope
		if err := json.Unmarshal(line, &env); err != nil {
			continue
		}
		hasID := len(env.ID) > 0 && string(env.ID) != "null"
		switch {
		case env.Method != "" && hasID:
			// Server -> Client JSON-RPC request (e.g. session/request_permission)
			rawID := append(json.RawMessage(nil), env.ID...)
			rawParams := append(json.RawMessage(nil), env.Params...)
			method := env.Method
			go p.handleServerRequest(rawID, method, rawParams)

		case env.Method != "" && !hasID:
			// Server -> Client JSON-RPC notification (e.g. session/update)
			if p.onNotification != nil {
				p.onNotification(env.Method, env.Params)
			}

		case hasID:
			// Response to a Client -> Server request
			idKey := normalizeRPCIDKey(env.ID)
			p.mu.Lock()
			entry, ok := p.pending[idKey]
			if ok {
				delete(p.pending, idKey)
			}
			p.mu.Unlock()
			if ok {
				if env.Error != nil {
					entry.resCh <- rpcReply{err: env.Error}
				} else {
					entry.resCh <- rpcReply{result: env.Result}
				}
			}
		}
	}
	if err := scanner.Err(); err != nil && !errors.Is(err, os.ErrClosed) && !errors.Is(err, io.EOF) {
		p.failAll(fmt.Errorf("ACP stdout read error: %w", err))
		return
	}
	errMsg := "ACP stdout closed"
	if tail := p.LastStderr(); tail != "" {
		errMsg += ": " + tail
	}
	p.failAll(errors.New(errMsg))
}

func (p *Peer) handleServerRequest(rawID json.RawMessage, method string, params json.RawMessage) {
	if p.onRequest == nil {
		_ = p.sendRaw(map[string]any{
			"jsonrpc": "2.0",
			"id":      rawID,
			"error": map[string]any{
				"code":    -32601,
				"message": "method not found: " + method,
			},
		})
		return
	}
	reqCtx, cancel := context.WithCancel(context.Background())
	go func() {
		select {
		case <-p.closeCh:
			cancel()
		case <-reqCtx.Done():
		}
	}()
	res, rpcErr := p.onRequest(reqCtx, method, params)
	cancel()
	if rpcErr != nil {
		_ = p.sendRaw(map[string]any{
			"jsonrpc": "2.0",
			"id":      rawID,
			"error":   rpcErr,
		})
		return
	}
	_ = p.sendRaw(map[string]any{
		"jsonrpc": "2.0",
		"id":      rawID,
		"result":  res,
	})
}

func normalizeRPCIDKey(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if strings.HasPrefix(trimmed, "\"") {
		var s string
		if json.Unmarshal(raw, &s) == nil {
			return s
		}
	}
	return trimmed
}

func (p *Peer) sendRaw(msg any) error {
	b, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	p.writeMu.Lock()
	defer p.writeMu.Unlock()
	select {
	case <-p.closeCh:
		return p.CloseError()
	default:
	}
	_, err = p.stdin.Write(b)
	return err
}

// Notify sends a JSON-RPC 2.0 notification (no response expected).
func (p *Peer) Notify(method string, params any) error {
	return p.sendRaw(map[string]any{
		"jsonrpc": "2.0",
		"method":  method,
		"params":  params,
	})
}

// Call sends a JSON-RPC 2.0 request and waits for its response or ctx cancellation.
func (p *Peer) Call(ctx context.Context, method string, params any, out any) error {
	idNum := p.nextID.Add(1)
	idKey := fmt.Sprintf("%d", idNum)
	resCh := make(chan rpcReply, 1)

	p.mu.Lock()
	if p.closed {
		err := p.closeErr
		p.mu.Unlock()
		if err == nil {
			err = errors.New("ACP peer is closed")
		}
		return err
	}
	p.pending[idKey] = pendingRPC{resCh: resCh}
	p.mu.Unlock()

	err := p.sendRaw(map[string]any{
		"jsonrpc": "2.0",
		"id":      idNum,
		"method":  method,
		"params":  params,
	})
	if err != nil {
		p.mu.Lock()
		delete(p.pending, idKey)
		p.mu.Unlock()
		return err
	}

	select {
	case rep := <-resCh:
		if rep.err != nil {
			return rep.err
		}
		if out != nil && len(rep.result) > 0 {
			return json.Unmarshal(rep.result, out)
		}
		return nil
	case <-ctx.Done():
		p.mu.Lock()
		delete(p.pending, idKey)
		p.mu.Unlock()
		return ctx.Err()
	}
}

// IsClosed reports whether the peer has closed or exited.
func (p *Peer) IsClosed() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.closed
}

// CloseError returns the terminal error that closed the peer, if any.
func (p *Peer) CloseError() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.closeErr
}

func (p *Peer) failAll(err error) {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	p.closed = true
	if err == nil {
		err = errors.New("ACP peer closed")
	}
	p.closeErr = err
	close(p.closeCh)
	waiters := p.pending
	p.pending = make(map[string]pendingRPC)
	p.mu.Unlock()

	for _, w := range waiters {
		w.resCh <- rpcReply{err: err}
	}
}

// Close terminates the ACP child process gracefully (closing stdin, waiting briefly, then SIGTERM -> SIGKILL).
func (p *Peer) Close(grace time.Duration) error {
	if p == nil {
		return nil
	}
	p.failAll(errors.New("ACP peer closed by host"))
	_ = p.stdin.Close()
	if grace <= 0 {
		grace = 1500 * time.Millisecond
	}
	select {
	case <-p.exited:
	case <-time.After(300 * time.Millisecond):
		terminateProcessGroup(p.cmd, p.exited, grace)
	}
	_ = p.stdoutRead.Close()
	_ = p.stderrRead.Close()
	return nil
}

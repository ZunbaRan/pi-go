package rpc

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"sync"
	"time"

	"pi-go/pkg/extensions"
)

type uiResponsePayload struct {
	ID        string `json:"id"`
	Value     string `json:"value"`
	Confirmed bool   `json:"confirmed"`
	Cancelled bool   `json:"cancelled"`
}

type rpcUIContext struct {
	srv     *Server
	mu      sync.Mutex
	pending map[string]chan uiResponsePayload
	srvCtx  context.Context
	stopCh  chan struct{}
	stopped bool
}

func newRPCUIContext(srv *Server) *rpcUIContext {
	return &rpcUIContext{
		srv:     srv,
		pending: make(map[string]chan uiResponsePayload),
	}
}

func (u *rpcUIContext) start(srvCtx context.Context) {
	u.mu.Lock()
	u.srvCtx = srvCtx
	u.stopCh = make(chan struct{})
	u.stopped = false
	u.mu.Unlock()
}

func (u *rpcUIContext) stop() {
	u.mu.Lock()
	if !u.stopped {
		u.stopped = true
		if u.stopCh != nil {
			close(u.stopCh)
		}
	}
	u.mu.Unlock()
}

func newUIReqID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func (u *rpcUIContext) resolve(resp uiResponsePayload) {
	u.mu.Lock()
	ch, ok := u.pending[resp.ID]
	if ok {
		delete(u.pending, resp.ID)
	}
	u.mu.Unlock()
	if ok {
		select {
		case ch <- resp:
		default:
		}
	}
}

func (u *rpcUIContext) waitDialog(ctx context.Context, opts *extensions.DialogOptions, req map[string]any) (uiResponsePayload, bool) {
	if ctx.Err() != nil {
		return uiResponsePayload{Cancelled: true}, false
	}
	id := newUIReqID()
	ch := make(chan uiResponsePayload, 1)

	u.mu.Lock()
	if u.stopped || (u.srvCtx != nil && u.srvCtx.Err() != nil) {
		u.mu.Unlock()
		return uiResponsePayload{Cancelled: true}, false
	}
	stopCh := u.stopCh
	var srvDone <-chan struct{}
	if u.srvCtx != nil {
		srvDone = u.srvCtx.Done()
	}
	u.pending[id] = ch
	u.mu.Unlock()

	defer func() {
		u.mu.Lock()
		delete(u.pending, id)
		u.mu.Unlock()
	}()

	wire := make(map[string]any, len(req)+2)
	wire["type"] = "extension_ui_request"
	wire["id"] = id
	for k, v := range req {
		wire[k] = v
	}
	if opts != nil && opts.TimeoutMs > 0 {
		wire["timeout"] = opts.TimeoutMs
	}
	u.srv.writeObj(wire)

	waitCtx := ctx
	var cancel context.CancelFunc
	if opts != nil && opts.TimeoutMs > 0 {
		waitCtx, cancel = context.WithTimeout(ctx, time.Duration(opts.TimeoutMs)*time.Millisecond)
		defer cancel()
	}

	select {
	case resp := <-ch:
		return resp, !resp.Cancelled
	case <-waitCtx.Done():
		return uiResponsePayload{Cancelled: true}, false
	case <-srvDone:
		return uiResponsePayload{Cancelled: true}, false
	case <-stopCh:
		select {
		case resp := <-ch:
			return resp, !resp.Cancelled
		default:
			return uiResponsePayload{Cancelled: true}, false
		}
	}
}

func (u *rpcUIContext) Select(ctx context.Context, title string, options []string, opts *extensions.DialogOptions) (string, bool, error) {
	resp, ok := u.waitDialog(ctx, opts, map[string]any{
		"method":  "select",
		"title":   title,
		"options": options,
	})
	if !ok {
		return "", false, nil
	}
	return resp.Value, true, nil
}

func (u *rpcUIContext) Confirm(ctx context.Context, title, message string, opts *extensions.DialogOptions) (bool, error) {
	resp, ok := u.waitDialog(ctx, opts, map[string]any{
		"method":  "confirm",
		"title":   title,
		"message": message,
	})
	if !ok {
		return false, nil
	}
	return resp.Confirmed, nil
}

func (u *rpcUIContext) Input(ctx context.Context, title, placeholder string, opts *extensions.DialogOptions) (string, bool, error) {
	req := map[string]any{
		"method": "input",
		"title":  title,
	}
	if placeholder != "" {
		req["placeholder"] = placeholder
	}
	resp, ok := u.waitDialog(ctx, opts, req)
	if !ok {
		return "", false, nil
	}
	return resp.Value, true, nil
}

func (u *rpcUIContext) Editor(ctx context.Context, title, prefill string) (string, bool, error) {
	req := map[string]any{
		"method": "editor",
		"title":  title,
	}
	if prefill != "" {
		req["prefill"] = prefill
	}
	resp, ok := u.waitDialog(ctx, nil, req)
	if !ok {
		return "", false, nil
	}
	return resp.Value, true, nil
}

func (u *rpcUIContext) Notify(message string, notifyType string) {
	req := map[string]any{
		"type":    "extension_ui_request",
		"id":      newUIReqID(),
		"method":  "notify",
		"message": message,
	}
	if notifyType != "" {
		req["notifyType"] = notifyType
	}
	u.srv.writeObj(req)
}

func (u *rpcUIContext) SetStatus(key string, text *string) {
	u.srv.writeObj(map[string]any{
		"type":       "extension_ui_request",
		"id":         newUIReqID(),
		"method":     "setStatus",
		"statusKey":  key,
		"statusText": text,
	})
}

func (u *rpcUIContext) SetWidget(key string, lines []string, placement extensions.WidgetPlacement) {
	req := map[string]any{
		"type":        "extension_ui_request",
		"id":          newUIReqID(),
		"method":      "setWidget",
		"widgetKey":   key,
		"widgetLines": lines,
	}
	if placement != "" {
		req["widgetPlacement"] = placement
	}
	u.srv.writeObj(req)
}

func (u *rpcUIContext) SetTitle(title string) {
	u.srv.writeObj(map[string]any{
		"type":   "extension_ui_request",
		"id":     newUIReqID(),
		"method": "setTitle",
		"title":  title,
	})
}

func (u *rpcUIContext) SetEditorText(text string) {
	u.srv.writeObj(map[string]any{
		"type":   "extension_ui_request",
		"id":     newUIReqID(),
		"method": "set_editor_text",
		"text":   text,
	})
}

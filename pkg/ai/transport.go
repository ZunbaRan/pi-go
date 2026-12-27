package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

const (
	// DefaultMaxRetries is the number of transport retries when StreamOptions.MaxRetries is 0.
	DefaultMaxRetries = 2
	// DefaultStreamIdleTimeout ends a stream that has been silent this long.
	DefaultStreamIdleTimeout = 90 * time.Second
	// UserAgent identifies this client to providers.
	UserAgent = "pi-go/1.9.2"
)

var errRequestAborted = errors.New("Request was aborted")

// IdleWatchdog cancels a request when nothing has arrived for a while.
type IdleWatchdog struct {
	timeout time.Duration
	timer   *time.Timer
	cancel  context.CancelFunc
	tripped atomic.Bool
}

// NewIdleWatchdog returns a context cancelled after timeout without activity
// (DefaultStreamIdleTimeout when timeout is not positive). Call Stop when done.
func NewIdleWatchdog(ctx context.Context, timeout time.Duration) (context.Context, *IdleWatchdog) {
	if timeout <= 0 {
		timeout = DefaultStreamIdleTimeout
	}
	ctx, cancel := context.WithCancel(ctx)
	w := &IdleWatchdog{timeout: timeout, cancel: cancel}
	w.timer = time.AfterFunc(timeout, func() {
		w.tripped.Store(true)
		cancel()
	})
	return ctx, w
}

// Reset restarts the idle period, optionally after a planned pause.
func (w *IdleWatchdog) Reset(pause time.Duration) {
	if w != nil && !w.tripped.Load() {
		w.timer.Reset(w.timeout + pause)
	}
}

// Stop releases the watchdog and its context.
func (w *IdleWatchdog) Stop() {
	w.timer.Stop()
	w.cancel()
}

// Tripped reports whether the idle period ran out.
func (w *IdleWatchdog) Tripped() bool { return w.tripped.Load() }

// Timeout returns the idle period.
func (w *IdleWatchdog) Timeout() time.Duration { return w.timeout }

// Reader wraps r so that every read that returns data restarts the idle period.
func (w *IdleWatchdog) Reader(r io.Reader) io.Reader { return watchedReader{r, w} }

type watchedReader struct {
	r io.Reader
	w *IdleWatchdog
}

func (r watchedReader) Read(p []byte) (int, error) {
	n, err := r.r.Read(p)
	if n > 0 {
		r.w.Reset(0)
	}
	return n, err
}

// StreamRequest is one provider POST, resent on transient failures.
type StreamRequest struct {
	Client   *http.Client // nil uses NewHTTPClient
	Provider string       // names the provider in errors
	URL      string
	Header   http.Header
	Body     []byte
	// MaxRetries follows StreamOptions: 0 means DefaultMaxRetries, negative disables retries.
	MaxRetries    int
	MaxRetryDelay time.Duration
	Watchdog      *IdleWatchdog // restarted for every attempt; may be nil
	// Recover may return a corrected body for a rejected request, which is then sent once more.
	Recover func(status int, response []byte) []byte
}

// Do sends the request and returns the first 2xx response. Any other outcome is an error
// formatted by FormatHTTPError.
func (sr StreamRequest) Do(ctx context.Context) (*http.Response, error) {
	client := sr.Client
	if client == nil {
		client = NewHTTPClient()
	}
	maxRetries := sr.MaxRetries
	if maxRetries == 0 {
		maxRetries = DefaultMaxRetries
	}
	maxDelay := sr.MaxRetryDelay
	if maxDelay <= 0 {
		maxDelay = 60 * time.Second
	}
	for attempt := 0; ; attempt++ {
		if ctx.Err() != nil {
			return nil, errRequestAborted
		}
		sr.Watchdog.Reset(0)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, sr.URL, bytes.NewReader(sr.Body))
		if err != nil {
			return nil, err
		}
		req.Header = sr.Header.Clone()

		var failure error
		var wait time.Duration
		retry := true
		resp, err := DoWithKeys(client, req)
		if err != nil {
			if ctx.Err() != nil {
				return nil, errRequestAborted
			}
			failure = fmt.Errorf("%s network error: %w", sr.Provider, err)
		} else {
			if resp.StatusCode >= 200 && resp.StatusCode < 300 {
				return resp, nil
			}
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
			resp.Body.Close()
			if sr.Recover != nil {
				if fixed := sr.Recover(resp.StatusCode, body); fixed != nil {
					sr.Body, sr.Recover = fixed, nil
					continue
				}
			}
			failure = errors.New(FormatHTTPError(sr.Provider, resp.StatusCode, body))
			wait = parseRetryAfterHeaders(resp.Header)
			transient := resp.StatusCode == 408 || resp.StatusCode == 429 || (resp.StatusCode >= 500 && resp.StatusCode != 501)
			retry = transient && !IsTerminalQuotaError(string(body)) && wait <= maxDelay
		}
		if !retry || attempt >= maxRetries {
			return nil, failure
		}
		if wait <= 0 {
			wait = min(500*time.Millisecond*time.Duration(1<<min(attempt, 5)), maxDelay)
		}
		sr.Watchdog.Reset(wait)
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, errRequestAborted
		case <-timer.C:
		}
	}
}

// IsTerminalQuotaError reports whether an error body describes an exhausted plan or quota,
// which waiting a few seconds cannot fix.
func IsTerminalQuotaError(body string) bool {
	low := strings.ToLower(body)
	for _, kw := range []string{
		"gousagelimiterror",
		"freeusagelimiterror",
		"monthly usage limit reached",
		"insufficient_quota",
		"out of budget",
		"subscription_sharing_usage_limit_exceeded",
		"usage_limit_reached",
		"usage_limit_exceeded",
		"usage_not_included",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

// ErrorCodeString renders a JSON error code that may be a string or a number.
func ErrorCodeString(v any) string {
	switch c := v.(type) {
	case string:
		return c
	case float64:
		return strconv.FormatFloat(c, 'f', -1, 64)
	case json.Number:
		return c.String()
	default:
		return ""
	}
}

// ParseErrorObject extracts the message and qualifier (code, else type or status) from a decoded
// "error" value, which may be a string or an object.
func ParseErrorObject(v any) (message, qualifier string) {
	switch e := v.(type) {
	case string:
		return e, ""
	case map[string]any:
		message, _ = e["message"].(string)
		for _, k := range []string{"code", "type", "status"} {
			if qualifier = ErrorCodeString(e[k]); qualifier != "" {
				break
			}
		}
		if message == "" {
			// Some gateways nest the upstream error once more.
			if inner, ok := e["error"]; ok {
				return ParseErrorObject(inner)
			}
		}
	}
	return message, qualifier
}

// FormatHTTPError renders a failed response as "<provider> API error (<status>)[ [code]]: message".
func FormatHTTPError(provider string, status int, body []byte) string {
	prefix := fmt.Sprintf("%s API error (%d)", provider, status)
	trimmed := strings.TrimSpace(string(body))
	if trimmed == "" {
		return prefix + ": (no body)"
	}
	var parsed struct {
		Error   any    `json:"error"`
		Message string `json:"message"`
	}
	// Google wraps errors from streaming endpoints in an array.
	raw := []byte(trimmed)
	var list []json.RawMessage
	if json.Unmarshal(raw, &list) == nil && len(list) > 0 {
		raw = list[0]
	}
	if json.Unmarshal(raw, &parsed) == nil {
		msg, qual := ParseErrorObject(parsed.Error)
		if msg == "" {
			msg = parsed.Message
		}
		if msg != "" {
			if qual != "" && qual != strconv.Itoa(status) && !strings.Contains(msg, qual) {
				return prefix + " [" + qual + "]: " + msg
			}
			return prefix + ": " + msg
		}
	}
	return prefix + ": " + trimmed
}

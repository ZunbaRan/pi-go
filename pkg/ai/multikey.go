package ai

// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"io"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"time"
)

// multiKeyHeaders are the auth headers that may carry a key list, in lookup order.
var multiKeyHeaders = []string{"Authorization", "X-Api-Key", "X-Goog-Api-Key", "Api-Key"}

const (
	multiKeyHitTTL   = 7 * 24 * time.Hour
	multiKeyStateCap = 2000

	// Cooldowns used when the server does not say how long to wait.
	keyRateLimitCooldown = 30 * time.Second
	keyRejectedCooldown  = 5 * time.Minute
	keyMaxCooldown       = time.Hour
)

// SplitAPIKeys splits a key field holding several keys separated by commas or new lines,
// dropping blanks and repeats.
func SplitAPIKeys(v string) []string {
	var out []string
	seen := make(map[string]bool)
	for _, part := range strings.FieldsFunc(v, func(r rune) bool { return r == ',' || r == '\n' || r == '\r' }) {
		if k := strings.TrimSpace(part); k != "" && !seen[k] {
			seen[k] = true
			out = append(out, k)
		}
	}
	return out
}

// PrimaryAPIKey returns the first key of a key field.
func PrimaryAPIKey(v string) string {
	if keys := SplitAPIKeys(v); len(keys) > 0 {
		return keys[0]
	}
	return v
}

var bearerPrefix = regexp.MustCompile(`(?i)^\s*Bearer\s+`)

type multiKeySlot struct {
	header, prefix string
	keys           []string
}

func findMultiKeySlot(h http.Header) *multiKeySlot {
	for _, name := range multiKeyHeaders {
		v := strings.Join(h.Values(name), ",")
		if !strings.ContainsAny(v, ",\n\r") {
			continue
		}
		prefix := ""
		if name == "Authorization" {
			// Other schemes (e.g. Digest) legitimately contain commas.
			if prefix = bearerPrefix.FindString(v); prefix == "" {
				continue
			}
		}
		if keys := SplitAPIKeys(v[len(prefix):]); len(keys) > 0 {
			return &multiKeySlot{header: name, prefix: prefix, keys: keys}
		}
	}
	return nil
}

// keyProblem matches an error body saying the key, not the request, is at fault.
var keyProblem = regexp.MustCompile(`(?i)no available channel|无可用渠道|没有可用|model[^.\n]{0,40}not (supported|found|available|allowed|exist)|not (allowed|authori[sz]ed|permitted) to (use|access)|does not have access|no access to|access to (this |the )?model|invalid[^.\n]{0,20}(api[ _-]?key|token)|incorrect api key|unauthori[sz]ed|permission denied|insufficient[^.\n]{0,20}(quota|balance|credit)|quota exceeded|exceeded your current quota|rate limit|usage_limit_reached|额度|余额不足|无权|令牌|分组`)

// keyDoesNotFit reports whether another key might succeed where this response failed. The
// body, if read, is put back.
func keyDoesNotFit(res *http.Response) bool {
	switch s := res.StatusCode; {
	case s == 401 || s == 402 || s == 403 || s == 429:
		return true
	case s < 400 || s == 408:
		return false
	}
	head, err := io.ReadAll(io.LimitReader(res.Body, 16<<10))
	res.Body = struct {
		io.Reader
		io.Closer
	}{io.MultiReader(bytes.NewReader(head), res.Body), res.Body}
	return err == nil && keyProblem.Match(head)
}

func keyCooldown(res *http.Response) time.Duration {
	d := parseRetryAfterHeaders(res.Header)
	if d <= 0 {
		if res.StatusCode == 401 || res.StatusCode == 402 || res.StatusCode == 403 {
			d = keyRejectedCooldown
		} else {
			d = keyRateLimitCooldown
		}
	}
	return min(d, keyMaxCooldown)
}

type keyDigest = [sha256.Size]byte

type keyHit struct {
	key keyDigest
	at  time.Time
}

// multiKeyState remembers, by digest only, which key last worked and which are cooling down.
type multiKeyState struct {
	mu       sync.Mutex
	now      func() time.Time
	hits     map[keyDigest]keyHit
	cooldown map[keyDigest]time.Time
}

var multiKeys = &multiKeyState{now: time.Now}

func digest(parts ...string) keyDigest {
	return sha256.Sum256([]byte(strings.Join(parts, "\x00")))
}

// pruneOldest keeps a map bounded by dropping its oldest entry.
func pruneOldest[V any](m map[keyDigest]V, at func(V) time.Time) {
	if len(m) <= multiKeyStateCap {
		return
	}
	var oldest keyDigest
	var when time.Time
	first := true
	for k, v := range m {
		if t := at(v); first || t.Before(when) {
			oldest, when, first = k, t, false
		}
	}
	delete(m, oldest)
}

// order returns the keys to try: the last one that worked, then the rest as written, leaving
// out keys that are cooling down. If all are, it returns only the one available soonest.
func (s *multiKeyState) order(keys []string, scope string) []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	var sticky keyDigest
	id := digest(strings.Join(keys, "\n"), scope)
	if hit, ok := s.hits[id]; ok {
		if now.Sub(hit.at) > multiKeyHitTTL {
			delete(s.hits, id)
		} else {
			sticky = hit.key
		}
	}
	var out []string
	soonest, soonestAt := "", time.Time{}
	for _, k := range keys {
		d := digest(k, scope)
		if until, ok := s.cooldown[d]; ok {
			if now.Before(until) {
				if soonest == "" || until.Before(soonestAt) {
					soonest, soonestAt = k, until
				}
				continue
			}
			delete(s.cooldown, d)
		}
		if d == sticky {
			out = append([]string{k}, out...)
		} else {
			out = append(out, k)
		}
	}
	if len(out) == 0 {
		return []string{soonest}
	}
	return out
}

func (s *multiKeyState) succeeded(keys []string, key, scope string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.hits == nil {
		s.hits = make(map[keyDigest]keyHit)
	}
	d := digest(key, scope)
	s.hits[digest(strings.Join(keys, "\n"), scope)] = keyHit{key: d, at: s.now()}
	delete(s.cooldown, d)
	pruneOldest(s.hits, func(h keyHit) time.Time { return h.at })
}

func (s *multiKeyState) failed(key, scope string, wait time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cooldown == nil {
		s.cooldown = make(map[keyDigest]time.Time)
	}
	s.cooldown[digest(key, scope)] = s.now().Add(wait)
	pruneOldest(s.cooldown, func(t time.Time) time.Time { return t })
}

func requestModel(body []byte) string {
	if !bytes.Contains(body, []byte(`"model"`)) {
		return ""
	}
	var v struct {
		Model string `json:"model"`
	}
	_ = json.Unmarshal(body, &v)
	return v.Model
}

// DoWithKeys is client.Do for a request whose auth header may hold several keys. It sends one
// key at a time, starting with the last that worked for this host and model, and moves on only
// when the response says the key is at fault. The last response stands.
func DoWithKeys(client *http.Client, req *http.Request) (*http.Response, error) {
	slot := findMultiKeySlot(req.Header)
	if slot == nil {
		return client.Do(req)
	}
	var body []byte
	if req.Body != nil && req.Body != http.NoBody {
		var err error
		body, err = io.ReadAll(req.Body)
		req.Body.Close()
		if err != nil {
			return nil, err
		}
	}
	scope := req.URL.Host + "|" + requestModel(body)
	if body == nil || strings.HasSuffix(scope, "|") {
		scope += req.URL.Path
	}
	order := multiKeys.order(slot.keys, scope)
	for n, key := range order {
		one := req.Clone(req.Context())
		one.Header.Set(slot.header, slot.prefix+key)
		if body != nil {
			one.Body = io.NopCloser(bytes.NewReader(body))
			one.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(body)), nil }
			one.ContentLength = int64(len(body))
		}
		res, err := client.Do(one)
		if err != nil {
			return nil, err
		}
		if res.StatusCode >= 200 && res.StatusCode <= 299 {
			if len(slot.keys) > 1 {
				multiKeys.succeeded(slot.keys, key, scope)
			}
			return res, nil
		}
		if len(slot.keys) == 1 || !keyDoesNotFit(res) {
			return res, nil
		}
		multiKeys.failed(key, scope, keyCooldown(res))
		if n == len(order)-1 {
			return res, nil
		}
		_, _ = io.Copy(io.Discard, io.LimitReader(res.Body, 64<<10)) // let the connection be reused
		res.Body.Close()
	}
	panic("unreachable: order is never empty")
}

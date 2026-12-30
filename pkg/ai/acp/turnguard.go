// Stop means stop: the guard around one ACP `session/prompt`.
//
// Adapted from Alma (server-go/internal/acpsession/turnguard.go, itself a
// port of acp-turn-guard.ts). Copyright (c) 2025-2026 yetone. Licensed under
// the MIT License.
//
// An aborted turn sends ACP `session/cancel` for its prompt in flight; the
// prompt is still waited for, because only its response proves the agent has
// stopped writing. An agent that has not ended the cancelled prompt within a
// grace window is reported through OnCancelIgnored (the owner evicts and
// kills it), so its late output can never bleed into the next turn.

package acp

import (
	"context"
	"fmt"
	"sync"
	"time"
)

// DefaultCancelGrace is how long a cancelled prompt may stay open before the
// agent is considered wedged.
const DefaultCancelGrace = 10 * time.Second

// TurnHooks are the owner's callbacks. Every hook is optional and is run
// with panics recovered.
type TurnHooks struct {
	// OnPromptStart runs as a prompt goes out.
	OnPromptStart func()
	// OnPromptSettled runs once the prompt has ended, however it ended.
	OnPromptSettled func()
	// OnCancel runs after session/cancel went out for a prompt in flight.
	OnCancel func()
	// OnCancelIgnored runs when the agent kept a cancelled prompt open past
	// the grace window.
	OnCancelIgnored func()
	// Log receives diagnostics.
	Log func(string)
}

type inflightPrompt struct {
	sessionID      string
	cancel         func(sessionID string)
	settled        bool
	cancelSent     bool
	steerCancelled bool
	// settledCh is closed when the prompt settles.
	settledCh chan struct{}
}

// TurnGuard tracks the prompt in flight on one ACP session.
type TurnGuard struct {
	mu       sync.Mutex
	hooks    TurnHooks
	grace    time.Duration
	inflight *inflightPrompt
}

// NewTurnGuard creates a guard. grace 0 means DefaultCancelGrace; a negative
// grace disables the OnCancelIgnored timer.
func NewTurnGuard(hooks TurnHooks, grace time.Duration) *TurnGuard {
	g := &TurnGuard{}
	g.SetHooks(hooks, grace)
	return g
}

// SetHooks replaces the hooks and the grace window.
func (g *TurnGuard) SetHooks(hooks TurnHooks, grace time.Duration) {
	if grace == 0 {
		grace = DefaultCancelGrace
	}
	g.mu.Lock()
	g.hooks, g.grace = hooks, grace
	g.mu.Unlock()
}

// Grace returns the cancel grace window (<= 0 when disabled).
func (g *TurnGuard) Grace() time.Duration {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.grace
}

// HasInflight reports whether a prompt is in flight.
func (g *TurnGuard) HasInflight() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.inflight != nil && !g.inflight.settled
}

func safeHook(f func()) {
	if f == nil {
		return
	}
	defer func() { _ = recover() }()
	f()
}

// Cancel sends session/cancel for the prompt in flight and arms the grace
// timer. It returns false when nothing was in flight. The cancel callback is
// expected not to block (the driver queues it out of band); the prompt itself
// keeps running until the agent ends it or the owner kills the agent.
func (g *TurnGuard) Cancel() bool {
	g.mu.Lock()
	in := g.inflight
	hooks, grace := g.hooks, g.grace
	if in == nil || in.settled {
		g.mu.Unlock()
		return false
	}
	already := in.cancelSent
	in.cancelSent = true
	g.mu.Unlock()
	if already {
		return true
	}
	if in.sessionID != "" && in.cancel != nil {
		if hooks.Log != nil {
			safeHook(func() { hooks.Log("[ACP] Abort -> session/cancel " + in.sessionID) })
		}
		safeHook(func() { in.cancel(in.sessionID) })
	}
	safeHook(hooks.OnCancel)
	if grace > 0 {
		go func() {
			timer := time.NewTimer(grace)
			defer timer.Stop()
			select {
			case <-in.settledCh:
				return
			case <-timer.C:
			}
			g.mu.Lock()
			settled := in.settled
			g.mu.Unlock()
			if settled {
				return
			}
			if hooks.Log != nil {
				safeHook(func() {
					hooks.Log(fmt.Sprintf("[ACP] Agent did not end the cancelled prompt within %dms", grace.Milliseconds()))
				})
			}
			safeHook(hooks.OnCancelIgnored)
		}()
	}
	return true
}

// SoftCancel sends session/cancel once for the prompt in flight without
// firing OnCancel or arming OnCancelIgnored: a cooperative agent interrupts
// its run, one that ignores cancel finishes normally instead of being killed.
func (g *TurnGuard) SoftCancel() bool {
	g.mu.Lock()
	in := g.inflight
	hooks := g.hooks
	if in == nil || in.settled || in.steerCancelled || in.cancelSent || in.sessionID == "" || in.cancel == nil {
		g.mu.Unlock()
		return false
	}
	in.steerCancelled = true
	g.mu.Unlock()
	if hooks.Log != nil {
		safeHook(func() { hooks.Log("[ACP] Steer -> session/cancel " + in.sessionID) })
	}
	safeHook(func() { in.cancel(in.sessionID) })
	return true
}

// Prompt runs one session/prompt under the guard. When ctx ends while the
// prompt is in flight, cancel(sessionID) is called (once) and the grace timer
// starts; an abort after the prompt settled cancels nothing.
//
// prompt must return only once the agent has ended the turn (or the
// connection is gone), whatever ctx does: Prompt keeps waiting for it after a
// cancel, so the caller learns when the agent has really stopped.
func (g *TurnGuard) Prompt(ctx context.Context, sessionID string, cancel func(sessionID string), prompt func() (any, error)) (any, error) {
	entry := &inflightPrompt{sessionID: sessionID, cancel: cancel, settledCh: make(chan struct{})}
	g.mu.Lock()
	hooks := g.hooks
	g.inflight = entry
	g.mu.Unlock()

	watchDone := make(chan struct{})
	stopWatch := make(chan struct{})
	go func() {
		defer close(watchDone)
		select {
		case <-ctx.Done():
			g.mu.Lock()
			mine := g.inflight == entry && !entry.settled
			g.mu.Unlock()
			if mine {
				g.Cancel()
			}
		case <-stopWatch:
		}
	}()

	safeHook(hooks.OnPromptStart)
	res, err := runGuardedPrompt(prompt)

	g.mu.Lock()
	entry.settled = true
	close(entry.settledCh)
	if g.inflight == entry {
		g.inflight = nil
	}
	settledHook := g.hooks.OnPromptSettled
	g.mu.Unlock()
	close(stopWatch)
	<-watchDone
	safeHook(settledHook)
	return res, err
}

func runGuardedPrompt(prompt func() (any, error)) (res any, err error) {
	defer func() {
		if r := recover(); r != nil {
			res = nil
			err = fmt.Errorf("ACP prompt panicked: %v", r)
		}
	}()
	return prompt()
}

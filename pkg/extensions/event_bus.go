// Package extensions implements Pi's extension API, lifecycle runner, tool wrapper,
// UI request bridge, and shared event bus (matching @earendil-works/pi-coding-agent/core/extensions v1.7.0).
package extensions

import "sync"

type busEntry struct {
	id uint64
	fn func(data any)
}

// EventBus provides inter-extension pub/sub messaging (pi.Events()).
type EventBus struct {
	mu       sync.RWMutex
	nextID   uint64
	channels map[string][]busEntry
}

// NewEventBus creates a new shared EventBus.
func NewEventBus() *EventBus {
	return &EventBus{
		channels: make(map[string][]busEntry),
	}
}

// On subscribes fn to channel and returns an unsubscribe closure.
func (b *EventBus) On(channel string, fn func(data any)) func() {
	if b == nil || fn == nil {
		return func() {}
	}
	b.mu.Lock()
	b.nextID++
	id := b.nextID
	b.channels[channel] = append(b.channels[channel], busEntry{id: id, fn: fn})
	b.mu.Unlock()

	return func() {
		b.mu.Lock()
		defer b.mu.Unlock()
		subs := b.channels[channel]
		for i, s := range subs {
			if s.id == id {
				b.channels[channel] = append(subs[:i], subs[i+1:]...)
				if len(b.channels[channel]) == 0 {
					delete(b.channels, channel)
				}
				return
			}
		}
	}
}

// Emit delivers data synchronously to all current subscribers of channel.
func (b *EventBus) Emit(channel string, data any) {
	if b == nil {
		return
	}
	b.mu.RLock()
	subs := append([]busEntry(nil), b.channels[channel]...)
	b.mu.RUnlock()
	for _, s := range subs {
		s.fn(data)
	}
}

// Clear removes all subscriptions from the bus.
func (b *EventBus) Clear() {
	if b == nil {
		return
	}
	b.mu.Lock()
	b.channels = make(map[string][]busEntry)
	b.mu.Unlock()
}

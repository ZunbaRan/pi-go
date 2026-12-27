package ai

import "testing"

func TestIsRetryableError(t *testing.T) {
	for _, c := range []struct {
		msg  string
		want bool
	}{
		{"openai API error (503): try later, request id req_401402403", true},
		{"openai API error (429): slow down (request 7d401b)", true},
		{"openai API error (401): bad key", false},
		{"openai API error (402): pay", false},
		{"openai API error (403): forbidden after timeout", false},
		{"openai API error (429) [usage_limit_reached]: The usage limit has been reached", false},
		{"You have hit your ChatGPT usage limit. Too many requests", false},
		{"openai API error (429) [insufficient_quota]: rate limit", false},
		{"anthropic API error [overloaded_error]: Overloaded", true},
		{"HTTP 403 while the server error page loaded", false},
		{"network error: connection reset", true},
	} {
		if got := IsRetryableError(Message{StopReason: StopError, ErrorMessage: c.msg}, 0); got != c.want {
			t.Errorf("IsRetryableError(%q) = %v, want %v", c.msg, got, c.want)
		}
	}
}

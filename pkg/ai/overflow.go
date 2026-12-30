package ai

import (
	"regexp"
	"strconv"
	"strings"
)

var overflowPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)prompt (?:is )?too long`),
	regexp.MustCompile(`(?i)prompt exceeds max length`),
	regexp.MustCompile(`(?i)(?:^|[^a-z0-9_])request_too_large(?:$|[^a-z0-9_])`),
	regexp.MustCompile(`(?i)decoded body exceeds \d+ bytes`),
	regexp.MustCompile(`(?i)input is too long for requested model`),
	regexp.MustCompile(`(?i)exceeds the context window`),
	regexp.MustCompile(`(?i)exceeds (?:the )?(?:model'?s )?maximum context length`),
	regexp.MustCompile(`(?i)context window exceeded`),
	regexp.MustCompile(`(?i)input token count.*exceeds the maximum`),
	regexp.MustCompile(`(?i)maximum prompt length is \d+`),
	regexp.MustCompile(`(?i)reduce the length of the messages`),
	regexp.MustCompile(`(?i)maximum context length is \d+ tokens`),
	regexp.MustCompile(`(?i)exceeds (?:the )?maximum allowed input length of [\d,]+ tokens?`),
	regexp.MustCompile(`(?i)input \(\d+ tokens\) is longer than the model'?s context length`),
	regexp.MustCompile(`(?i)exceeds the limit of \d+`),
	regexp.MustCompile(`(?i)exceeds the available context size`),
	regexp.MustCompile(`(?i)greater than the context length`),
	regexp.MustCompile(`(?i)context window exceeds limit`),
	regexp.MustCompile(`(?i)exceeded model token limit`),
	regexp.MustCompile(`(?i)too large for model with \d+ maximum context length`),
	regexp.MustCompile(`(?i)prompt has [\d,]+ tokens?, but the configured context size is [\d,]+ tokens?`),
	regexp.MustCompile(`(?i)model_context_window_exceeded`),
	regexp.MustCompile(`(?i)prompt too long; exceeded (?:max )?context length`),
	regexp.MustCompile(`(?i)range of input length should be`),
	regexp.MustCompile(`(?i)context[_ ]length[_ ]exceeded`),
	regexp.MustCompile(`(?i)too many tokens`),
	regexp.MustCompile(`(?i)token limit exceeded`),
	regexp.MustCompile(`(?i)^(?:[\w -]+ API error \(413\):|413(?:\s|:|$))`),
}

var nonOverflowPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)^(?:Throttling error|Service unavailable):`),
	regexp.MustCompile(`(?i)rate limit`),
	regexp.MustCompile(`(?i)too many requests`),
}

// IsContextOverflow reports whether an AssistantMessage indicates context window overflow
// (matching pi-ai v1.9.0 isContextOverflow).
func IsContextOverflow(msg Message, contextWindow int) bool {
	if msg.StopReason == StopError && msg.ErrorMessage != "" {
		isNonOverflow := false
		for _, p := range nonOverflowPatterns {
			if p.MatchString(msg.ErrorMessage) {
				isNonOverflow = true
				break
			}
		}
		if !isNonOverflow {
			for _, p := range overflowPatterns {
				if p.MatchString(msg.ErrorMessage) {
					return true
				}
			}
		}
	}
	if contextWindow > 0 && msg.Usage != nil {
		inputTokens := msg.Usage.Input + msg.Usage.CacheRead
		if msg.StopReason == StopComplete && inputTokens > contextWindow {
			return true
		}
		if msg.StopReason == StopLength && msg.Usage.Output == 0 && float64(inputTokens) >= float64(contextWindow)*0.99 {
			return true
		}
	}
	return false
}

var nonRetryableLimitPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)GoUsageLimitError`),
	regexp.MustCompile(`(?i)FreeUsageLimitError`),
	regexp.MustCompile(`(?i)Monthly usage limit reached`),
	regexp.MustCompile(`(?i)available balance`),
	regexp.MustCompile(`(?i)insufficient_quota`),
	regexp.MustCompile(`(?i)out of budget`),
	regexp.MustCompile(`(?i)quota exceeded`),
	regexp.MustCompile(`(?i)billing`),
	regexp.MustCompile(`(?i)subscription_sharing_usage_limit_exceeded`),
	regexp.MustCompile(`(?i)subscription_sharing_workplace_individual_usage_limit_exceeded`),
	regexp.MustCompile(`(?i)"code"\s*:\s*"?1308(?:[^0-9]|$)`),
	regexp.MustCompile(`(?i)reached (?:your monthly|today's) .*?(?:allowance|limit)`),
	regexp.MustCompile(`(?i)Monthly Google AI Ultra allowance reached`),
	regexp.MustCompile(`(?i)is not available on the Google AI Ultra plan`),
	regexp.MustCompile(`\[1308\]`),
	regexp.MustCompile(`(?i)usage_limit_(?:reached|exceeded)|usage_not_included`),
	regexp.MustCompile(`(?i)(?:hit|reached) your (?:chatgpt |plan |plan's )?usage limit`),
}

var retryablePatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)(?:^|[^a-z0-9])(?:408|429|500|502|503|504|520|522|524|525|529)(?:$|[^a-z0-9])`),
	regexp.MustCompile(`(?i)rate[_ -]?limit`),
	regexp.MustCompile(`(?i)too many requests`),
	regexp.MustCompile(`(?i)^throttling error:`),
	regexp.MustCompile(`(?i)rate increased too quickly`),
	regexp.MustCompile(`(?i)overloaded`),
	regexp.MustCompile(`(?i)server_busy|servers are currently busy|currently experiencing high demand|model is at capacity|admission ceiling`),
	regexp.MustCompile(`(?i)temporarily.?unavailable`),
	regexp.MustCompile(`(?i)service.?(?:is.?)?(?:temporarily.?)?unavailable`),
	regexp.MustCompile(`(?i)server.?error`),
	regexp.MustCompile(`(?i)internal.?error`),
	regexp.MustCompile(`(?i)provider.?returned.?(?:an.?)?error`),
	regexp.MustCompile(`(?i)"type"\s*:\s*"api_error"`),
	regexp.MustCompile(`(?i)upstream.?request.?failed|upstream_stream_read_error|unable to forward upstream|stream was interrupted|http/?2 stream failed|upstream.?sse.?stream.?failed`),
	regexp.MustCompile(`(?i)connection.?(?:reset|error|refused|lost|closed)|other side closed|broken pipe|socket hang up`),
	regexp.MustCompile(`(?i)unexpected eof`),
	regexp.MustCompile(`(?i)stream ended without finish_reason|ended without|stream ended before|stream disconnected before completion|cut short after the reply had begun|ended the response before it was complete|returned an empty response|stopped before completing the response`),
	regexp.MustCompile(`(?i)provider finish_reason: error|provider stopped with: (?:error|malformed_response)`),
	regexp.MustCompile(`(?i)timeout|timed? out`),
	regexp.MustCompile(`(?i)network.?error`),
}

// errorStatusPatterns find the HTTP status of a failed request where error messages actually
// carry it, so digits inside request IDs, token counts or model names are never mistaken for one.
var errorStatusPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)\bAPI error \((\d{3})\)`),
	regexp.MustCompile(`^\s*\(?(\d{3})\)?(?:[\s:,]|$)`),
	regexp.MustCompile(`(?i)\b(?:HTTP(?:/\d(?:\.\d)?)?|status(?:[ _]?code)?)["']?\s*[:=]?\s*\(?(\d{3})\b`),
	regexp.MustCompile(`(?i)\b(4\d\d) (?:unauthorized|payment required|forbidden)\b`),
}

// HTTPStatusFromError returns the HTTP status reported in a provider error message, or 0.
func HTTPStatusFromError(message string) int {
	for _, p := range errorStatusPatterns {
		if m := p.FindStringSubmatch(message); m != nil {
			if n, err := strconv.Atoi(m[1]); err == nil && n >= 100 && n <= 599 {
				return n
			}
		}
	}
	return 0
}

// isUnauthorizedError reports whether a request failed because its credential was rejected.
func isUnauthorizedError(message string) bool {
	if status := HTTPStatusFromError(message); status != 0 {
		return status == 401
	}
	return strings.Contains(strings.ToLower(message), "unauthorized")
}

// IsRetryableError reports whether an assistant error message is transient and eligible
// for session-level auto-retry (never retrying auth/401/402/quota/context-overflow errors).
func IsRetryableError(msg Message, contextWindow int) bool {
	if msg.StopReason != StopError || msg.ErrorMessage == "" {
		return false
	}
	if IsContextOverflow(msg, contextWindow) {
		return false
	}
	switch HTTPStatusFromError(msg.ErrorMessage) {
	case 401, 402, 403:
		return false
	}
	low := strings.ToLower(msg.ErrorMessage)
	if strings.Contains(low, "unauthorized") || strings.Contains(low, "invalid api key") ||
		strings.Contains(low, "insufficient balance") || strings.Contains(low, "authentication") {
		return false
	}
	for _, p := range nonRetryableLimitPatterns {
		if p.MatchString(msg.ErrorMessage) {
			return false
		}
	}
	for _, p := range retryablePatterns {
		if p.MatchString(msg.ErrorMessage) {
			return true
		}
	}
	return false
}

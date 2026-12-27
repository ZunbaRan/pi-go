package acp

// Test-only access to unexported pieces of the package.

// DefaultPermissionAllowForTest is the decision made when no
// PermissionHandler is configured.
func DefaultPermissionAllowForTest(mode string, hasMCP, nativeTools bool, kind string) bool {
	return defaultPermissionAllow(
		permissionPolicy{Mode: mode, HasMCP: hasMCP, NativeTools: nativeTools},
		PermissionToolCall{Kind: kind},
	)
}

var (
	IsOwnMCPToolCallForTest          = isOwnMCPToolCall
	IsMCPTransportUnsupportedForTest = isMCPTransportUnsupported
	ResolveCwdWithForTest            = resolveCwdWith
)

// ScanLoginOutputForTest feeds chunks to the login output scanner as the
// reads of the CLI's output would, and returns the URLs it surfaced.
func ScanLoginOutputForTest(chunks ...string) []string {
	var urls []string
	sc := newLoginOutputScanner(func(u string) { urls = append(urls, u) }, nil)
	for _, c := range chunks {
		sc.feed([]byte(c))
	}
	sc.flush()
	return urls
}

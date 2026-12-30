// Command pi-go is a pure-Go (CGO_ENABLED=0) CLI compatible with
// @earendil-works/pi-coding-agent v1.9.0 headless modes (`--mode rpc`,
// `--mode json`, and `-p` / `--mode text`).
package main

import (
	"bufio"
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"pi-go/pkg/ai"
	"pi-go/pkg/ai/acp"
	"pi-go/pkg/ai/oauth"
	"pi-go/pkg/rpc"
	"pi-go/pkg/runtime"
	"pi-go/pkg/tools"
)

// Version is the target upstream Pi release version.
// Can be overridden via PI_GO_COMPAT_VERSION when testing hosts that pin an older version string.
const Version = "1.9.2"

type cliArgs struct {
	help                bool
	version             bool
	listModels          bool
	listModelsPattern   string
	loginProvider       string
	logoutProvider      string
	authStatus          bool
	mode                string // "", "text", "json", "rpc"
	printMode           bool
	continueRecent      bool
	resume              bool
	provider            string
	model               string
	apiKey              string
	thinking            string
	systemPrompt        string
	hasSystemPrompt     bool
	appendSystemPrompts []string
	sessionName         string
	noSession           bool
	sessionFile         string
	sessionID           string
	forkFrom            string
	sessionDir          string
	agentDir            string
	noTools             bool
	noBuiltinTools      bool
	tools               []string
	excludeTools        []string
	noMCP               bool
	noContextFiles      bool
	noExtensions        bool
	noSkills            bool
	skillPaths          []string
	noPromptTemplates   bool
	promptPaths         []string
	fileArgs            []string
	messages            []string
}

func parseCLIArgs(args []string) (cliArgs, error) {
	var out cliArgs
	splitCSV := func(s string) []string {
		var items []string
		for _, part := range strings.Split(s, ",") {
			if t := strings.TrimSpace(part); t != "" {
				items = append(items, t)
			}
		}
		return items
	}

	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "--":
			for _, pos := range args[i+1:] {
				if strings.HasPrefix(pos, "@") {
					out.fileArgs = append(out.fileArgs, pos[1:])
				} else {
					out.messages = append(out.messages, pos)
				}
			}
			return out, nil

		case arg == "--help" || arg == "-h":
			out.help = true
		case arg == "--version" || arg == "-v":
			out.version = true

		case arg == "--mode":
			if i+1 >= len(args) {
				return out, fmt.Errorf("--mode requires text, json, or rpc")
			}
			i++
			m := args[i]
			if m != "text" && m != "json" && m != "rpc" {
				return out, fmt.Errorf("invalid mode %q (valid: text, json, rpc)", m)
			}
			out.mode = m

		case arg == "--print" || arg == "-p":
			out.printMode = true
			if i+1 < len(args) {
				next := args[i+1]
				if !strings.HasPrefix(next, "@") && (!strings.HasPrefix(next, "-") || strings.HasPrefix(next, "---")) {
					out.messages = append(out.messages, next)
					i++
				}
			}

		case arg == "--continue" || arg == "-c":
			out.continueRecent = true
		case arg == "--resume" || arg == "-r":
			out.resume = true
			out.continueRecent = true

		case arg == "--provider" && i+1 < len(args):
			i++
			out.provider = args[i]
		case arg == "--model" && i+1 < len(args):
			i++
			out.model = args[i]
		case arg == "--api-key" && i+1 < len(args):
			i++
			out.apiKey = args[i]
		case arg == "--thinking" && i+1 < len(args):
			i++
			out.thinking = args[i]

		case arg == "--system-prompt" && i+1 < len(args):
			i++
			out.systemPrompt = args[i]
			out.hasSystemPrompt = true
		case arg == "--append-system-prompt" && i+1 < len(args):
			i++
			out.appendSystemPrompts = append(out.appendSystemPrompts, args[i])

		case (arg == "--name" || arg == "-n") && i+1 < len(args):
			i++
			out.sessionName = args[i]
		case arg == "--no-session":
			out.noSession = true
		case arg == "--session" && i+1 < len(args):
			i++
			out.sessionFile = args[i]
		case arg == "--session-id" && i+1 < len(args):
			i++
			out.sessionID = args[i]
		case arg == "--fork" && i+1 < len(args):
			i++
			out.forkFrom = args[i]
		case arg == "--session-dir" && i+1 < len(args):
			i++
			out.sessionDir = args[i]
		case arg == "--agent-dir" && i+1 < len(args):
			i++
			out.agentDir = args[i]

		case arg == "--no-tools" || arg == "-nt":
			out.noTools = true
		case arg == "--no-builtin-tools" || arg == "-nbt":
			out.noBuiltinTools = true
		case (arg == "--tools" || arg == "-t") && i+1 < len(args):
			i++
			out.tools = splitCSV(args[i])
		case (arg == "--exclude-tools" || arg == "-xt") && i+1 < len(args):
			i++
			out.excludeTools = splitCSV(args[i])
		case arg == "--no-mcp":
			out.noMCP = true
		case arg == "--no-context-files" || arg == "-nc":
			out.noContextFiles = true

		case arg == "--list-models":
			out.listModels = true
			if i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") && !strings.HasPrefix(args[i+1], "@") {
				i++
				out.listModelsPattern = args[i]
			}

		case arg == "--login" && i+1 < len(args):
			i++
			out.loginProvider = strings.TrimSpace(args[i])
		case arg == "--logout" && i+1 < len(args):
			i++
			out.logoutProvider = strings.TrimSpace(args[i])
		case arg == "--auth-status":
			out.authStatus = true

		case arg == "--no-extensions" || arg == "-ne":
			out.noExtensions = true
		case arg == "--no-skills" || arg == "-ns":
			out.noSkills = true
		case arg == "--no-prompt-templates" || arg == "-np":
			out.noPromptTemplates = true
		case arg == "--skill" && i+1 < len(args):
			i++
			out.skillPaths = append(out.skillPaths, args[i])
		case arg == "--prompt-template" && i+1 < len(args):
			i++
			out.promptPaths = append(out.promptPaths, args[i])

		// Compatibility flags accepted cleanly so existing Pi host wrappers work out-of-the-box
		case arg == "--no-themes" ||
			arg == "--offline" ||
			arg == "--verbose" ||
			arg == "--approve" || arg == "-a" ||
			arg == "--no-approve" || arg == "-na":
			// Accepted no-op in headless pi-go

		case (arg == "--models" || arg == "--extension" || arg == "-e" ||
			arg == "--theme" || arg == "--use-theme" || arg == "--tui-mode") && i+1 < len(args):
			i++ // Consume value

		case strings.HasPrefix(arg, "@"):
			out.fileArgs = append(out.fileArgs, arg[1:])

		case strings.HasPrefix(arg, "--"):
			if !strings.Contains(arg, "=") && i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") && !strings.HasPrefix(args[i+1], "@") {
				i++
			}

		case strings.HasPrefix(arg, "-"):
			return out, fmt.Errorf("unknown option: %s", arg)

		default:
			out.messages = append(out.messages, arg)
		}
	}
	return out, nil
}

func printUsage() {
	fmt.Println(`pi-go - Pure-Go AI coding agent harness (compatible with Pi 1.9.0)

Usage:
  pi-go [options] [--] [@files...] [messages...]

Options:
  --mode <text|json|rpc>         Execution mode: text (default), json, or rpc
  --print, -p                    Non-interactive mode: run prompt(s) and exit
  --provider <name>              Model provider (default: deepseek)
  --model <id>                   Model ID (supports provider/id and :thinking suffix)
  --api-key <key>                API key override
  --thinking <level>             Thinking level: off, minimal, low, medium, high, xhigh, max
  --system-prompt <text|file>    Override system prompt
  --append-system-prompt <text>  Append to system prompt (repeatable)
  --agent-dir <dir>              Agent config dir (models.json, mcp.json, SYSTEM.md)
  --session-dir <dir>            Session storage directory
  --session <path|id>            Open existing session file or ID
  --session-id <id>              Open or create session with explicit ID
  --continue, -c                 Continue most recent session for cwd
  --fork <path|id>               Fork from an existing session
  --no-session                   Ephemeral in-memory session
  --tools, -t <list>             Comma-separated tool allowlist
  --exclude-tools, -xt <list>    Comma-separated tool denylist
  --no-builtin-tools, -nbt       Disable built-in coding tools (keep MCP/custom)
  --no-tools, -nt                Disable all tools
  --no-mcp                       Disable MCP servers
  --no-context-files, -nc        Skip loading AGENTS.md / CLAUDE.md
  --login <provider>             Official OAuth / ACP login (openai, openai-codex, openai-codex-device, antigravity)
  --logout <provider>            Remove stored auth or sign out (openai, openai-codex, antigravity, or custom provider)
  --auth-status                  Show non-secret authentication status across providers
  --list-models [pattern]        List registered models and exit
  --version, -v                  Print version and exit
  --help, -h                     Show this help`)
}

func loadFileAttachments(cwd string, paths []string) (textPrefix string, images []ai.ContentBlock, err error) {
	var textParts []string
	imageMimes := map[string]string{
		".png":  "image/png",
		".jpg":  "image/jpeg",
		".jpeg": "image/jpeg",
		".gif":  "image/gif",
		".webp": "image/webp",
	}
	for _, p := range paths {
		resolved := p
		if !filepath.IsAbs(resolved) {
			resolved = filepath.Join(cwd, resolved)
		}
		data, rErr := os.ReadFile(resolved)
		if rErr != nil {
			return "", nil, fmt.Errorf("reading @%s: %w", p, rErr)
		}
		ext := strings.ToLower(filepath.Ext(resolved))
		if mime, isImg := imageMimes[ext]; isImg {
			proc := tools.ProcessImage(data, mime, true, nil)
			if proc.OK {
				images = append(images, ai.ImageBlock(proc.Data, proc.MIMEType))
				for _, h := range proc.Hints {
					textParts = append(textParts, h)
				}
			} else {
				images = append(images, ai.ImageBlock(base64.StdEncoding.EncodeToString(data), mime))
			}
		} else {
			textParts = append(textParts, fmt.Sprintf("<file name=%q>\n%s\n</file>", p, string(data)))
		}
	}
	return strings.Join(textParts, "\n\n"), images, nil
}

func readPipedStdin(hasArgs bool) string {
	stat, err := os.Stdin.Stat()
	if err != nil || (stat.Mode()&os.ModeCharDevice) != 0 {
		return ""
	}
	if !hasArgs {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(b))
	}
	// When CLI prompt/file args are already provided, avoid blocking forever if a parent
	// daemon/runner spawned pi-go with an open idle stdin pipe that never sends data or EOF.
	type firstRead struct {
		chunk []byte
		err   error
	}
	ch := make(chan firstRead, 1)
	go func() {
		buf := make([]byte, 4096)
		n, rErr := os.Stdin.Read(buf)
		ch <- firstRead{chunk: buf[:n], err: rErr}
	}()
	select {
	case fr := <-ch:
		if len(fr.chunk) == 0 {
			return ""
		}
		if fr.err != nil {
			return strings.TrimSpace(string(fr.chunk))
		}
		rest, _ := io.ReadAll(os.Stdin)
		return strings.TrimSpace(string(append(fr.chunk, rest...)))
	case <-time.After(50 * time.Millisecond):
		return ""
	}
}

func main() {
	os.Exit(run())
}

func run() int {
	parsed, err := parseCLIArgs(os.Args[1:])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if parsed.help {
		printUsage()
		return 0
	}
	if parsed.version {
		v := Version
		if compat := strings.TrimSpace(os.Getenv("PI_GO_COMPAT_VERSION")); compat != "" {
			v = compat
		}
		fmt.Println(v)
		return 0
	}

	// Note: --agent-dir overrides PI_CODING_AGENT_DIR when provided
	if parsed.agentDir != "" {
		_ = os.Setenv("PI_CODING_AGENT_DIR", parsed.agentDir)
	}

	cwd, err := os.Getwd()
	if err != nil {
		cwd = "."
	}

	if parsed.listModels {
		reg := runtime.DefaultRegistry()
		agentDir := runtime.ResolveAgentDir(parsed.agentDir, nil)
		_ = reg.LoadModelsJSON(filepath.Join(agentDir, "models.json"))
		pat := strings.ToLower(parsed.listModelsPattern)
		models := reg.AllModels()
		ai.SortModelsForList(models)
		for _, m := range models {
			full := m.Provider + "/" + m.ID
			if pat == "" ||
				strings.Contains(strings.ToLower(full), pat) ||
				strings.Contains(strings.ToLower(m.Name), pat) ||
				strings.Contains(strings.ToLower(m.Label), pat) {
				fmt.Printf("%-32s  ctx=%-7d  max=%-6d  reasoning=%v\n", full, m.ContextWindow, m.MaxTokens, m.Reasoning)
			}
		}
		return 0
	}

	ctx, stopSignals := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	defer stopSignals()

	if parsed.authStatus || parsed.loginProvider != "" || parsed.logoutProvider != "" {
		agentDir := runtime.ResolveAgentDir(parsed.agentDir, nil)
		return runAuthCommand(ctx, agentDir, parsed)
	}

	rt, err := runtime.New(ctx, runtime.Options{
		Cwd:                 cwd,
		AgentDir:            parsed.agentDir,
		SessionDir:          parsed.sessionDir,
		SessionFile:         parsed.sessionFile,
		SessionID:           parsed.sessionID,
		SessionName:         parsed.sessionName,
		ContinueRecent:      parsed.continueRecent,
		ForkFrom:            parsed.forkFrom,
		NoSession:           parsed.noSession,
		Provider:            parsed.provider,
		Model:               parsed.model,
		APIKey:              parsed.apiKey,
		ThinkingLevel:       ai.ThinkingLevel(parsed.thinking),
		SystemPrompt:        parsed.systemPrompt,
		HasSystemPromptFlag: parsed.hasSystemPrompt,
		AppendSystemPrompts: parsed.appendSystemPrompts,
		NoContextFiles:      parsed.noContextFiles,
		NoTools:             parsed.noTools,
		NoBuiltinTools:      parsed.noBuiltinTools,
		AllowedTools:        parsed.tools,
		ExcludedTools:       parsed.excludeTools,
		NoMCP:               parsed.noMCP,
		NoExtensions:        parsed.noExtensions,
		NoSkills:            parsed.noSkills,
		SkillPaths:          parsed.skillPaths,
		NoPromptTemplates:   parsed.noPromptTemplates,
		PromptPaths:         parsed.promptPaths,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer rt.Close()

	// 1. Headless RPC mode (`--mode rpc`)
	if parsed.mode == "rpc" {
		srv := rpc.NewServer(rt, os.Stdout)
		if err := srv.Serve(ctx, os.Stdin); err != nil && ctx.Err() == nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		return 0
	}

	// 2. Single-shot print / JSON modes (`-p`, `--mode json`, `--mode text`, or piped stdin)
	filePrefix, fileImages, err := loadFileAttachments(cwd, parsed.fileArgs)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}

	prompts := append([]string(nil), parsed.messages...)
	if piped := readPipedStdin(len(prompts) > 0 || len(parsed.fileArgs) > 0); piped != "" {
		prompts = append([]string{piped}, prompts...)
	}

	if len(prompts) == 0 && filePrefix == "" && len(fileImages) == 0 {
		fmt.Fprintln(os.Stderr, "No prompt provided (TUI is out of scope in pi-go; pass a prompt with -p, --mode json, or use --mode rpc).")
		return 1
	}
	if len(prompts) == 0 {
		prompts = []string{""}
	}
	if filePrefix != "" {
		if prompts[0] != "" {
			prompts[0] = filePrefix + "\n\n" + prompts[0]
		} else {
			prompts[0] = filePrefix
		}
	}

	mode := parsed.mode
	if mode == "" {
		mode = "text"
	}

	if mode == "json" {
		hdr := rt.SessionManager().Header()
		_ = rpc.WriteJSONLine(os.Stdout, hdr)
		unsub := rt.Subscribe(func(ev runtime.SessionEvent) {
			_ = rpc.WriteJSONLine(os.Stdout, ev.ToWireMap())
		})
		defer unsub()
	}

	for i, msg := range prompts {
		var imgs []ai.ContentBlock
		if i == 0 {
			imgs = fileImages
		}
		if _, err := rt.Prompt(ctx, msg, runtime.PromptOptions{Images: imgs}); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
	}

	if mode == "text" {
		msgs := rt.Agent().Messages()
		for i := len(msgs) - 1; i >= 0; i-- {
			if msgs[i].Role == ai.RoleAssistant {
				asst := msgs[i]
				if asst.StopReason == ai.StopError || asst.StopReason == ai.StopAborted {
					errMsg := asst.ErrorMessage
					if errMsg == "" {
						errMsg = fmt.Sprintf("Request %s", asst.StopReason)
					}
					fmt.Fprintln(os.Stderr, errMsg)
					return 1
				}
				for _, b := range asst.Content {
					if b.Type == ai.ContentText {
						fmt.Println(b.Text)
					}
				}
				if asst.StopReason == ai.StopLength {
					fmt.Fprintln(os.Stderr, "Response was truncated: the model reached its output token limit.")
					return 1
				}
				break
			}
		}
	}

	return 0
}

func runAuthCommand(ctx context.Context, agentDir string, parsed cliArgs) int {
	authPath := filepath.Join(agentDir, "auth.json")
	store, err := ai.LoadAuthStorage(authPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Failed to load %s: %v\n", authPath, err)
		return 1
	}

	if parsed.authStatus {
		cwd, _ := os.Getwd()
		printAuthStatus(os.Stdout, agentDir, cwd, store, nil, acp.ProbeSignIn)
		return 0
	}

	if prov := strings.ToLower(parsed.logoutProvider); prov != "" {
		if prov == acp.ProviderID || prov == "agy" {
			if err := acp.Logout(ctx, acp.AuthOptions{ProfileDir: os.Getenv("PI_ACP_PROFILE_DIR")}); err != nil {
				fmt.Fprintln(os.Stderr, err)
				return 1
			}
			fmt.Println("Signed out of Google Antigravity (`agy logout`).")
			return 0
		}
		if err := store.Delete(prov); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		fmt.Printf("Removed stored credentials for %q from %s.\n", prov, authPath)
		return 0
	}

	prov := strings.ToLower(parsed.loginProvider)
	interaction := oauth.Interaction{
		OnAuthURL: func(u, instructions string) {
			fmt.Printf("\nOpen this URL in your browser to authenticate:\n  %s\n\n%s\n", u, instructions)
		},
		OnDeviceCode: func(p oauth.DeviceCodePrompt) {
			fmt.Printf("\nOpen %s in your browser and enter code:\n\n  %s\n\nWaiting for authorization...\n", p.VerificationURI, p.UserCode)
		},
		OnProgress: func(msg string) {
			fmt.Println(msg)
		},
		PromptManualInput: func(pCtx context.Context, message, _ string) (string, error) {
			stat, sErr := os.Stdin.Stat()
			if sErr != nil || (stat.Mode()&os.ModeCharDevice) == 0 {
				<-pCtx.Done()
				return "", pCtx.Err()
			}
			return readManualInput(pCtx, os.Stdin, os.Stdout, message)
		},
	}

	switch prov {
	case "openai", "chatgpt":
		cred, lErr := oauth.LoginOpenAIChatGPT(ctx, interaction, oauth.OpenAIChatGPTOptions{AgentDir: agentDir})
		if lErr != nil {
			fmt.Fprintln(os.Stderr, lErr)
			return 1
		}
		if err := store.Set(oauth.OpenAIProviderID, cred); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		fmt.Printf("Authenticated OpenAI (Sign in with ChatGPT) and saved credentials to %s.\n", authPath)
		finalizeLoginSuccess(os.Stdout, agentDir, oauth.OpenAIProviderID)
		return 0

	case "openai-codex", "codex":
		cred, lErr := oauth.LoginOpenAICodexBrowser(ctx, interaction, oauth.OpenAICodexOptions{})
		if lErr != nil {
			fmt.Fprintln(os.Stderr, lErr)
			return 1
		}
		if err := store.Set(oauth.OpenAICodexProviderID, cred); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		fmt.Printf("Authenticated OpenAI Codex and saved credentials to %s.\n", authPath)
		finalizeLoginSuccess(os.Stdout, agentDir, oauth.OpenAICodexProviderID)
		return 0

	case "openai-codex-device", "codex-device":
		cred, lErr := oauth.LoginOpenAICodexDeviceCode(ctx, interaction, oauth.OpenAICodexOptions{})
		if lErr != nil {
			fmt.Fprintln(os.Stderr, lErr)
			return 1
		}
		if err := store.Set(oauth.OpenAICodexProviderID, cred); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		fmt.Printf("Authenticated OpenAI Codex (device code) and saved credentials to %s.\n", authPath)
		finalizeLoginSuccess(os.Stdout, agentDir, oauth.OpenAICodexProviderID)
		return 0

	case "antigravity", "agy":
		fmt.Println("Delegating Google authentication strictly to official `agy acp --login`...")
		lErr := acp.Login(ctx, acp.AuthOptions{
			ProfileDir: os.Getenv("PI_ACP_PROFILE_DIR"),
			OnAuthURL: func(u string) {
				fmt.Printf("\nComplete Google sign-in in your browser:\n  %s\n\n", u)
			},
			OnOutput: func(line string) {
				fmt.Println(line)
			},
		})
		if lErr != nil {
			fmt.Fprintln(os.Stderr, lErr)
			return 1
		}
		fmt.Println("Google Antigravity (`agy acp --login`) sign-in completed.")
		finalizeLoginSuccess(os.Stdout, agentDir, acp.ProviderID)
		return 0

	default:
		fmt.Fprintf(os.Stderr, "Unsupported --login provider %q (supported: openai, openai-codex, openai-codex-device, antigravity)\n", parsed.loginProvider)
		return 1
	}
}

func lookupAuthEnv(key string, env map[string]string) string {
	if env != nil {
		if v, ok := env[key]; ok {
			return v
		}
	}
	return os.Getenv(key)
}

func formatStoredCredentialStatus(info ai.CredentialInfo) string {
	status := string(info.Type)
	if info.Type == ai.CredentialOAuth {
		if info.Expired {
			status += " (expired, will auto-refresh)"
		} else {
			status += " (active)"
		}
	}
	return status
}

func printAuthStatus(
	w io.Writer,
	agentDir, cwd string,
	store *ai.AuthStorage,
	env map[string]string,
	probeACP func(acp.AuthOptions) acp.SignInStatus,
) {
	authPath := filepath.Join(agentDir, "auth.json")
	entries := store.List()
	storedByProvider := make(map[string]ai.CredentialInfo, len(entries))
	for _, info := range entries {
		storedByProvider[info.ProviderID] = info
	}

	reg := runtime.DefaultRegistry()
	if store != nil {
		reg.SetAuthStorage(store)
	}
	modelsPath := filepath.Join(agentDir, "models.json")
	if err := reg.LoadModelsJSON(modelsPath); err != nil {
		fmt.Fprintf(w, "Warning: failed to load %s: %v\n", modelsPath, err)
	}

	fmt.Fprintf(w, "Auth storage: %s\n", authPath)
	if len(entries) == 0 {
		fmt.Fprintln(w, "  (no credentials stored in auth.json)")
	}
	for _, info := range entries {
		fmt.Fprintf(w, "  %-20s %s\n", info.ProviderID, formatStoredCredentialStatus(info))
	}

	if probeACP == nil {
		probeACP = acp.ProbeSignIn
	}
	agyStatus := probeACP(acp.AuthOptions{
		ProfileDir: lookupAuthEnv("PI_ACP_PROFILE_DIR", env),
	})

	fmt.Fprintln(w, "Providers:")
	for _, provID := range reg.ProviderIDs() {
		var sources []string
		if info, ok := storedByProvider[provID]; ok {
			sources = append(sources, "auth.json: "+formatStoredCredentialStatus(info))
		}
		if p, ok := reg.Provider(provID); ok && p != nil {
			for _, envName := range p.EnvKeys {
				if strings.TrimSpace(lookupAuthEnv(envName, env)) != "" {
					sources = append(sources, fmt.Sprintf("env (%s)", envName))
				}
			}
			if strings.TrimSpace(p.StaticKey) != "" && strings.TrimSpace(ai.ResolveConfigValue(p.StaticKey, env)) != "" {
				sources = append(sources, "models.json (apiKey)")
			}
			if len(p.Headers) > 0 {
				sources = append(sources, "models.json (headers)")
			}
			if p.AuthHeader != nil && !*p.AuthHeader {
				sources = append(sources, "models.json (authHeader: false)")
			}
		}
		if provID == acp.ProviderID {
			switch {
			case agyStatus.SignedIn:
				hint := agyStatus.Source
				if agyStatus.AccountHint != "" {
					hint += ": " + agyStatus.AccountHint
				}
				sources = append(sources, fmt.Sprintf("official agy acp signed in (%s)", hint))
			case len(sources) == 0 && !agyStatus.BinaryFound:
				sources = append(sources, "agy binary not found on PATH")
			case len(sources) == 0:
				sources = append(sources, fmt.Sprintf("agy installed (%s), not signed in", agyStatus.BinaryPath))
			}
		}
		if len(sources) == 0 {
			fmt.Fprintf(w, "  %-20s not configured\n", provID)
		} else {
			fmt.Fprintf(w, "  %-20s %s\n", provID, strings.Join(sources, "; "))
		}
	}

	userSettings := runtime.LoadUserSettings(agentDir, cwd)
	if userSettings.DefaultProvider != "" || userSettings.DefaultModel != "" {
		if m, ok := reg.ResolveModel(userSettings.DefaultProvider, userSettings.DefaultModel); ok {
			fmt.Fprintf(w, "Effective default provider: %s (model: %s, from settings.json)\n", m.Provider, m.ID)
		} else if userSettings.DefaultProvider != "" {
			fmt.Fprintf(w, "Effective default provider: %s (from settings.json)\n", userSettings.DefaultProvider)
		} else {
			fmt.Fprintf(w, "Effective default model: %s (from settings.json)\n", userSettings.DefaultModel)
		}
		return
	}

	if m, hasAuth := runtime.ResolveAuthenticatedDefaultModel(reg, env); m.Provider != "" {
		if hasAuth {
			fmt.Fprintf(w, "Effective default provider: %s (model: %s)\n", m.Provider, m.ID)
		} else {
			fmt.Fprintf(w, "Effective default provider: %s (model: %s, unauthenticated fallback)\n", m.Provider, m.ID)
		}
	} else {
		fmt.Fprintln(w, "Effective default provider: (none)")
	}
}

func readManualInput(pCtx context.Context, in io.Reader, out io.Writer, message string) (string, error) {
	if msg := strings.TrimSpace(message); msg != "" && out != nil {
		fmt.Fprintf(out, "\n%s\n> ", msg)
	}
	type lineRes struct {
		line string
		err  error
	}
	ch := make(chan lineRes, 1)
	go func() {
		reader := bufio.NewReader(in)
		line, rErr := reader.ReadString('\n')
		trimmed := strings.TrimSpace(line)
		if rErr == io.EOF && trimmed != "" {
			rErr = nil
		}
		ch <- lineRes{line: trimmed, err: rErr}
	}()
	select {
	case <-pCtx.Done():
		return "", pCtx.Err()
	case res := <-ch:
		return res.line, res.err
	}
}

func finalizeLoginSuccess(out io.Writer, agentDir, providerID string) {
	settingsPath := filepath.Join(agentDir, "settings.json")
	updated, active, err := runtime.EnsureDefaultProvider(agentDir, providerID)
	if err != nil {
		fmt.Fprintf(out, "Warning: failed to update %s: %v\n", settingsPath, err)
		fmt.Fprintf(out, "Provider %q is now authenticated. Use --provider %s if another default is configured.\n", providerID, providerID)
		return
	}
	switch {
	case updated:
		fmt.Fprintf(out, "Active default provider: %s (saved defaultProvider to %s).\n", active, settingsPath)
	case active == providerID:
		fmt.Fprintf(out, "Active default provider: %s (already configured in %s).\n", active, settingsPath)
	default:
		fmt.Fprintf(out, "Active default provider remains %s (from %s). Use --provider %s to select %s explicitly.\n", active, settingsPath, providerID, providerID)
	}
}

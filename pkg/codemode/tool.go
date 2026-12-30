package codemode

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"time"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/session"
	"pi-go/pkg/tools"
	"pi-go/pkg/toolsearch"
)

// CallRecord tracks a nested tool call executed by a Codemode script.
type CallRecord struct {
	ID         string         `json:"id"`
	Name       string         `json:"name"`
	Args       string         `json:"args,omitempty"`
	Subject    map[string]any `json:"subject,omitempty"`
	Status     string         `json:"status"` // "running", "ok", "error", "cancelled"
	Error      string         `json:"error,omitempty"`
	DurationMs int64          `json:"durationMs,omitempty"`
}

// ToolOptions hooks Codemode into session branch store persistence, dynamic tool listing,
// pending MCP namespaces, and decision/image model APIs.
type ToolOptions struct {
	ReadStore            func() map[string]any
	WriteStore           func(writes SandboxStoreWrites)
	GetListedTools       func() []agent.Tool
	PendingNamespaces    func() []string
	WaitPendingNamespace func(ctx context.Context, namespace string) ([]agent.Tool, error)
	Registry             *ai.Registry
	GetEnv               func() map[string]string
	InlineBudget         int
}

func boundedSubject(tool agent.Tool, args map[string]any, outcome agent.ToolCallOutcome) map[string]any {
	if tool.Subject == nil {
		return nil
	}
	var sub map[string]any
	func() {
		defer func() {
			if recover() != nil {
				sub = nil
			}
		}()
		sub = tool.Subject(args, outcome)
	}()
	if len(sub) == 0 {
		return nil
	}
	b, err := json.Marshal(sub)
	if err != nil || len(b) > 1024 {
		return nil
	}
	return sub
}

func addUsage(dst *ai.Usage, src ai.Usage) {
	dst.Input += src.Input
	dst.Output += src.Output
	dst.CacheRead += src.CacheRead
	dst.CacheWrite += src.CacheWrite
	dst.TotalTokens += src.TotalTokens
	dst.Cost.Input += src.Cost.Input
	dst.Cost.Output += src.Cost.Output
	dst.Cost.CacheRead += src.Cost.CacheRead
	dst.Cost.CacheWrite += src.Cost.CacheWrite
	dst.Cost.Total += src.Cost.Total
}

// ReadStore reconstructs key->value store state from `codemode-store` custom entries along branch.
func ReadStore(branch []session.Entry) map[string]any {
	out := make(map[string]any)
	for _, e := range branch {
		if e.Type != session.EntryTypeCustom || e.CustomType != StoreEntryType || e.Data == nil {
			continue
		}
		raw, err := json.Marshal(e.Data)
		if err != nil {
			continue
		}
		var w SandboxStoreWrites
		if json.Unmarshal(raw, &w) != nil {
			continue
		}
		for _, k := range w.Delete {
			delete(out, k)
		}
		for k, v := range w.Set {
			out[k] = v
		}
	}
	return out
}

// NewTool constructs the `codemode` AgentTool backed by QuickJS-WASI.
func NewTool(opts ToolOptions) agent.Tool {
	return agent.Tool{
		Name:          ToolName,
		Label:         ToolName,
		Description:   CodemodeDescription,
		PromptSnippet: "Run JavaScript that calls other tools",
		PromptGuidelines: []string{
			"Use codemode to batch independent tool calls (Promise.allSettled), chain them, or filter large output, instead of many separate calls.",
		},
		Exposure: agent.ExposureModelOnly,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"code": map[string]any{
					"type":        "string",
					"description": "Raw JavaScript source.",
				},
			},
			"required": []any{"code"},
		},
		Execute: func(ctx context.Context, toolCallID string, params map[string]any, onUpdate agent.ToolUpdateCallback, callCtx *agent.ToolCallContext) (agent.ToolResult, error) {
			rawCode, _ := params["code"].(string)
			parsed, err := ParseSource(rawCode)
			if err != nil {
				return agent.ToolResult{}, err
			}

			started := time.Now()
			var callsMu sync.Mutex
			var calls []CallRecord
			var extraUsage ai.Usage
			var hasExtraUsage bool

			recordUsage := func(u *ai.Usage) {
				if u == nil {
					return
				}
				callsMu.Lock()
				addUsage(&extraUsage, *u)
				hasExtraUsage = true
				callsMu.Unlock()
			}

			snapshotDetails := func() map[string]any {
				callsMu.Lock()
				cp := make([]CallRecord, len(calls))
				copy(cp, calls)
				callsMu.Unlock()
				return map[string]any{"calls": cp}
			}
			publish := func() {
				if onUpdate != nil {
					onUpdate(agent.ToolResult{
						Content: []ai.ContentBlock{},
						Details: snapshotDetails(),
					})
				}
			}

			var callable []agent.Tool
			if callCtx != nil {
				for _, tl := range callCtx.Tools {
					if tl.Name != ToolName && tl.Exposure != agent.ExposureModelOnly && tl.Exposure != agent.ExposureHidden {
						callable = append(callable, tl)
					}
				}
			}

			samples := make(map[string]string, len(callable))
			sandboxTools := make([]SandboxTool, len(callable))
			for i, tl := range callable {
				toolCopy := tl
				sample := RenderToolSample(toolCopy)
				samples[toolCopy.Name] = sample
				sandboxTools[i] = SandboxTool{
					Name:        toolCopy.Name,
					JSName:      ToIdentifier(toolCopy.Name),
					Description: sample,
					Execute: func(tCtx context.Context, rawArgs any) (any, error) {
						if callCtx == nil || callCtx.ExecuteTool == nil {
							return nil, errors.New("Tool calls need a session")
						}
						argsMap, ok := rawArgs.(map[string]any)
						if !ok {
							if rawArgs == nil {
								argsMap = map[string]any{}
							} else {
								return nil, fmt.Errorf("Tool %q arguments must be an object", toolCopy.Name)
							}
						}

						argsPreview := ""
						if b, mErr := json.Marshal(argsMap); mErr == nil {
							s := string(b)
							if len(s) > 200 {
								s = s[:197] + "..."
							}
							argsPreview = s
						}

						callsMu.Lock()
						recIdx := len(calls)
						calls = append(calls, CallRecord{
							ID:     toolCallID + "/?",
							Name:   toolCopy.Name,
							Args:   argsPreview,
							Status: "running",
						})
						callsMu.Unlock()
						publish()

						callStart := time.Now()
						outcome, execErr := callCtx.ExecuteTool(tCtx, toolCopy.Name, argsMap)
						dur := time.Since(callStart).Milliseconds()
						recordUsage(outcome.Result.Usage)
						subj := boundedSubject(toolCopy, argsMap, outcome)

						callsMu.Lock()
						if outcome.ToolCall.ID != "" {
							calls[recIdx].ID = outcome.ToolCall.ID
						}
						calls[recIdx].DurationMs = dur
						calls[recIdx].Subject = subj
						if execErr != nil || outcome.IsError {
							if tCtx.Err() != nil {
								calls[recIdx].Status = "cancelled"
							} else {
								calls[recIdx].Status = "error"
							}
							errTxt := ""
							if execErr != nil {
								errTxt = execErr.Error()
							} else {
								errTxt = textOfToolResult(outcome.Result)
							}
							if len(errTxt) > 500 {
								errTxt = errTxt[:497] + "..."
							}
							calls[recIdx].Error = errTxt
						} else {
							calls[recIdx].Status = "ok"
						}
						callsMu.Unlock()
						publish()

						if execErr != nil {
							return nil, execErr
						}
						return toScriptValue(toolCopy, outcome)
					},
				}
			}

			discoveryGlobals := buildDiscoveryGlobals(callable, samples)
			if opts.Registry != nil {
				discoveryGlobals = append(discoveryGlobals, buildModelGlobals(opts.Registry, opts.GetEnv, recordUsage)...)
			}

			var pendingNS []string
			if opts.PendingNamespaces != nil {
				pendingNS = opts.PendingNamespaces()
			}

			execPending := func(pCtx context.Context, targetName string, rawArgs any) (any, error) {
				if opts.WaitPendingNamespace == nil || len(pendingNS) == 0 {
					return nil, fmt.Errorf("Tool %q not found", targetName)
				}
				normTarget := comparableToolIdent(targetName)
				matchedNS := ""
				for _, ns := range pendingNS {
					normNS := comparableToolIdent(ns)
					if normNS != "" && strings.HasPrefix(normTarget, normNS) && len(ns) > len(matchedNS) {
						matchedNS = ns
					}
				}
				if matchedNS == "" {
					return nil, fmt.Errorf("Tool %q not found", targetName)
				}
				waitCtx, cancelWait := context.WithTimeout(pCtx, 60*time.Second)
				arrived, waitErr := opts.WaitPendingNamespace(waitCtx, matchedNS)
				cancelWait()
				if waitErr != nil {
					if errors.Is(waitErr, context.DeadlineExceeded) && pCtx.Err() == nil {
						return nil, fmt.Errorf("Namespace %q is still connecting after 60s", matchedNS)
					}
					return nil, fmt.Errorf("Namespace %q failed to connect: %w", matchedNS, waitErr)
				}
				var matchedTool *agent.Tool
				for i := range arrived {
					if comparableToolIdent(arrived[i].Name) == normTarget || comparableToolIdent(ToIdentifier(arrived[i].Name)) == normTarget {
						matchedTool = &arrived[i]
						break
					}
				}
				if matchedTool == nil {
					var avail []string
					for _, t := range arrived {
						if t.Namespace != nil && comparableToolIdent(t.Namespace.Name) == comparableToolIdent(matchedNS) {
							avail = append(avail, ToIdentifier(t.Name))
						}
					}
					if len(avail) > 0 {
						return nil, fmt.Errorf("Namespace %q has no tool matching %q (available: %s)", matchedNS, targetName, strings.Join(avail, ", "))
					}
					return nil, fmt.Errorf("Namespace %q has no tool matching %q", matchedNS, targetName)
				}
				if callCtx == nil || callCtx.ExecuteTool == nil {
					return nil, errors.New("Tool calls need a session")
				}
				argsMap, ok := rawArgs.(map[string]any)
				if !ok {
					if rawArgs == nil {
						argsMap = map[string]any{}
					} else {
						return nil, fmt.Errorf("Tool %q arguments must be an object", matchedTool.Name)
					}
				}
				argsPreview := ""
				if b, mErr := json.Marshal(argsMap); mErr == nil {
					s := string(b)
					if len(s) > 200 {
						s = s[:197] + "..."
					}
					argsPreview = s
				}
				callsMu.Lock()
				recIdx := len(calls)
				calls = append(calls, CallRecord{
					ID:     toolCallID + "/?",
					Name:   matchedTool.Name,
					Args:   argsPreview,
					Status: "running",
				})
				callsMu.Unlock()
				publish()

				callStart := time.Now()
				outcome, execErr := callCtx.ExecuteTool(pCtx, matchedTool.Name, argsMap)
				dur := time.Since(callStart).Milliseconds()
				recordUsage(outcome.Result.Usage)
				subj := boundedSubject(*matchedTool, argsMap, outcome)

				callsMu.Lock()
				if outcome.ToolCall.ID != "" {
					calls[recIdx].ID = outcome.ToolCall.ID
				}
				calls[recIdx].DurationMs = dur
				calls[recIdx].Subject = subj
				if execErr != nil || outcome.IsError {
					if pCtx.Err() != nil {
						calls[recIdx].Status = "cancelled"
					} else {
						calls[recIdx].Status = "error"
					}
					errTxt := ""
					if execErr != nil {
						errTxt = execErr.Error()
					} else {
						errTxt = textOfToolResult(outcome.Result)
					}
					if len(errTxt) > 500 {
						errTxt = errTxt[:497] + "..."
					}
					calls[recIdx].Error = errTxt
				} else {
					calls[recIdx].Status = "ok"
				}
				callsMu.Unlock()
				publish()
				if execErr != nil {
					return nil, execErr
				}
				return toScriptValue(*matchedTool, outcome)
			}

			var initialStore map[string]any
			if opts.ReadStore != nil {
				initialStore = opts.ReadStore()
			}
			timeout := time.Duration(DefaultTimeoutMs) * time.Millisecond
			if parsed.Options.TimeoutMs != nil && *parsed.Options.TimeoutMs > 0 {
				timeout = time.Duration(*parsed.Options.TimeoutMs) * time.Millisecond
			}

			sbRes := RunSandbox(ctx, SandboxRunConfig{
				Code:              parsed.Code,
				Tools:             sandboxTools,
				Globals:           discoveryGlobals,
				Store:             initialStore,
				PendingNamespaces: pendingNS,
				ExecutePending:    execPending,
				Timeout:           timeout,
			})

			callsMu.Lock()
			for i := range calls {
				if calls[i].Status == "running" {
					calls[i].Status = "cancelled"
				}
			}
			finalCalls := append([]CallRecord(nil), calls...)
			callsMu.Unlock()

			scriptOutput := append([]SandboxOutputItem(nil), sbRes.Output...)
			if sbRes.OK {
				if (len(sbRes.StoreWrites.Set) > 0 || len(sbRes.StoreWrites.Delete) > 0) && opts.WriteStore != nil {
					opts.WriteStore(sbRes.StoreWrites)
				}
				if sbRes.HasValue {
					scriptOutput = append(scriptOutput, SandboxOutputItem{
						Type: "text",
						Text: formatReturnedValue(sbRes.Value),
					})
				}
			}

			blocks := formatSandboxOutput(scriptOutput)
			if !sbRes.OK && sbRes.Error != nil {
				blocks = append(blocks, ai.TextBlock("Script error:\n"+formatSandboxError(*sbRes.Error, finalCalls)))
			}

			maxTokens := DefaultMaxOutputTokens
			if parsed.Options.MaxOutputTokens != nil {
				maxTokens = *parsed.Options.MaxOutputTokens
			}
			joined := joinAdjacentTextBlocks(blocks)
			truncatedBlocks, fullPath := truncateScriptBlocks(joined, maxTokens)
			savedBlocks := joinAdjacentTextBlocks(saveImageBlocks(truncatedBlocks))

			wallSecs := fmt.Sprintf("%.1f", time.Since(started).Seconds())
			statusHdr := "Script completed"
			if !sbRes.OK {
				statusHdr = "Script failed"
			}
			header := fmt.Sprintf("%s\nWall time %s seconds\nOutput:\n", statusHdr, wallSecs)
			finalContent := joinAdjacentTextBlocks(append([]ai.ContentBlock{ai.TextBlock(header)}, savedBlocks...))

			details := map[string]any{"calls": finalCalls}
			if fullPath != "" {
				details["fullOutputPath"] = fullPath
			}

			var totalUsage *ai.Usage
			callsMu.Lock()
			if hasExtraUsage {
				uCopy := extraUsage
				totalUsage = &uCopy
			}
			callsMu.Unlock()

			return agent.ToolResult{
				Content: finalContent,
				Details: details,
				Usage:   totalUsage,
				IsError: !sbRes.OK,
			}, nil
		},
	}
}

func toScriptValue(tool agent.Tool, outcome agent.ToolCallOutcome) (any, error) {
	if len(tool.OutputSchema) > 0 && outcome.Result.StructuredContent != nil {
		return outcome.Result.StructuredContent, nil
	}
	txt := textOfToolResult(outcome.Result)
	if outcome.IsError {
		if txt == "" {
			txt = fmt.Sprintf("Tool %q failed", tool.Name)
		}
		return nil, errors.New(txt)
	}
	return txt, nil
}

func textOfToolResult(res agent.ToolResult) string {
	var parts []string
	for _, b := range res.Content {
		if b.Type == ai.ContentText {
			parts = append(parts, b.Text)
		}
	}
	return strings.Join(parts, "\n")
}

func formatReturnedValue(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	b, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprintf("%v", v)
	}
	return string(b)
}

func formatSandboxOutput(items []SandboxOutputItem) []ai.ContentBlock {
	totalText := 0
	for _, it := range items {
		if it.Type == "text" && !it.Console {
			totalText++
		}
	}
	var out []ai.ContentBlock
	var consoleLines []string
	idx := 0
	for _, it := range items {
		switch {
		case it.Type == "image":
			out = append(out, ai.ImageBlock(it.Data, it.MimeType))
		case it.Console:
			consoleLines = append(consoleLines, it.Text)
		default:
			idx++
			txt := it.Text
			if totalText > 1 {
				txt = fmt.Sprintf("==> text %d/%d <==\n%s", idx, totalText, it.Text)
			}
			out = append(out, ai.TextBlock(txt))
		}
	}
	if len(consoleLines) > 0 {
		out = append(out, ai.TextBlock("<console_output>\n"+strings.Join(consoleLines, "\n")+"\n</console_output>"))
	}
	return out
}

func joinAdjacentTextBlocks(blocks []ai.ContentBlock) []ai.ContentBlock {
	var out []ai.ContentBlock
	for _, b := range blocks {
		if b.Type == ai.ContentText && len(out) > 0 && out[len(out)-1].Type == ai.ContentText {
			prev := out[len(out)-1].Text
			sep := "\n"
			if prev == "" || strings.HasSuffix(prev, "\n") {
				sep = ""
			}
			out[len(out)-1].Text = prev + sep + b.Text
		} else {
			out = append(out, b)
		}
	}
	return out
}

func formatSandboxError(e SandboxError, calls []CallRecord) string {
	var head string
	switch e.Kind {
	case ErrorKindScript:
		if e.Stack != "" {
			head = e.Stack
		} else {
			name := e.Name
			if name == "" {
				name = "Error"
			}
			head = fmt.Sprintf("%s: %s", name, e.Message)
		}
	case ErrorKindTimeout:
		head = "Script timed out: " + e.Message
	case ErrorKindAborted:
		head = "Script aborted: " + e.Message
	default:
		head = "Script sandbox failed: " + e.Message
	}

	callSummary := "No tool calls were made."
	if len(calls) > 0 {
		parts := make([]string, len(calls))
		for i, c := range calls {
			parts[i] = fmt.Sprintf("%s (%s)", c.Name, c.Status)
		}
		callSummary = "Tool calls made before the failure (they are not undone): " + strings.Join(parts, ", ")
	}
	return head + "\n\n" + callSummary
}

func truncateScriptBlocks(blocks []ai.ContentBlock, maxTokens int) ([]ai.ContentBlock, string) {
	var texts []string
	for _, b := range blocks {
		if b.Type == ai.ContentText {
			texts = append(texts, b.Text)
		}
	}
	combined := strings.Join(texts, "\n")
	budget := maxTokens * 4
	if len(texts) == 0 || len(combined) <= budget {
		return blocks, ""
	}
	headChars := budget / 2
	tailChars := budget - headChars
	removed := len(combined) - headChars - tailChars
	head := combined[:headChars]
	tail := ""
	if tailChars > 0 {
		tail = combined[len(combined)-tailChars:]
	}
	txt := fmt.Sprintf("Warning: truncated output (original token count: %d)\nTotal output lines: %d\n\n%s…%d tokens truncated…%s",
		int(math.Ceil(float64(len(combined))/4.0)),
		strings.Count(combined, "\n")+1,
		head,
		int(math.Ceil(float64(removed)/4.0)),
		tail,
	)
	fullPath, err := tools.WriteOutputTempFile("pi-codemode", ".txt", []byte(combined))
	if err == nil {
		txt += fmt.Sprintf("\n\n[Full output: %s (read with offset/limit)]", fullPath)
	}
	out := []ai.ContentBlock{ai.TextBlock(txt)}
	for _, b := range blocks {
		if b.Type == ai.ContentImage {
			out = append(out, b)
		}
	}
	return out, fullPath
}

var imageExtByMime = map[string]string{
	"image/png":  ".png",
	"image/jpeg": ".jpg",
	"image/gif":  ".gif",
	"image/webp": ".webp",
}

func saveImageBlocks(blocks []ai.ContentBlock) []ai.ContentBlock {
	var out []ai.ContentBlock
	savedLabels := make(map[string]string)
	for _, b := range blocks {
		if b.Type != ai.ContentImage {
			out = append(out, b)
			continue
		}
		lbl, exists := savedLabels[b.Data]
		if !exists {
			raw, _ := base64.StdEncoding.DecodeString(b.Data)
			kind := fmt.Sprintf("%s, %s", b.MimeType, tools.FormatSize(len(raw)))
			ext := imageExtByMime[b.MimeType]
			if ext == "" {
				ext = ".bin"
			}
			if p, err := tools.WriteOutputTempFile("pi-codemode", ext, raw); err == nil {
				lbl = fmt.Sprintf("[Image saved to %s (%s)]", p, kind)
			} else {
				lbl = fmt.Sprintf("[Image (%s) could not be saved: %v]", kind, err)
			}
			savedLabels[b.Data] = lbl
		}
		out = append(out, ai.TextBlock(lbl), b)
	}
	return out
}

func buildDiscoveryGlobals(callable []agent.Tool, samples map[string]string) []SandboxGlobal {
	var (
		catOnce sync.Once
		cat     Catalog
	)
	getCatalog := func() Catalog {
		catOnce.Do(func() {
			cat = BuildCatalog(callable)
		})
		return cat
	}

	return []SandboxGlobal{
		{
			Name:   "api",
			Spread: true,
			Execute: func(_ context.Context, rawArgs any) (any, error) {
				arr, _ := rawArgs.([]any)
				return AnswerAPI(getCatalog(), arr), nil
			},
		},
		{
			Name:   "searchTools",
			Spread: true,
			Execute: func(_ context.Context, rawArgs any) (any, error) {
				arr, _ := rawArgs.([]any)
				if len(arr) == 0 {
					return nil, errors.New("searchTools() expects a query string")
				}
				query, ok := arr[0].(string)
				if !ok {
					return nil, errors.New("searchTools() expects a query string")
				}
				limit := toolsearch.DefaultLimit
				var within []agent.ToolNamespace
				if len(arr) >= 2 && arr[1] != nil {
					if optMap, ok := arr[1].(map[string]any); ok {
						if lVal, hasL := optMap["limit"].(float64); hasL {
							if lVal <= 0 || lVal != math.Trunc(lVal) {
								return nil, errors.New("searchTools() limit must be a positive integer")
							}
							limit = int(lVal)
						}
						if rawNS, exists := optMap["namespace"]; exists && rawNS != nil {
							nsVal, isStr := rawNS.(string)
							if !isStr {
								return nil, errors.New("searchTools() namespace must be a string")
							}
							if nsVal != "" {
								within = findNamespaces(getCatalog(), nsVal)
							}
						}
					}
				}
				found := SearchCatalog(getCatalog(), query, limit, within)
				out := make([]map[string]any, len(found))
				for i, m := range found {
					out[i] = map[string]any{
						"name":        ToIdentifier(m.Name),
						"description": samples[m.Name],
					}
				}
				return out, nil
			},
		},
		{
			Name:   "describeTool",
			Spread: true,
			Execute: func(_ context.Context, rawArgs any) (any, error) {
				arr, _ := rawArgs.([]any)
				if len(arr) == 0 {
					return nil, errors.New("describeTool() expects a tool name")
				}
				name, ok := arr[0].(string)
				if !ok {
					return nil, errors.New("describeTool() expects a tool name")
				}
				for _, tl := range callable {
					if tl.Name == name || ToIdentifier(tl.Name) == name {
						return samples[tl.Name], nil
					}
				}
				return nil, nil
			},
		},
		{
			Name:   "describeNamespace",
			Spread: true,
			Execute: func(_ context.Context, rawArgs any) (any, error) {
				arr, _ := rawArgs.([]any)
				if len(arr) == 0 {
					return nil, errors.New("describeNamespace() expects a namespace name")
				}
				name, ok := arr[0].(string)
				if !ok {
					return nil, errors.New("describeNamespace() expects a namespace name")
				}
				matched := findNamespaces(getCatalog(), name)
				if len(matched) == 0 {
					return nil, nil
				}
				foundNS := matched[0]
				var names []string
				for _, tl := range callable {
					if tl.Namespace != nil && tl.Namespace.Name == foundNS.Name {
						names = append(names, ToIdentifier(tl.Name))
					}
				}
				res := map[string]any{
					"name":  foundNS.Name,
					"tools": names,
				}
				if foundNS.Description != "" {
					res["description"] = foundNS.Description
				}
				if foundNS.Instructions != "" {
					res["instructions"] = foundNS.Instructions
				}
				return res, nil
			},
		},
	}
}

func comparableToolIdent(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'A' && c <= 'Z':
			b.WriteByte(c + ('a' - 'A'))
		case (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'):
			b.WriteByte(c)
		}
	}
	return b.String()
}

func buildModelGlobals(reg *ai.Registry, getEnv func() map[string]string, onUsage func(*ai.Usage)) []SandboxGlobal {
	envSnap := func() map[string]string {
		if getEnv != nil {
			return getEnv()
		}
		return nil
	}
	resolveModelArg := func(kind ai.ModelType, raw any) (ai.Model, error) {
		switch v := raw.(type) {
		case map[string]any:
			prov, _ := v["provider"].(string)
			id, _ := v["id"].(string)
			if m, ok := reg.ResolveModelOfType(kind, prov, id); ok {
				return m, nil
			}
			return ai.Model{}, fmt.Errorf("%s model %s/%s not found", kind, prov, id)
		case string:
			if parts := strings.SplitN(v, "/", 2); len(parts) == 2 {
				if m, ok := reg.ResolveModelOfType(kind, parts[0], parts[1]); ok {
					return m, nil
				}
			}
			if m, ok := reg.ResolveModelOfType(kind, "", v); ok {
				return m, nil
			}
			return ai.Model{}, fmt.Errorf("%s model %q not found", kind, v)
		default:
			return ai.Model{}, fmt.Errorf("expected a %s model object or \"provider/id\" string", kind)
		}
	}

	return []SandboxGlobal{
		{
			Name:   "models.getAvailableOfType",
			Spread: true,
			Execute: func(_ context.Context, rawArgs any) (any, error) {
				arr, _ := rawArgs.([]any)
				if len(arr) == 0 {
					return nil, errors.New("models.getAvailableOfType(type) expects \"chat\", \"classifier\", or \"image\"")
				}
				kindStr, _ := arr[0].(string)
				return reg.AvailableModelsOfType(ai.ModelType(kindStr), envSnap()), nil
			},
		},
		{
			Name:   "models.getModelOfType",
			Spread: true,
			Execute: func(_ context.Context, rawArgs any) (any, error) {
				arr, _ := rawArgs.([]any)
				if len(arr) < 3 {
					return nil, errors.New("models.getModelOfType(type, provider, id) expects 3 arguments")
				}
				kindStr, _ := arr[0].(string)
				prov, _ := arr[1].(string)
				id, _ := arr[2].(string)
				if m, ok := reg.ResolveModelOfType(ai.ModelType(kindStr), prov, id); ok {
					return m, nil
				}
				return nil, nil
			},
		},
		{
			Name:   "models.classify",
			Spread: true,
			Execute: func(ctx context.Context, rawArgs any) (any, error) {
				arr, _ := rawArgs.([]any)
				if len(arr) < 2 {
					return nil, errors.New("models.classify(model, request) expects 2 arguments")
				}
				m, err := resolveModelArg(ai.ModelTypeClassifier, arr[0])
				if err != nil {
					return nil, err
				}
				reqBytes, err := json.Marshal(arr[1])
				if err != nil {
					return nil, err
				}
				var req ai.ClassifyRequest
				if err := json.Unmarshal(reqBytes, &req); err != nil {
					return nil, fmt.Errorf("invalid classify request: %w", err)
				}
				res, err := reg.Classify(ctx, m, req, ai.StreamOptions{Env: envSnap()})
				if err != nil {
					return nil, err
				}
				u := res.Usage
				onUsage(&u)
				return res, nil
			},
		},
		{
			Name:   "models.generateImages",
			Spread: true,
			Execute: func(ctx context.Context, rawArgs any) (any, error) {
				arr, _ := rawArgs.([]any)
				if len(arr) < 2 {
					return nil, errors.New("models.generateImages(model, request, options?) expects at least 2 arguments")
				}
				m, err := resolveModelArg(ai.ModelTypeImage, arr[0])
				if err != nil {
					return nil, err
				}
				reqBytes, err := json.Marshal(arr[1])
				if err != nil {
					return nil, err
				}
				var req ai.ImageRequest
				if err := json.Unmarshal(reqBytes, &req); err != nil {
					return nil, fmt.Errorf("invalid generateImages request: %w", err)
				}
				if len(arr) >= 3 && arr[2] != nil {
					if optMap, ok := arr[2].(map[string]any); ok {
						if ar, _ := optMap["aspectRatio"].(string); ar != "" {
							req.AspectRatio = ar
						}
						if sz, _ := optMap["size"].(string); sz != "" {
							req.Size = sz
						}
						if cnt, ok := optMap["count"].(float64); ok && cnt > 0 {
							req.Count = int(cnt)
						}
					}
				}
				res, err := reg.GenerateImages(ctx, m, req, ai.StreamOptions{Env: envSnap()})
				if err != nil {
					return nil, err
				}
				u := res.Usage
				onUsage(&u)
				return res, nil
			},
		},
	}
}

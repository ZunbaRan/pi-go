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
	ID         string `json:"id"`
	Name       string `json:"name"`
	Args       string `json:"args,omitempty"`
	Status     string `json:"status"` // "running", "ok", "error", "cancelled"
	Error      string `json:"error,omitempty"`
	DurationMs int64  `json:"durationMs,omitempty"`
}

// ToolOptions hooks Codemode into session branch store persistence and dynamic tool listing.
type ToolOptions struct {
	ReadStore      func() map[string]any
	WriteStore     func(writes SandboxStoreWrites)
	GetListedTools func() []agent.Tool
	InlineBudget   int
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
	var listed []agent.Tool
	if opts.GetListedTools != nil {
		listed = opts.GetListedTools()
	}

	return agent.Tool{
		Name:          ToolName,
		Label:         ToolName,
		Description:   BuildDescription(listed, opts.InlineBudget),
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

						callsMu.Lock()
						if outcome.ToolCall.ID != "" {
							calls[recIdx].ID = outcome.ToolCall.ID
						}
						calls[recIdx].DurationMs = dur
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

			var initialStore map[string]any
			if opts.ReadStore != nil {
				initialStore = opts.ReadStore()
			}
			var timeout time.Duration
			if parsed.Options.TimeoutMs != nil {
				timeout = time.Duration(*parsed.Options.TimeoutMs) * time.Millisecond
			}

			sbRes := RunSandbox(ctx, SandboxRunConfig{
				Code:    parsed.Code,
				Tools:   sandboxTools,
				Globals: discoveryGlobals,
				Store:   initialStore,
				Timeout: timeout,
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

			return agent.ToolResult{
				Content: finalContent,
				Details: details,
				IsError: !sbRes.OK,
			}, nil
		},
	}
}

func toScriptValue(tool agent.Tool, outcome agent.ToolCallOutcome) (any, error) {
	if outcome.IsError {
		txt := textOfToolResult(outcome.Result)
		if txt == "" {
			txt = fmt.Sprintf("Tool %q failed", tool.Name)
		}
		return nil, errors.New(txt)
	}
	if len(tool.OutputSchema) > 0 && outcome.Result.StructuredContent != nil {
		return outcome.Result.StructuredContent, nil
	}
	return textOfToolResult(outcome.Result), nil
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

func matchesNamespace(nsName, query string) bool {
	id := ToIdentifier(nsName)
	qID := ToIdentifier(query)
	if nsName == query || id == qID {
		return true
	}
	if idx := strings.LastIndex(nsName, "__"); idx >= 0 && nsName[idx+2:] == query {
		return true
	}
	if idx := strings.LastIndex(id, "__"); idx >= 0 && id[idx+2:] == qID {
		return true
	}
	return false
}

func buildDiscoveryGlobals(callable []agent.Tool, samples map[string]string) []SandboxGlobal {
	ranker := toolsearch.NewRanker()

	return []SandboxGlobal{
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
				nsFilter := ""
				if len(arr) >= 2 && arr[1] != nil {
					if optMap, ok := arr[1].(map[string]any); ok {
						if lVal, hasL := optMap["limit"].(float64); hasL {
							if lVal <= 0 || lVal != math.Trunc(lVal) {
								return nil, errors.New("searchTools() limit must be a positive integer")
							}
							limit = int(lVal)
						}
						if nsVal, hasNS := optMap["namespace"].(string); hasNS {
							nsFilter = nsVal
						}
					}
				}
				var docs []toolsearch.Document
				for _, tl := range callable {
					if nsFilter != "" && (tl.Namespace == nil || !matchesNamespace(tl.Namespace.Name, nsFilter)) {
						continue
					}
					docs = append(docs, toolsearch.CreateDocument(tl))
				}
				matches := ranker.Rank(query, docs, limit)
				out := make([]map[string]any, len(matches))
				for i, m := range matches {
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
				var foundNS *agent.ToolNamespace
				var names []string
				for _, tl := range callable {
					if tl.Namespace != nil && matchesNamespace(tl.Namespace.Name, name) {
						if foundNS == nil {
							foundNS = tl.Namespace
						}
						names = append(names, ToIdentifier(tl.Name))
					}
				}
				if foundNS == nil {
					return nil, nil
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

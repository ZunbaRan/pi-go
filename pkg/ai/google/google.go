// Package google implements the "google-generative-ai" streaming APIDriver for the Gemini API.
//
// Adapted from Alma (MIT), Copyright (c) 2025-2026 yetone.
package google

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"

	"pi-go/pkg/ai"
)

const (
	// DriverName is the canonical API identifier.
	DriverName = "google-generative-ai"
	// DriverAlias is accepted as another name for DriverName.
	DriverAlias = "google-gemini"
	// DefaultBaseURL is the Gemini API.
	DefaultBaseURL = "https://generativelanguage.googleapis.com/v1beta"

	// skipThoughtSignature is Google's documented stand-in for a function call whose thought
	// signature is unavailable, for example because another model made the call.
	skipThoughtSignature = "skip_thought_signature_validator"

	maxDefaultTokens = 65_536
)

// Driver implements ai.APIDriver for the Gemini API.
type Driver struct {
	Client *http.Client
	Name   string // API identifier; DriverName when empty
}

// New creates a Gemini API driver.
func New() *Driver { return &Driver{Client: ai.NewHTTPClient()} }

// API returns the driver's API identifier.
func (d *Driver) API() string {
	if d.Name != "" {
		return d.Name
	}
	return DriverName
}

// Stream executes a streamGenerateContent request.
func (d *Driver) Stream(ctx context.Context, model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions) *ai.EventStream {
	turn := ai.NewTurn(model)
	build := func() (ai.StreamRequest, error) {
		keyHeader := "X-Goog-Api-Key"
		if strings.HasPrefix(opts.APIKey, "ya29.") { // Google OAuth access token
			keyHeader = "Authorization"
		}
		header, err := ai.StreamHeaders(model, opts, keyHeader)
		if err != nil {
			return ai.StreamRequest{}, err
		}
		var body bytes.Buffer
		enc := json.NewEncoder(&body)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(buildPayload(model, transcript, opts)); err != nil {
			return ai.StreamRequest{}, err
		}
		return ai.StreamRequest{Client: d.Client, URL: streamURL(model), Header: header, Body: body.Bytes()}, nil
	}
	return turn.Run(ctx, opts, build, func(r io.Reader) error {
		return decodeStream(r, model, turn)
	})
}

func streamURL(model ai.Model) string {
	base := strings.TrimRight(strings.TrimSpace(model.BaseURL), "/")
	if base == "" {
		base = DefaultBaseURL
	}
	id := model.ID
	if !strings.Contains(id, "/") {
		id = "models/" + id
	}
	segments := strings.Split(id, "/")
	for i, s := range segments {
		segments[i] = url.PathEscape(s)
	}
	return base + "/" + strings.Join(segments, "/") + ":streamGenerateContent?alt=sse"
}

var geminiVersion = regexp.MustCompile(`gemini-(\d+)(?:\.\d+)?`)

func isGemma(id string) bool { return strings.Contains(strings.ToLower(id), "gemma") }

// isGemini3 reports whether id is Gemini 3 or later. Names without a version
// ("gemini-flash-latest") are taken to be current.
func isGemini3(id string) bool {
	id = strings.ToLower(id)
	if m := geminiVersion.FindStringSubmatch(id); m != nil {
		major, _ := strconv.Atoi(m[1])
		return major >= 3
	}
	return strings.Contains(id, "gemini")
}

func buildPayload(model ai.Model, transcript ai.TranscriptContext, opts ai.StreamOptions) map[string]any {
	messages := ai.CollapseSystemMessages(transcript).Messages
	contents := convertMessages(model, messages)
	p := map[string]any{}

	if system := strings.TrimSpace(ai.GetCurrentSystemPrompt(messages)); system != "" {
		part := map[string]any{"text": system}
		if !isGemma(model.ID) {
			p["systemInstruction"] = map[string]any{"parts": []any{part}}
		} else if len(contents) > 0 && contents[0]["role"] == "user" {
			// Gemma has no system role.
			contents[0]["parts"] = append([]any{part}, contents[0]["parts"].([]any)...)
		}
	}
	p["contents"] = contents

	if tools := ai.GetCurrentTools(messages); len(tools) > 0 {
		decls := make([]any, len(tools))
		for i, t := range tools {
			decl := map[string]any{"name": t.Name, "description": t.Description}
			if params := sanitizeSchema(t.Parameters); params != nil {
				decl["parameters"] = params
			}
			decls[i] = decl
		}
		p["tools"] = []any{map[string]any{"functionDeclarations": decls}}
		if opts.ToolChoice != "" {
			p["toolConfig"] = map[string]any{"functionCallingConfig": toolConfig(opts.ToolChoice)}
		}
	}

	gen := map[string]any{}
	if opts.MaxTokens > 0 {
		gen["maxOutputTokens"] = opts.MaxTokens
	} else if model.MaxTokens > 0 {
		gen["maxOutputTokens"] = min(model.MaxTokens, maxDefaultTokens)
	}
	if opts.Temperature != nil {
		gen["temperature"] = *opts.Temperature
	}
	if tc := thinkingConfig(model, opts.Reasoning); tc != nil {
		gen["thinkingConfig"] = tc
	}
	for k, v := range opts.SamplingParams {
		switch k {
		case "top_p":
			k = "topP"
		case "top_k":
			k = "topK"
		}
		gen[k] = v
	}
	if len(gen) > 0 {
		p["generationConfig"] = gen
	}
	return p
}

func toolConfig(choice string) map[string]any {
	switch choice {
	case "auto":
		return map[string]any{"mode": "AUTO"}
	case "none":
		return map[string]any{"mode": "NONE"}
	case "any", "required":
		return map[string]any{"mode": "ANY"}
	}
	return map[string]any{"mode": "ANY", "allowedFunctionNames": []string{choice}}
}

func thinkingConfig(model ai.Model, requested ai.ThinkingLevel) map[string]any {
	id := strings.ToLower(model.ID)
	if !model.Reasoning || isGemma(id) {
		return nil
	}
	level := ai.ClampThinkingLevel(model, requested)
	on := level != "" && level != ai.ThinkingOff

	if isGemini3(id) {
		if on {
			return map[string]any{"includeThoughts": true, "thinkingLevel": thinkingLevel(model, level)}
		}
		if strings.Contains(id, "image") {
			return nil
		}
		// Gemini 3 cannot stop thinking; ask for as little as the model allows.
		return map[string]any{"thinkingLevel": thinkingLevel(model, ai.ThinkingMinimal)}
	}

	pro := strings.Contains(id, "pro")
	if !on {
		budget := 0
		if pro {
			budget = 128 // Gemini 2.5 Pro cannot stop thinking
		}
		return map[string]any{"thinkingBudget": budget}
	}
	budget := 24_576
	switch level {
	case ai.ThinkingMinimal:
		budget = 1024
	case ai.ThinkingLow:
		budget = 4096
	case ai.ThinkingMedium:
		budget = 12_288
	default:
		if pro {
			budget = 32_768
		}
	}
	return map[string]any{"includeThoughts": true, "thinkingBudget": budget}
}

func thinkingLevel(model ai.Model, level ai.ThinkingLevel) string {
	mapped, known := model.ThinkingLevelMap[string(level)].(string)
	if known && mapped != "" {
		return mapped
	}
	switch level {
	case ai.ThinkingXHigh, ai.ThinkingMax:
		return "high"
	case ai.ThinkingMinimal:
		if len(model.ThinkingLevelMap) > 0 || strings.Contains(strings.ToLower(model.ID), "pro") {
			return "low" // the map marks "minimal" as unsupported, or it is a Pro model
		}
	}
	return string(level)
}

func convertMessages(model ai.Model, messages []ai.Message) []map[string]any {
	gemini3 := isGemini3(model.ID)
	contents := []map[string]any{}
	add := func(role string, parts []any) {
		if len(parts) > 0 {
			contents = append(contents, map[string]any{"role": role, "parts": parts})
		}
	}
	var results, images []any // one content answers all function calls of a turn
	flush := func() {
		add("user", results)
		add("user", images)
		results, images = nil, nil
	}
	for _, m := range ai.TransformMessages(messages, model, nil) {
		if m.Role != ai.RoleToolResult {
			flush()
		}
		switch m.Role {
		case ai.RoleUser:
			add("user", userParts(m.ContentBlocks()))
		case ai.RoleAssistant:
			add("model", modelParts(m.Content, gemini3))
		case ai.RoleToolResult:
			var texts []string
			var files []any
			for _, b := range m.ContentBlocks() {
				if b.Type == ai.ContentText {
					texts = append(texts, b.Text)
				} else if b.Type == ai.ContentImage {
					files = append(files, inlineData(b))
				}
			}
			text := strings.Join(texts, "\n")
			if text == "" && len(files) > 0 {
				text = "(see attached image)"
			}
			key := "output"
			if m.IsError {
				key = "error"
			}
			fr := map[string]any{"id": m.ToolCallID, "name": m.ToolName, "response": map[string]any{key: text}}
			if len(files) > 0 {
				if gemini3 {
					fr["parts"] = files
				} else {
					images = append(images, map[string]any{"text": "Image returned by tool " + m.ToolName + ":"})
					images = append(images, files...)
				}
			}
			results = append(results, map[string]any{"functionResponse": fr})
		}
	}
	flush()
	return contents
}

func inlineData(b ai.ContentBlock) map[string]any {
	return map[string]any{"inlineData": map[string]any{"mimeType": b.MimeType, "data": b.Data}}
}

func userParts(blocks []ai.ContentBlock) []any {
	var parts []any
	for _, b := range blocks {
		switch {
		case b.Type == ai.ContentImage:
			parts = append(parts, inlineData(b))
		case b.Type == ai.ContentText && b.Text != "":
			parts = append(parts, map[string]any{"text": b.Text})
		}
	}
	return parts
}

func modelParts(blocks []ai.ContentBlock, gemini3 bool) []any {
	var parts []any
	signedCall := false
	for _, b := range blocks {
		var part map[string]any
		signature := ""
		switch b.Type {
		case ai.ContentText:
			signature = b.TextSignature
			if b.Text == "" && signature == "" {
				continue
			}
			part = map[string]any{"text": b.Text}
		case ai.ContentThinking:
			signature = b.ThinkingSignature
			if b.Thinking == "" && signature == "" {
				continue
			}
			part = map[string]any{"text": b.Thinking, "thought": true}
		case ai.ContentImage:
			part = inlineData(b)
		case ai.ContentToolCall:
			args := b.Arguments
			if args == nil {
				args = map[string]any{}
			}
			part = map[string]any{"functionCall": map[string]any{"id": b.ID, "name": b.Name, "args": args}}
			signature = b.ThoughtSignature
			// Only the first of several parallel calls is signed, and only that one is checked.
			if signature == "" && gemini3 && !signedCall {
				signature = skipThoughtSignature
			}
			signedCall = true
		default:
			continue
		}
		if signature != "" {
			part["thoughtSignature"] = signature
		}
		parts = append(parts, part)
	}
	return parts
}

type wireChunk struct {
	ResponseID    string `json:"responseId"`
	ModelVersion  string `json:"modelVersion"`
	Error         any    `json:"error"`
	UsageMetadata *struct {
		Prompt     int `json:"promptTokenCount"`
		ToolPrompt int `json:"toolUsePromptTokenCount"`
		Cached     int `json:"cachedContentTokenCount"`
		Candidates int `json:"candidatesTokenCount"`
		Thoughts   int `json:"thoughtsTokenCount"`
	} `json:"usageMetadata"`
	PromptFeedback struct {
		BlockReason        string `json:"blockReason"`
		BlockReasonMessage string `json:"blockReasonMessage"`
	} `json:"promptFeedback"`
	Candidates []struct {
		Content struct {
			Parts []wirePart `json:"parts"`
		} `json:"content"`
		FinishReason  string `json:"finishReason"`
		FinishMessage string `json:"finishMessage"`
	} `json:"candidates"`
}

type wirePart struct {
	Text             *string `json:"text"`
	Thought          bool    `json:"thought"`
	ThoughtSignature string  `json:"thoughtSignature"`
	InlineData       *struct {
		MimeType string `json:"mimeType"`
		Data     string `json:"data"`
	} `json:"inlineData"`
	FunctionCall *struct {
		ID   string          `json:"id"`
		Name string          `json:"name"`
		Args json.RawMessage `json:"args"`
	} `json:"functionCall"`
}

func decodeStream(r io.Reader, model ai.Model, turn *ai.Turn) error {
	msg := &turn.Message
	open := -1 // the text or thinking block being streamed
	closeOpen := func() {
		if open < 0 {
			return
		}
		if msg.Content[open].Type == ai.ContentThinking {
			turn.CloseThinking(open)
		} else {
			turn.CloseText(open)
		}
		open = -1
	}
	ensure := func(want ai.ContentType) {
		if open >= 0 && msg.Content[open].Type == want {
			return
		}
		closeOpen()
		if want == ai.ContentThinking {
			open = turn.OpenThinking()
		} else {
			open = turn.OpenText()
		}
	}
	calls := false

	handlePart := func(p wirePart) {
		switch {
		case p.FunctionCall != nil:
			closeOpen()
			fc := p.FunctionCall
			id := fc.ID
			if id == "" {
				id = "call_" + strings.ToLower(rand.Text())
			}
			i := turn.OpenToolCall(id, fc.Name)
			msg.Content[i].ThoughtSignature = p.ThoughtSignature
			if args := string(fc.Args); args != "" && args != "null" {
				turn.AppendToolCall(i, args)
			}
			turn.CloseToolCall(i)
			calls = true
		case p.InlineData != nil && !p.Thought:
			closeOpen()
			msg.Content = append(msg.Content, ai.ImageBlock(p.InlineData.Data, p.InlineData.MimeType))
		case p.Text != nil:
			if *p.Text == "" {
				// A signature can trail in an empty part; it belongs to the block it follows.
				if p.ThoughtSignature == "" {
					return
				}
				if open < 0 {
					ensure(ai.ContentText)
				}
			} else if p.Thought {
				ensure(ai.ContentThinking)
				turn.AppendThinking(open, *p.Text)
			} else {
				ensure(ai.ContentText)
				turn.AppendText(open, *p.Text)
			}
			if p.ThoughtSignature != "" {
				if b := &msg.Content[open]; b.Type == ai.ContentThinking {
					b.ThinkingSignature = p.ThoughtSignature
				} else {
					b.TextSignature = p.ThoughtSignature
				}
			}
		}
	}

	finish, finishMessage := "", ""
	err := ai.ReadSSE(r, func(data []byte) error {
		var c wireChunk
		if err := json.Unmarshal(data, &c); err != nil {
			return fmt.Errorf("%s sent an invalid stream event: %w", model.Provider, err)
		}
		if c.Error != nil {
			message, code := ai.ParseErrorObject(c.Error)
			if message == "" {
				message = string(data)
			}
			if code != "" {
				code = " (" + code + ")"
			}
			return fmt.Errorf("%s API error%s: %s", model.Provider, code, message)
		}
		if c.ResponseID != "" {
			msg.ResponseID = c.ResponseID
		}
		if c.ModelVersion != "" {
			msg.ResponseModel = c.ModelVersion
		}
		if u := c.UsageMetadata; u != nil {
			us := msg.Usage
			us.Input = max(u.Prompt+u.ToolPrompt-u.Cached, 0)
			us.CacheRead = u.Cached
			us.Output = u.Candidates + u.Thoughts
			us.Reasoning = u.Thoughts
			us.TotalTokens = us.Input + us.CacheRead + us.Output
			ai.CalculateCost(model, us)
		}
		if b := c.PromptFeedback; b.BlockReason != "" {
			return fmt.Errorf("Gemini blocked the prompt (%s)%s", b.BlockReason, suffix(b.BlockReasonMessage))
		}
		if len(c.Candidates) == 0 {
			return nil
		}
		cand := c.Candidates[0]
		for _, p := range cand.Content.Parts {
			handlePart(p)
		}
		if cand.FinishReason != "" {
			finish, finishMessage = cand.FinishReason, cand.FinishMessage
		}
		return nil
	})
	closeOpen()
	if err != nil {
		return err
	}
	msg.RawStopReason = finish
	switch finish {
	case "":
		return errors.New("Gemini stream ended without a finish reason")
	case "STOP":
		msg.StopReason = ai.StopComplete
		if calls {
			msg.StopReason = ai.StopToolUse
		}
	case "MAX_TOKENS":
		msg.StopReason = ai.StopLength
	default: // SAFETY, RECITATION, MALFORMED_FUNCTION_CALL and the like
		return fmt.Errorf("Gemini stopped the response (%s)%s", finish, suffix(finishMessage))
	}
	return nil
}

func suffix(message string) string {
	if message == "" {
		return ""
	}
	return ": " + message
}

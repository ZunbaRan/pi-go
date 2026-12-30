// Package compaction implements context token estimation, split-turn cut-point
// detection, iterative conversation summarization, and branch summarization
// (matching @earendil-works/pi-coding-agent/core/compaction v1.9.0).
package compaction

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode/utf8"

	"pi-go/pkg/agent"
	"pi-go/pkg/ai"
	"pi-go/pkg/session"
)

// Settings configures automatic and manual compaction thresholds.
type Settings struct {
	Enabled          bool `json:"enabled"`
	ReserveTokens    int  `json:"reserveTokens"`
	KeepRecentTokens int  `json:"keepRecentTokens"`
}

// DefaultSettings matches Pi's DEFAULT_COMPACTION_SETTINGS.
var DefaultSettings = Settings{
	Enabled:          true,
	ReserveTokens:    16384,
	KeepRecentTokens: 20000,
}

// Details tracks read and modified files across compactions.
type Details struct {
	ReadFiles     []string `json:"readFiles"`
	ModifiedFiles []string `json:"modifiedFiles"`
}

// Result is returned by Compact() and persisted via SessionManager.AppendCompaction().
type Result struct {
	Summary              string    `json:"summary"`
	FirstKeptEntryID     string    `json:"firstKeptEntryId"`
	TokensBefore         int       `json:"tokensBefore"`
	EstimatedTokensAfter int       `json:"estimatedTokensAfter,omitempty"`
	Usage                *ai.Usage `json:"usage,omitempty"`
	Details              Details   `json:"details,omitempty"`
}

// ContextUsageEstimate describes current estimated prompt context size.
type ContextUsageEstimate struct {
	Tokens         int
	UsageTokens    int
	TrailingTokens int
	LastUsageIndex int // -1 when estimated purely from heuristics
}

// CalculateContextTokens computes total context tokens from a Usage record.
func CalculateContextTokens(u ai.Usage) int {
	if u.TotalTokens > 0 {
		return u.TotalTokens
	}
	return u.Input + u.Output + u.CacheRead + u.CacheWrite
}

func getValidAssistantUsage(m ai.Message) *ai.Usage {
	if m.Role != ai.RoleAssistant || m.Usage == nil {
		return nil
	}
	if m.StopReason == ai.StopAborted || m.StopReason == ai.StopError {
		return nil
	}
	if CalculateContextTokens(*m.Usage) <= 0 {
		return nil
	}
	return m.Usage
}

const estimatedImageChars = 4800

func estimateContentChars(m ai.Message) int {
	if !m.ContentIsBlocks {
		return len(m.RawText)
	}
	chars := 0
	for _, b := range m.Content {
		switch b.Type {
		case ai.ContentText:
			chars += len(b.Text)
		case ai.ContentImage:
			chars += estimatedImageChars
		}
	}
	return chars
}

// EstimateTokens estimates token count for a single message using Pi's chars/4 heuristic.
func EstimateTokens(m ai.Message) int {
	chars := 0
	switch m.Role {
	case ai.RoleSystem:
		chars = estimateContentChars(m)
		for _, sec := range m.Sections {
			if sec != nil {
				chars += len(*sec)
			}
		}
		if len(m.ToolsAdded) > 0 {
			if b, err := json.Marshal(m.ToolsAdded); err == nil {
				chars += len(b)
			}
		}
	case ai.RoleUser, ai.RoleCustom, ai.RoleToolResult:
		chars = estimateContentChars(m)
	case ai.RoleAssistant:
		for _, b := range m.Content {
			switch b.Type {
			case ai.ContentText:
				chars += len(b.Text)
			case ai.ContentThinking:
				chars += len(b.Thinking)
			case ai.ContentToolCall:
				chars += len(b.Name)
				if raw, err := json.Marshal(b.Arguments); err == nil {
					chars += len(raw)
				}
			}
		}
	case ai.RoleBashExecution:
		if m.ExcludeFromContext {
			return 0
		}
		chars = len(m.Command) + len(m.Output)
	case ai.RoleCompactionSummary, ai.RoleBranchSummary:
		chars = len(m.Summary)
	}
	if chars <= 0 {
		return 0
	}
	return int(math.Ceil(float64(chars) / 4.0))
}

// EstimateContextTokens estimates total context tokens using the last valid assistant usage
// plus heuristic estimates for any trailing messages.
func EstimateContextTokens(messages []ai.Message) ContextUsageEstimate {
	lastIdx := -1
	var lastUsage *ai.Usage
	for i := len(messages) - 1; i >= 0; i-- {
		if u := getValidAssistantUsage(messages[i]); u != nil {
			lastIdx = i
			lastUsage = u
			break
		}
	}
	if lastUsage == nil {
		total := 0
		for _, m := range messages {
			total += EstimateTokens(m)
		}
		return ContextUsageEstimate{
			Tokens:         total,
			TrailingTokens: total,
			LastUsageIndex: -1,
		}
	}
	usageTok := CalculateContextTokens(*lastUsage)
	trailing := 0
	for i := lastIdx + 1; i < len(messages); i++ {
		trailing += EstimateTokens(messages[i])
	}
	return ContextUsageEstimate{
		Tokens:         usageTok + trailing,
		UsageTokens:    usageTok,
		TrailingTokens: trailing,
		LastUsageIndex: lastIdx,
	}
}

// EstimateProjectedContextTokens estimates projected context without trusting usage captured
// prior to a later compaction or context_edit entry.
func EstimateProjectedContextTokens(proj session.Projection, branchEntries []session.Entry) ContextUsageEstimate {
	est := EstimateContextTokens(proj.Messages)
	if est.LastUsageIndex >= 0 {
		msgIdx := 0
		usageEntryID := ""
		for _, pe := range proj.Entries {
			next := msgIdx + len(pe.Messages)
			if est.LastUsageIndex < next {
				usageEntryID = pe.SourceEntry.ID
				break
			}
			msgIdx = next
		}
		usageEntryIdx := -1
		for i, e := range branchEntries {
			if e.ID == usageEntryID {
				usageEntryIdx = i
				break
			}
		}
		latestInvalidating := -1
		for i := len(branchEntries) - 1; i >= 0; i-- {
			if branchEntries[i].Type == session.EntryTypeContextEdit || branchEntries[i].Type == session.EntryTypeCompaction {
				latestInvalidating = i
				break
			}
		}
		if usageEntryIdx > latestInvalidating {
			return est
		}
	}

	sys := ai.GetCurrentSystemMessage(proj.Messages)
	tokens := 0
	if sys != nil {
		tokens += EstimateTokens(*sys)
	}
	for _, m := range proj.Messages {
		if m.Role != ai.RoleSystem {
			tokens += EstimateTokens(m)
		}
	}
	return ContextUsageEstimate{
		Tokens:         tokens,
		TrailingTokens: tokens,
		LastUsageIndex: -1,
	}
}

// ShouldCompact reports whether contextTokens exceeds contextWindow - settings.ReserveTokens.
func ShouldCompact(contextTokens, contextWindow int, settings Settings) bool {
	if !settings.Enabled || contextWindow <= 0 {
		return false
	}
	return contextTokens > contextWindow-settings.ReserveTokens
}

// CutPointResult describes where to cut session entries during compaction.
type CutPointResult struct {
	FirstKeptEntryIndex int
	TurnStartIndex      int
	IsSplitTurn         bool
}

func isCutPointMessage(m ai.Message) bool {
	switch m.Role {
	case ai.RoleUser, ai.RoleAssistant, ai.RoleBashExecution, ai.RoleCustom, ai.RoleBranchSummary, ai.RoleCompactionSummary:
		return true
	default:
		return false
	}
}

func isTurnStartMessage(m ai.Message) bool {
	switch m.Role {
	case ai.RoleUser, ai.RoleBashExecution, ai.RoleCustom, ai.RoleBranchSummary, ai.RoleCompactionSummary:
		return true
	default:
		return false
	}
}

func isTurnStartEntry(e session.Entry) bool {
	if e.Type == session.EntryTypeCompaction {
		return false
	}
	for _, m := range session.EntryToContextMessages(e) {
		if isTurnStartMessage(m) {
			return true
		}
	}
	return false
}

// FindCutPoint walks backwards from endIndex accumulating KeepRecentTokens and selects
// a valid cut point (never cutting directly on a toolResult entry).
func FindCutPoint(entries []session.Entry, startIndex, endIndex, keepRecentTokens int) CutPointResult {
	var cutPoints []int
	for i := startIndex; i < endIndex; i++ {
		e := entries[i]
		if e.Type == session.EntryTypeCompaction {
			continue
		}
		for _, m := range session.EntryToContextMessages(e) {
			if isCutPointMessage(m) {
				cutPoints = append(cutPoints, i)
				break
			}
		}
	}
	if len(cutPoints) == 0 {
		return CutPointResult{FirstKeptEntryIndex: startIndex, TurnStartIndex: -1}
	}

	accumulated := 0
	cutIndex := cutPoints[0]
	for i := endIndex - 1; i >= startIndex; i-- {
		msgTokens := 0
		for _, m := range session.EntryToContextMessages(entries[i]) {
			msgTokens += EstimateTokens(m)
		}
		if msgTokens == 0 {
			continue
		}
		accumulated += msgTokens
		if accumulated >= keepRecentTokens {
			found := false
			for _, cand := range cutPoints {
				if cand >= i {
					cutIndex = cand
					found = true
					break
				}
			}
			if !found {
				cutIndex = cutPoints[len(cutPoints)-1]
			}
			break
		}
	}

	for cutIndex > startIndex {
		prev := entries[cutIndex-1]
		if prev.Type == session.EntryTypeCompaction || len(session.EntryToContextMessages(prev)) > 0 {
			break
		}
		cutIndex--
	}

	startsTurn := isTurnStartEntry(entries[cutIndex])
	turnStartIdx := -1
	if !startsTurn {
		for i := cutIndex; i >= startIndex; i-- {
			if isTurnStartEntry(entries[i]) {
				turnStartIdx = i
				break
			}
		}
	}
	return CutPointResult{
		FirstKeptEntryIndex: cutIndex,
		TurnStartIndex:      turnStartIdx,
		IsSplitTurn:         !startsTurn && turnStartIdx != -1,
	}
}

// FileOperations tracks files read/written/edited across summarized messages.
type FileOperations struct {
	Read    map[string]bool
	Written map[string]bool
	Edited  map[string]bool
}

func newFileOps() FileOperations {
	return FileOperations{
		Read:    make(map[string]bool),
		Written: make(map[string]bool),
		Edited:  make(map[string]bool),
	}
}

func extractFileOpsFromMsg(m ai.Message, ops *FileOperations) {
	if m.Role != ai.RoleAssistant {
		return
	}
	for _, b := range m.Content {
		if b.Type != ai.ContentToolCall {
			continue
		}
		p, _ := b.Arguments["path"].(string)
		if p == "" {
			continue
		}
		switch b.Name {
		case "read":
			ops.Read[p] = true
		case "write":
			ops.Written[p] = true
		case "edit":
			ops.Edited[p] = true
		}
	}
}

func computeFileLists(ops FileOperations) Details {
	modSet := make(map[string]bool)
	for f := range ops.Written {
		modSet[f] = true
	}
	for f := range ops.Edited {
		modSet[f] = true
	}
	readOnly := make([]string, 0)
	modified := make([]string, 0)
	for f := range ops.Read {
		if !modSet[f] {
			readOnly = append(readOnly, f)
		}
	}
	for f := range modSet {
		modified = append(modified, f)
	}
	sort.Strings(readOnly)
	sort.Strings(modified)
	return Details{ReadFiles: readOnly, ModifiedFiles: modified}
}

func formatFileOperations(d Details) string {
	var sections []string
	if len(d.ReadFiles) > 0 {
		sections = append(sections, "<read-files>\n"+strings.Join(d.ReadFiles, "\n")+"\n</read-files>")
	}
	if len(d.ModifiedFiles) > 0 {
		sections = append(sections, "<modified-files>\n"+strings.Join(d.ModifiedFiles, "\n")+"\n</modified-files>")
	}
	if len(sections) == 0 {
		return ""
	}
	return "\n\n" + strings.Join(sections, "\n\n")
}

// Preparation holds precomputed data required to run LLM compaction.
type Preparation struct {
	FirstKeptEntryID    string
	MessagesToSummarize []ai.Message
	TurnPrefixMessages  []ai.Message
	IsSplitTurn         bool
	TokensBefore        int
	PreviousSummary     string
	FileOps             FileOperations
	Settings            Settings
}

// PrepareCompaction inspects pathEntries (from GetBranch) and prepares messages to summarize.
// Returns nil when there is nothing compactable yet.
func PrepareCompaction(pathEntries []session.Entry, settings Settings) *Preparation {
	if len(pathEntries) == 0 {
		return nil
	}
	prevCompIdx := -1
	for i := len(pathEntries) - 1; i >= 0; i-- {
		if pathEntries[i].Type == session.EntryTypeCompaction {
			prevCompIdx = i
			break
		}
	}

	proj := session.BuildSessionProjection(pathEntries, nil, false)
	tokensBefore := EstimateProjectedContextTokens(proj, pathEntries).Tokens

	// Project non-compaction entries in active window (proj.Entries).
	var activeEntries []session.Entry
	projByID := make(map[string][]ai.Message, len(proj.Entries))
	for _, pe := range proj.Entries {
		if pe.SourceEntry.Type == session.EntryTypeCompaction {
			continue
		}
		activeEntries = append(activeEntries, pe.SourceEntry)
		var nonSys []ai.Message
		for _, m := range pe.Messages {
			if m.Role != ai.RoleSystem {
				nonSys = append(nonSys, m)
			}
		}
		projByID[pe.SourceEntry.ID] = nonSys
	}
	if len(activeEntries) == 0 {
		return nil
	}

	cut := FindCutPoint(activeEntries, 0, len(activeEntries), settings.KeepRecentTokens)
	firstKept := activeEntries[cut.FirstKeptEntryIndex]

	historyEnd := cut.FirstKeptEntryIndex
	if cut.IsSplitTurn && cut.TurnStartIndex >= 0 {
		historyEnd = cut.TurnStartIndex
	}

	var toSummarize []ai.Message
	for i := 0; i < historyEnd; i++ {
		toSummarize = append(toSummarize, projByID[activeEntries[i].ID]...)
	}

	var turnPrefix []ai.Message
	if cut.IsSplitTurn && cut.TurnStartIndex >= 0 {
		for i := cut.TurnStartIndex; i < cut.FirstKeptEntryIndex; i++ {
			turnPrefix = append(turnPrefix, projByID[activeEntries[i].ID]...)
		}
	}

	if len(toSummarize) == 0 && len(turnPrefix) == 0 {
		return nil
	}

	ops := newFileOps()
	prevSummary := ""
	if prevCompIdx >= 0 {
		prevComp := pathEntries[prevCompIdx]
		prevSummary = prevComp.Summary
		if !prevComp.FromHook && prevComp.Details != nil {
			if raw, err := json.Marshal(prevComp.Details); err == nil {
				var d Details
				if json.Unmarshal(raw, &d) == nil {
					for _, f := range d.ReadFiles {
						ops.Read[f] = true
					}
					for _, f := range d.ModifiedFiles {
						ops.Edited[f] = true
					}
				}
			}
		}
	}
	for _, m := range toSummarize {
		extractFileOpsFromMsg(m, &ops)
	}
	for _, m := range turnPrefix {
		extractFileOpsFromMsg(m, &ops)
	}

	return &Preparation{
		FirstKeptEntryID:    firstKept.ID,
		MessagesToSummarize: toSummarize,
		TurnPrefixMessages:  turnPrefix,
		IsSplitTurn:         cut.IsSplitTurn,
		TokensBefore:        tokensBefore,
		PreviousSummary:     prevSummary,
		FileOps:             ops,
		Settings:            settings,
	}
}

const summarizationSystemPrompt = `You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.`

const summarizationPrompt = `The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.`

const updateSummarizationPrompt = `The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use the exact same ## Goal / ## Constraints & Preferences / ## Progress / ## Key Decisions / ## Next Steps / ## Critical Context sections.`

const turnPrefixPrompt = `This is the PREFIX of a turn that was too large to keep in full. Summarize what the user asked for and what tool calls/steps were already taken in this turn so the kept suffix makes sense.`

// SerializeConversation formats messages into text so the summarizer treats them as transcript data.
func SerializeConversation(messages []ai.Message) string {
	llmMsgs := agent.DefaultConvertToLLM(context.Background(), messages)
	var parts []string
	for _, m := range llmMsgs {
		switch m.Role {
		case ai.RoleUser:
			txt := m.TextContent()
			if txt != "" {
				parts = append(parts, "[User]: "+txt)
			}
		case ai.RoleAssistant:
			if txt := m.TextContent(); txt != "" {
				parts = append(parts, "[Assistant]: "+txt)
			}
			var calls []string
			for _, b := range m.Content {
				if b.Type == ai.ContentToolCall {
					rawArgs, _ := json.Marshal(b.Arguments)
					calls = append(calls, fmt.Sprintf("%s(%s)", b.Name, string(rawArgs)))
				}
			}
			if len(calls) > 0 {
				parts = append(parts, "[Assistant tool calls]: "+strings.Join(calls, "; "))
			}
		case ai.RoleToolResult:
			txt := m.TextContent()
			if txt != "" {
				if utf8.RuneCountInString(txt) > 2000 {
					runes := []rune(txt)
					txt = fmt.Sprintf("%s\n\n[... %d more characters truncated]", string(runes[:2000]), len(runes)-2000)
				}
				parts = append(parts, "[Tool result]: "+txt)
			}
		}
	}
	return strings.Join(parts, "\n\n")
}

// Options configures an LLM compaction or branch-summary call.
type Options struct {
	Model              ai.Model
	StreamFn           ai.StreamFn
	APIKey             string
	Env                map[string]string
	Headers            map[string]string
	Thinking           ai.ThinkingLevel
	CustomInstructions string
	SessionID          string
}

func runSingleSummaryCall(ctx context.Context, promptText string, opts Options) (string, ai.Usage, error) {
	tx := ai.NormalizeContext(summarizationSystemPrompt, nil, []ai.Message{
		ai.NewUserTextMessage(promptText),
	})
	// Leave MaxTokens unset (0) so each provider driver sizes output from the
	// model's limit and remaining context window (matching normal turns and
	// upstream #11036 / #13546); a fixed 16k cap starves output when high/max
	// reasoning consumes the budget.
	stream := opts.StreamFn(ctx, opts.Model, tx, ai.StreamOptions{
		APIKey:     opts.APIKey,
		Env:        opts.Env,
		Headers:    opts.Headers,
		Reasoning:  opts.Thinking,
		SessionID:  opts.SessionID,
		MaxRetries: 2,
	})
	resp := stream.Result()
	if resp.StopReason == ai.StopAborted {
		return "", ai.Usage{}, fmt.Errorf("compaction aborted")
	}
	if resp.StopReason == ai.StopError {
		return "", ai.Usage{}, fmt.Errorf("compaction summarization failed: %s", resp.ErrorMessage)
	}
	if resp.StopReason == ai.StopLength {
		return "", ai.Usage{}, fmt.Errorf("compaction summarization hit output token limit (partial summary rejected)")
	}
	txt := strings.TrimSpace(resp.TextContent())
	if txt == "" {
		return "", ai.Usage{}, fmt.Errorf("compaction summarization returned empty summary")
	}
	var u ai.Usage
	if resp.Usage != nil {
		u = *resp.Usage
	}
	return txt, u, nil
}

// Compact executes LLM summarization on a prepared CompactionPreparation.
func Compact(ctx context.Context, prep *Preparation, opts Options) (*Result, error) {
	if prep == nil {
		return nil, fmt.Errorf("nothing to compact")
	}
	var totalUsage ai.Usage
	var historySummary string

	if len(prep.MessagesToSummarize) > 0 {
		convText := SerializeConversation(prep.MessagesToSummarize)
		var prompt strings.Builder
		prompt.WriteString("<conversation>\n")
		prompt.WriteString(convText)
		prompt.WriteString("\n</conversation>\n\n")
		if prep.PreviousSummary != "" {
			prompt.WriteString("<previous-summary>\n")
			prompt.WriteString(prep.PreviousSummary)
			prompt.WriteString("\n</previous-summary>\n\n")
			prompt.WriteString(updateSummarizationPrompt)
		} else {
			prompt.WriteString(summarizationPrompt)
		}
		if opts.CustomInstructions != "" {
			prompt.WriteString("\n\nAdditional focus: ")
			prompt.WriteString(opts.CustomInstructions)
		}
		txt, u, err := runSingleSummaryCall(ctx, prompt.String(), opts)
		if err != nil {
			return nil, err
		}
		historySummary = txt
		totalUsage.Add(u)
	} else if prep.PreviousSummary != "" {
		historySummary = prep.PreviousSummary
	}

	var prefixSummary string
	if prep.IsSplitTurn && len(prep.TurnPrefixMessages) > 0 {
		prefixText := SerializeConversation(prep.TurnPrefixMessages)
		prompt := fmt.Sprintf("<conversation>\n%s\n</conversation>\n\n%s", prefixText, turnPrefixPrompt)
		txt, u, err := runSingleSummaryCall(ctx, prompt, opts)
		if err != nil {
			return nil, err
		}
		prefixSummary = txt
		totalUsage.Add(u)
	}

	var combined string
	switch {
	case historySummary != "" && prefixSummary != "":
		combined = historySummary + "\n\n---\n\n**Turn Context (split turn):**\n\n" + prefixSummary
	case prefixSummary != "":
		combined = "**Turn Context (split turn):**\n\n" + prefixSummary
	default:
		combined = historySummary
	}

	details := computeFileLists(prep.FileOps)
	combined += formatFileOperations(details)

	return &Result{
		Summary:          combined,
		FirstKeptEntryID: prep.FirstKeptEntryID,
		TokensBefore:     prep.TokensBefore,
		Usage:            &totalUsage,
		Details:          details,
	}, nil
}

// SummarizeBranch summarizes abandoned branch entries when navigating/forking the session tree.
func SummarizeBranch(ctx context.Context, abandoned []session.Entry, opts Options) (string, *ai.Usage, Details, error) {
	var msgs []ai.Message
	ops := newFileOps()
	for _, e := range abandoned {
		for _, m := range session.EntryToContextMessages(e) {
			if m.Role != ai.RoleSystem {
				msgs = append(msgs, m)
				extractFileOpsFromMsg(m, &ops)
			}
		}
	}
	details := computeFileLists(ops)
	if len(msgs) == 0 {
		return "(empty branch)", &ai.Usage{}, details, nil
	}
	convText := SerializeConversation(msgs)
	prompt := fmt.Sprintf("<conversation>\n%s\n</conversation>\n\n%s", convText, summarizationPrompt)
	if opts.CustomInstructions != "" {
		prompt += "\n\nAdditional focus: " + opts.CustomInstructions
	}
	txt, u, err := runSingleSummaryCall(ctx, prompt, opts)
	if err != nil {
		return "", nil, Details{}, err
	}
	txt += formatFileOperations(details)
	return txt, &u, details, nil
}

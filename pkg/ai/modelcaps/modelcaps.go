// Package modelcaps answers what a model can do from its ID alone: image input, reasoning,
// context window, output limit and price. It gives custom and discovered models accurate
// defaults when their provider does not describe them.
//
// The matching approach is adapted from Alma (MIT), Copyright (c) 2025-2026 yetone. The embedded
// table is generated from models.dev (MIT), Copyright (c) 2025 models.dev.
//
// This package must not import pi-go/pkg/ai, which depends on it.
package modelcaps

import (
	_ "embed"
	"encoding/json"
	"regexp"
	"sort"
	"strings"
	"sync"
)

// Cost is a price in USD per million tokens.
type Cost struct {
	Input, Output, CacheRead, CacheWrite float64
}

// CostTier replaces the base price for prompts of more than InputTokensAbove tokens.
type CostTier struct {
	InputTokensAbove int
	Cost
}

// Caps describes a model. Zero limits, and a false HasCost, mean unknown.
type Caps struct {
	Vision        bool
	Reasoning     bool
	Efforts       []string // reasoning effort values the vendor's own API accepts, if known
	ContextWindow int
	MaxTokens     int
	// Cost is the vendor's list price, given only when the exact model is known.
	HasCost bool
	Cost    Cost
	Tiers   []CostTier
}

//go:embed data/models.json
var rawTable []byte

type tableEntry struct {
	Context   int          `json:"c"`
	Output    int          `json:"o"`
	Vision    int          `json:"v"`
	Reasoning int          `json:"r"`
	Efforts   []string     `json:"e"`
	Cost      *[4]float64  `json:"$"`
	Tiers     [][5]float64 `json:"t"`
}

func (e tableEntry) caps() Caps {
	c := Caps{
		Vision:        e.Vision == 1,
		Reasoning:     e.Reasoning == 1,
		Efforts:       e.Efforts,
		ContextWindow: e.Context,
		MaxTokens:     e.Output,
	}
	if e.Cost != nil {
		c.HasCost = true
		c.Cost = Cost{e.Cost[0], e.Cost[1], e.Cost[2], e.Cost[3]}
	}
	for _, t := range e.Tiers {
		c.Tiers = append(c.Tiers, CostTier{int(t[0]), Cost{t[1], t[2], t[3], t[4]}})
	}
	return c
}

type catalog struct {
	models map[string]tableEntry
	byLen  []string // longest first
}

var table = sync.OnceValue(func() catalog {
	var raw map[string]tableEntry
	if err := json.Unmarshal(rawTable, &raw); err != nil {
		panic("modelcaps: embedded table: " + err.Error())
	}
	c := catalog{models: make(map[string]tableEntry, len(raw))}
	for id, e := range raw {
		n := normalize(id)
		// Several spellings can normalize to one ID; prefer the entry that carries a price.
		if prev, ok := c.models[n]; !ok || (prev.Cost == nil && e.Cost != nil) || (n == id && e.Cost != nil) {
			c.models[n] = e
		}
	}
	for id := range c.models {
		c.byLen = append(c.byLen, id)
	}
	sort.Slice(c.byLen, func(i, j int) bool {
		a, b := c.byLen[i], c.byLen[j]
		return len(a) > len(b) || (len(a) == len(b) && a < b)
	})
	return c
})

var (
	bedrockPrefix = regexp.MustCompile(`^(?:[a-z]{2,6}\.)?(?:anthropic|meta|amazon|mistral|deepseek|qwen|openai|moonshotai|minimax|zai)\.`)
	dateSuffix    = regexp.MustCompile(`[-@](?:20\d{6}|20\d{2}-\d{2}-\d{2})$`)
	dottedVersion = regexp.MustCompile(`(\d)\.(\d)`)
)

// normalize reduces the ways hosts spell one model ("us.anthropic.claude-opus-4-5-20251101-v1:0",
// "anthropic/claude-opus-4.5") to a single form.
func normalize(id string) string {
	id = strings.ToLower(strings.TrimSpace(id))
	if i := strings.LastIndexByte(id, '/'); i >= 0 {
		id = id[i+1:]
	}
	id, _, _ = strings.Cut(id, ":")
	id = bedrockPrefix.ReplaceAllString(id, "")
	id = strings.TrimSuffix(id, "-v1")
	id = dateSuffix.ReplaceAllString(id, "")
	if strings.Contains(id, "claude") {
		id = dottedVersion.ReplaceAllString(id, "$1-$2")
	}
	return id
}

func alnum(b byte) bool { return b >= 'a' && b <= 'z' || b >= '0' && b <= '9' }
func digit(b byte) bool { return b >= '0' && b <= '9' }

// continuesVersion reports whether rest, the text after a matched ID, makes it a different
// version: "gpt-5" is not in "gpt-5.7", nor "claude-opus-4" in "claude-opus-4-9".
func continuesVersion(rest string) bool {
	if len(rest) < 2 || (rest[0] != '.' && rest[0] != '-') || !digit(rest[1]) {
		return false
	}
	if rest[0] == '.' {
		return true
	}
	n := 1
	for n < len(rest) && digit(rest[n]) {
		n++
	}
	return n <= 3 && (n == len(rest) || !alnum(rest[n])) // longer numbers are dates
}

// contains reports whether id holds known as a whole name.
func contains(id, known string) bool {
	for from := 0; ; {
		i := strings.Index(id[from:], known)
		if i < 0 {
			return false
		}
		i += from
		end := i + len(known)
		if (i == 0 || !alnum(id[i-1])) && (end == len(id) || !alnum(id[end])) && !continuesVersion(id[end:]) {
			return true
		}
		from = i + 1
	}
}

type family struct {
	re        *regexp.Regexp
	context   int
	output    int
	vision    bool
	reasoning bool
}

// families covers retired models and unlisted versions, first match wins. Order matters.
var families = []family{
	{regexp.MustCompile(`claude-3-7`), 200_000, 64_000, true, true},
	{regexp.MustCompile(`claude-3-5`), 200_000, 8_192, true, false},
	{regexp.MustCompile(`claude-3|claude-(?:haiku|sonnet|opus)-3`), 200_000, 4_096, true, false},
	{regexp.MustCompile(`claude-opus-4(?:-[01])?$`), 200_000, 32_000, true, true},
	{regexp.MustCompile(`claude-(?:haiku|sonnet|opus|fable|mythos)`), 200_000, 64_000, true, true},
	{regexp.MustCompile(`(?:^|[^a-z0-9])o1-mini`), 128_000, 65_536, false, true},
	{regexp.MustCompile(`(?:^|[^a-z0-9])o3-mini`), 200_000, 100_000, false, true},
	{regexp.MustCompile(`(?:^|[^a-z0-9])o[134](?:$|[^a-z0-9])`), 200_000, 100_000, true, true},
	{regexp.MustCompile(`gpt-4o|gpt-4-vision|gpt-4-turbo`), 128_000, 4_096, true, false},
	{regexp.MustCompile(`gpt-4\.1`), 1_047_576, 32_768, true, false},
	{regexp.MustCompile(`gpt-4-32k`), 32_768, 8_192, false, false},
	{regexp.MustCompile(`gpt-4(?:$|-)`), 8_192, 4_096, false, false},
	{regexp.MustCompile(`gpt-3\.5`), 16_385, 4_096, false, false},
	{regexp.MustCompile(`gpt-(?:[5-9]|[1-9]\d)`), 400_000, 128_000, true, true},
	{regexp.MustCompile(`gemini-(?:1\.5|2\.0)`), 1_048_576, 8_192, true, false},
	{regexp.MustCompile(`gemini-(?:2\.5|[3-9])`), 1_048_576, 65_536, true, true},
	{regexp.MustCompile(`gemma-?[3-9]`), 128_000, 8_192, true, false},
	{regexp.MustCompile(`grok-4-fast|grok-4-1-fast|grok-4\.1-fast`), 2_000_000, 30_000, true, true},
	{regexp.MustCompile(`grok-[4-9]`), 256_000, 64_000, true, true},
	{regexp.MustCompile(`grok-code`), 256_000, 10_000, false, true},
	{regexp.MustCompile(`grok-3-mini`), 131_072, 8_192, false, true},
	{regexp.MustCompile(`grok-[23]`), 131_072, 8_192, false, false},
	{regexp.MustCompile(`deepseek-(?:r1|reasoner)`), 128_000, 32_768, false, true},
	{regexp.MustCompile(`deepseek-(?:v[23]|chat|coder)`), 128_000, 8_192, false, false},
	{regexp.MustCompile(`llama-?4`), 1_000_000, 16_384, true, false},
	{regexp.MustCompile(`llama-?3\.2.*vision`), 128_000, 8_192, true, false},
	{regexp.MustCompile(`llama-?3\.[1-3]`), 128_000, 8_192, false, false},
	{regexp.MustCompile(`qwq`), 131_072, 32_768, false, true},
	{regexp.MustCompile(`kimi-k2-thinking`), 262_144, 262_144, false, true},
	{regexp.MustCompile(`kimi-k2`), 262_144, 16_384, false, false},
}

var (
	visionName = regexp.MustCompile(`vision|pixtral|qwen[\w.-]*vl|(?:^|-)vl(?:-|$)|omni|glm-[\d.]+v|doubao[\w.-]*seed|internvl|llava|minicpm-v|mistral-(?:small|medium)-3`)
	// notReasoning must win over reasoningName: "grok-4-fast-non-reasoning" contains both.
	notReasoning  = regexp.MustCompile(`(?:non|no|without)[-_ ]?(?:reasoning|thinking)`)
	reasoningName = regexp.MustCompile(`(?:^|[^a-z0-9])(?:reasoning|reasoner|thinking|r1)(?:$|[^a-z0-9])`)
)

// Lookup describes the model with this ID, in any common spelling. It returns false when
// nothing at all can be said about it.
func Lookup(id string) (Caps, bool) {
	n := normalize(id)
	if n == "" {
		return Caps{}, false
	}
	caps, found := lookupListed(n)
	if !found {
		for _, f := range families {
			if f.re.MatchString(n) {
				caps, found = Caps{Vision: f.vision, Reasoning: f.reasoning, ContextWindow: f.context, MaxTokens: f.output}, true
				break
			}
		}
	}
	if !found && visionName.MatchString(n) {
		caps.Vision, found = true, true
	}
	if notReasoning.MatchString(n) {
		caps.Reasoning, caps.Efforts, found = false, nil, true
	} else if reasoningName.MatchString(n) {
		caps.Reasoning, found = true, true
	}
	return caps, found
}

func lookupListed(n string) (Caps, bool) {
	t := table()
	if e, ok := t.models[n]; ok {
		return e.caps(), true
	}
	for _, known := range t.byLen {
		if contains(n, known) {
			c := t.models[known].caps()
			// A derivative ("acme-gpt-4o-turbo") shares abilities, not necessarily a price.
			c.HasCost, c.Cost, c.Tiers = false, Cost{}, nil
			return c, true
		}
	}
	return Caps{}, false
}

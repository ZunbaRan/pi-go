package anthropic

import (
	"regexp"
	"strconv"
	"strings"
)

// thinkingOff says how a model is asked not to think.
type thinkingOff int

const (
	offByOmission   thinkingOff = iota // thinks only when asked to
	offDisabled                        // {"type":"disabled"}
	offBetweenTools                    // {"type":"between_tools"}
	offNever                           // always thinks; low effort is the closest setting
)

// modelRules captures what a model accepts where Claude generations differ.
type modelRules struct {
	claude       bool
	adaptive     bool // adaptive thinking with an effort, instead of a token budget
	off          thinkingOff
	xhigh        bool // accepts effort "xhigh"
	sampling     bool // accepts temperature, top_p and top_k
	forcedTool   bool // accepts tool_choice "any" and "tool"
	bindsHistory bool // rejects thinking blocks replayed after an edited history
}

// The minor version has at most two digits, so a date ("claude-sonnet-4-20250514") is not one.
var claudeVersion = regexp.MustCompile(`claude-(opus|sonnet|haiku|fable|mythos)-(\d{1,2})(?:[-.](\d{1,2}))?(?:$|[^\d])`)

func rulesFor(modelID string) modelRules {
	id := strings.ToLower(modelID)
	if !strings.Contains(id, "claude") {
		// Compatible hosts (Kimi and others) implement the original budget-based protocol.
		return modelRules{sampling: true, forcedTool: true}
	}
	legacy := modelRules{claude: true, sampling: true, forcedTool: true}
	if regexp.MustCompile(`claude-(?:[1-3](?:[-.]|$)|instant)`).MatchString(id) {
		return legacy
	}
	// Unrecognized names ("claude-opus-latest") are taken to be the newest generation.
	newest := modelRules{claude: true, adaptive: true, off: offNever, xhigh: true, bindsHistory: true}
	m := claudeVersion.FindStringSubmatch(id)
	if m == nil {
		return newest
	}
	major, _ := strconv.Atoi(m[2])
	minor, _ := strconv.Atoi(m[3])
	v := major*100 + minor
	if v < 406 || (m[1] == "haiku" && v < 505) {
		return legacy
	}
	r := modelRules{claude: true, adaptive: true, xhigh: v >= 407, sampling: v < 407, forcedTool: v < 505, bindsHistory: v >= 505}
	switch m[1] {
	case "fable", "mythos":
		r.off, r.forcedTool, r.bindsHistory = offNever, v < 501, v >= 501
	case "haiku":
		r.off, r.forcedTool = offDisabled, true
	case "sonnet":
		switch {
		case v >= 506:
			r.off = offNever
		case v == 505:
			r.off = offBetweenTools
		default:
			r.off = offDisabled
		}
	default:
		r.off = offDisabled
		if v >= 505 {
			r.off = offNever
		}
	}
	return r
}

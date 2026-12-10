package ai

import "context"

const (
	// VirtualModelAPI marks catalog entries backed by a VirtualModelDefinition router.
	VirtualModelAPI = "pi-virtual"
	// VirtualModelStateEntry is the custom session entry type storing router state on a branch.
	VirtualModelStateEntry = "pi.virtual-model-state"
)

// ModelRouteReason describes why a virtual model is routing a request
// (matching @earendil-works/pi-coding-agent/core/virtual-models).
type ModelRouteReason string

const (
	RouteReasonUser         ModelRouteReason = "user"
	RouteReasonContinuation ModelRouteReason = "continuation"
	RouteReasonRetry        ModelRouteReason = "retry"
	RouteReasonDirect       ModelRouteReason = "direct"
)

// PreviousPhysicalRoute describes the latest successful physical model response in history.
type PreviousPhysicalRoute struct {
	Model         Model
	ThinkingLevel ThinkingLevel
}

// FailedPhysicalRoute describes the failed attempt preceding an automatic retry.
type FailedPhysicalRoute struct {
	Model         Model
	ThinkingLevel ThinkingLevel
	Message       Message
}

// ModelRouteRequest is passed to VirtualModelDefinition.Route before streaming.
type ModelRouteRequest struct {
	Model         Model
	ThinkingLevel ThinkingLevel
	Reason        ModelRouteReason
	Previous      *PreviousPhysicalRoute
	Failed        *FailedPhysicalRoute
	State         any
	Messages      []Message
}

// ModelRoute is the physical model and thinking level chosen for a single request.
type ModelRoute struct {
	Model         Model
	ThinkingLevel ThinkingLevel
	State         any
	HasNewState   bool
}

// VirtualModelStateData is persisted in a "pi.virtual-model-state" custom session entry.
type VirtualModelStateData struct {
	Provider string `json:"provider"`
	ModelID  string `json:"modelId"`
	State    any    `json:"state"`
}

// VirtualModelDefinition registers a dynamic router catalog entry under Provider
// (matching Pi 1.9 VirtualModelDefinition).
type VirtualModelDefinition struct {
	Provider       string
	ID             string
	Name           string
	Label          string
	Rank           int
	ThinkingLevels []ThinkingLevel
	Reasoning      bool
	Input          []string
	ContextWindow  int
	MaxTokens      int
	Route          func(ctx context.Context, req ModelRouteRequest) (ModelRoute, error)
}

// ToCatalogModel converts d into a catalog Model with API == VirtualModelAPI.
func (d VirtualModelDefinition) ToCatalogModel() Model {
	name := d.Name
	if name == "" {
		name = d.ID
	}
	in := d.Input
	if len(in) == 0 {
		in = []string{"text"}
	}
	reasoning := d.Reasoning
	if len(d.ThinkingLevels) > 0 {
		for _, lvl := range d.ThinkingLevels {
			if lvl != ThinkingOff {
				reasoning = true
				break
			}
		}
	}
	return Model{
		ID:            d.ID,
		Name:          name,
		Label:         d.Label,
		Rank:          d.Rank,
		API:           VirtualModelAPI,
		Provider:      d.Provider,
		Reasoning:     reasoning,
		Input:         append([]string(nil), in...),
		ContextWindow: d.ContextWindow,
		MaxTokens:     d.MaxTokens,
	}
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

// Package llm is goose's neutral model of a call, its answer and its cost.
package llm

import (
	"encoding/json"
	"strings"
	"time"
)

type Role string

const (
	RoleSystem    Role = "system"
	RoleDeveloper Role = "developer"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

type Message struct {
	Role    Role
	Name    string
	Content []Part
	Cache   *CacheHint
}

type CacheHint struct {
	TTL time.Duration
}

type Tool struct {
	Name         string
	Description  string
	Schema       json.RawMessage
	OutputSchema json.RawMessage
	Strict       bool
	Cache        *CacheHint
}

func StrictTools(tools []Tool) bool {
	for _, t := range tools {
		if t.Strict {
			return true
		}
	}
	return false
}

func ToolStrictness(provider string) Diagnostic {
	return Diagnostic{
		Code: DropToolDefinition, Class: ClassCapability, Stage: StageRequest,
		Severity: SeverityLoss, Provider: provider, Field: "strict",
		Detail: "this backend cannot be told to bind the model to a tool's schema, so the schema is a suggestion here",
	}
}

type MCPServer struct {
	Name          string
	URL           string
	Connector     string
	Description   string
	Token         string
	Headers       map[string]string
	AllowedTools  []string
	DeniedTools   []string
	ReadOnly      bool
	Approval      MCPApproval
	ApprovalTools []string
	Enabled       *bool
	DeferLoading  *bool
}

// cloneNames keeps an empty list distinct from an absent one. A list naming
// nothing is a setting, and append to a nil slice would hand it back as none.
func cloneNames(names []string) []string {
	if names == nil {
		return nil
	}
	return append([]string{}, names...)
}

func (s MCPServer) NeedsApproval() bool {
	switch s.Approval {
	case MCPApprovalAlways:
		return true
	case MCPApprovalNever:
		// A named list exempts what it names, so anything it leaves out still
		// waits; a bare "never" names no list and exempts everything.
		return s.ApprovalTools != nil
	default:
		return false
	}
}

type MCPApproval string

const (
	MCPApprovalDefault MCPApproval = ""
	MCPApprovalNever   MCPApproval = "never"
	MCPApprovalAlways  MCPApproval = "always"
)

type ToolMode string

const (
	ToolAuto     ToolMode = "auto"
	ToolNone     ToolMode = "none"
	ToolRequired ToolMode = "required"
	ToolSpecific ToolMode = "specific"
)

type ToolChoice struct {
	Mode ToolMode
	Name string
	// Among, for a required call, is the tools it may be among where the
	// caller narrowed it to some of them; empty, it may be any.
	Among []string
}

type ThinkingConfig struct {
	Enabled bool
	Budget  int
	// Adaptive is Anthropic's mode by name: the model sizes its own thinking,
	// and that vendor's current models take no budget at all. Budget is -1
	// beside it, for a backend whose only way of saying so is a dynamic budget.
	Adaptive bool
	// Hidden asks for thinking without the thoughts being handed back, as
	// Gemini does unless it is asked to show them. A backend that cannot hide
	// them shows them.
	Hidden bool
	// Display is how a caller on Anthropic's wire asked for the thoughts to
	// be handed back, by that vendor's name for it; empty, it named none.
	Display string
	// Implied says it was read from an effort alone, on a wire where asking
	// for one is asking for reasoning, rather than asked for itself. A model
	// that cannot think refuses to be asked to, so a backend that cannot tell
	// whether its model thinks does not switch thinking on for this alone.
	Implied bool
}

type Effort string

const (
	EffortNone    Effort = ""
	EffortMinimal Effort = "minimal"
	EffortLow     Effort = "low"
	EffortMedium  Effort = "medium"
	EffortHigh    Effort = "high"
)

type ResponseFormat struct {
	Type   string
	Name   string
	Schema json.RawMessage
	Strict bool
}

type Request struct {
	Model       string
	System      []Part
	Messages    []Message
	SystemCache *CacheHint

	Tools         []Tool
	ToolChoice    *ToolChoice
	MCPServers    []MCPServer
	ParallelTools *bool

	MaxOutputTokens  *int
	Temperature      *float64
	TopP             *float64
	TopK             *int
	Seed             *int64
	Stop             []string
	Candidates       int
	FrequencyPenalty *float64
	PresencePenalty  *float64

	Thinking       *ThinkingConfig
	Effort         Effort
	ResponseFormat *ResponseFormat

	Metadata map[string]string

	Extra     map[string]json.RawMessage
	ExtraFrom string
	// Betas are the vendor feature flags the caller asked for, such as
	// Anthropic's anthropic-beta values. A backend of that vendor sends them
	// beside its own, and any other has nothing to send them to.
	Betas []string
}

func (r *Request) Clone() *Request {
	if r == nil {
		return nil
	}
	c := *r
	c.System = CloneParts(r.System)
	if r.Messages != nil {
		c.Messages = make([]Message, len(r.Messages))
		for i, m := range r.Messages {
			m.Content = CloneParts(m.Content)
			if m.Cache != nil {
				h := *m.Cache
				m.Cache = &h
			}
			c.Messages[i] = m
		}
	}
	if r.Tools != nil {
		c.Tools = make([]Tool, len(r.Tools))
		for i, t := range r.Tools {
			t.Schema = append(json.RawMessage(nil), t.Schema...)
			t.OutputSchema = append(json.RawMessage(nil), t.OutputSchema...)
			if t.Cache != nil {
				h := *t.Cache
				t.Cache = &h
			}
			c.Tools[i] = t
		}
	}
	if r.MCPServers != nil {
		c.MCPServers = make([]MCPServer, len(r.MCPServers))
		for i, m := range r.MCPServers {
			m.AllowedTools = cloneNames(m.AllowedTools)
			m.DeniedTools = cloneNames(m.DeniedTools)
			m.ApprovalTools = cloneNames(m.ApprovalTools)
			m.Enabled = clonePtr(m.Enabled)
			m.DeferLoading = clonePtr(m.DeferLoading)
			if m.Headers != nil {
				h := make(map[string]string, len(m.Headers))
				for k, v := range m.Headers {
					h[k] = v
				}
				m.Headers = h
			}
			c.MCPServers[i] = m
		}
	}
	c.SystemCache = clonePtr(r.SystemCache)
	c.ToolChoice = clonePtr(r.ToolChoice)
	c.MaxOutputTokens = clonePtr(r.MaxOutputTokens)
	c.Temperature = clonePtr(r.Temperature)
	c.TopP = clonePtr(r.TopP)
	c.TopK = clonePtr(r.TopK)
	c.Seed = clonePtr(r.Seed)
	c.FrequencyPenalty = clonePtr(r.FrequencyPenalty)
	c.PresencePenalty = clonePtr(r.PresencePenalty)
	c.Thinking = clonePtr(r.Thinking)
	c.Stop = append([]string(nil), r.Stop...)
	c.Betas = append([]string(nil), r.Betas...)
	if r.ResponseFormat != nil {
		f := *r.ResponseFormat
		f.Schema = append(json.RawMessage(nil), r.ResponseFormat.Schema...)
		c.ResponseFormat = &f
	}
	if r.Metadata != nil {
		c.Metadata = make(map[string]string, len(r.Metadata))
		for k, v := range r.Metadata {
			c.Metadata[k] = v
		}
	}
	if r.Extra != nil {
		c.Extra = make(map[string]json.RawMessage, len(r.Extra))
		for k, v := range r.Extra {
			c.Extra[k] = append(json.RawMessage(nil), v...)
		}
	}
	return &c
}

func clonePtr[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func Ptr[T any](v T) *T { return &v }

func (r *Request) SystemAndMessages() ([]Part, []Message) {
	if r == nil {
		return nil, nil
	}
	msgs := r.Messages
	lead := 0
	for lead < len(msgs) && (msgs[lead].Role == RoleSystem || msgs[lead].Role == RoleDeveloper) {
		lead++
	}
	if lead == 0 {
		return r.System, msgs
	}
	system := make([]Part, 0, len(r.System)+lead)
	system = append(system, r.System...)
	for _, m := range msgs[:lead] {
		system = append(system, m.Content...)
	}
	return system, msgs[lead:]
}

// SystemText is the system prompt as one text, for a field that takes it so:
// the texts of the system prompt and of each system or developer turn leading
// the conversation, a blank line between one's and the next's, since written
// straight after each other two turns' words would run together.
func (r *Request) SystemText() string {
	if r == nil {
		return ""
	}
	var b strings.Builder
	add := func(parts []Part) {
		text := TextOf(parts)
		if text == "" {
			return
		}
		if b.Len() > 0 {
			b.WriteString("\n\n")
		}
		b.WriteString(text)
	}
	add(r.System)
	for _, m := range r.Messages {
		if m.Role != RoleSystem && m.Role != RoleDeveloper {
			break
		}
		add(m.Content)
	}
	return b.String()
}

const (
	FieldTemperature      = "temperature"
	FieldTopP             = "top_p"
	FieldTopK             = "top_k"
	FieldSeed             = "seed"
	FieldStop             = "stop"
	FieldFrequencyPenalty = "frequency_penalty"
	FieldPresencePenalty  = "presence_penalty"
	FieldMaxOutputTokens  = "max_output_tokens"
	FieldParallelTools    = "parallel_tool_calls"
)

func UnsentSampling(req *Request, provider string, sent ...string) Diagnostics {
	if req == nil {
		return nil
	}
	carried := map[string]bool{}
	for _, name := range sent {
		carried[name] = true
	}
	set := []struct {
		name string
		on   bool
	}{
		{FieldTemperature, req.Temperature != nil},
		{FieldTopP, req.TopP != nil},
		{FieldTopK, req.TopK != nil},
		{FieldSeed, req.Seed != nil},
		{FieldStop, len(req.Stop) > 0},
		{FieldFrequencyPenalty, req.FrequencyPenalty != nil},
		{FieldPresencePenalty, req.PresencePenalty != nil},
		{FieldMaxOutputTokens, req.MaxOutputTokens != nil},
		{FieldParallelTools, req.ParallelTools != nil},
	}
	var out Diagnostics
	for _, f := range set {
		if !f.on || carried[f.name] {
			continue
		}
		out = append(out, Diagnostic{
			Code: DropExtraField, Class: ClassCapability, Stage: StageRequest,
			Severity: SeverityInfo, Provider: provider, Field: f.name,
			Detail: "this backend has no field for this setting, so it was not sent",
		})
	}
	return out
}

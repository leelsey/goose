// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package goose

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strings"

	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
)

// negotiate fits an attempt to what its backend can take. A link that would
// have to strip the tools a request offers is reached only once every link
// that carries them has been tried, so stripping them here is the chain's last
// resort rather than its first.
func negotiate(a *llm.Attempt, caps llm.Capabilities) error {
	req := a.Request
	var fatal llm.Diagnostics
	fail := func(d llm.Diagnostic) {
		fatal = append(fatal, d)
		a.Note(d)
	}

	if req.Candidates > 1 && req.Candidates > caps.MaxCandidates() {
		fail(llm.Diagnostic{
			Code: llm.CapCandidatesOne, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityFatal, Provider: a.Provider, Model: a.Model,
			Count:  req.Candidates,
			Detail: "this backend returns one completion; answering with one would deliver a fraction of what was asked for and bill for it",
		})
	}

	if !caps.ImageIn && hasImage(req) {
		fail(llm.Diagnostic{
			Code: llm.DropImage, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityFatal, Provider: a.Provider, Model: a.Model,
			Detail: "this backend cannot read an image, and answering without one answers a different question",
		})
	} else if img := unreadableImage(req, caps.ImageTypes); img != "" {
		fail(llm.Diagnostic{
			Code: llm.DropImage, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityFatal, Provider: a.Provider, Model: a.Model,
			Detail: "this backend cannot read " + img + ", and answering without it answers a different question",
		})
	}
	if file, found := unreadableFile(req, caps); found {
		fail(llm.Diagnostic{
			Code: llm.DropFile, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityFatal, Provider: a.Provider, Model: a.Model,
			Detail: "this backend cannot read " + file + ", and answering without it answers a different question",
		})
	}

	if !caps.ToolResults && hasToolResult(req) {
		fail(llm.Diagnostic{
			Code: llm.DropToolResult, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityFatal, Provider: a.Provider, Model: a.Model,
			Detail: "this backend takes no tool results, and a history whose tool calls went unanswered is a different conversation",
		})
	}

	if caps.Tools && len(a.Tools) > 0 && a.Renders.Declared() && !a.Renders.ToolCalls {
		fail(llm.Diagnostic{
			Code: llm.DropToolCall, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityFatal, Provider: a.Provider, Model: a.Model, Format: a.Format,
			Detail: "this format has no field for a tool call, so a tool the model reached for could not be reported back",
		})
	}

	if unheld(req, caps) {
		detail := "the caller insists on a tool call, and the tools it could be made with do not reach this backend"
		if forced(req.ToolChoice) && !caps.ToolChoice && offerOf(req).keptBy(caps, req.ExtraFrom).any() {
			detail = "the caller insists on a tool call, and this backend cannot be told to make one"
		}
		fail(llm.Diagnostic{
			Code: llm.DropToolDefinition, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityFatal, Provider: a.Provider, Model: a.Model,
			Count: len(req.Tools), Field: "tool_choice",
			Detail: detail,
		})
	}

	if max := caps.MaxInputBytes; max > 0 {
		if n := approxBytes(req); n > max {
			fail(llm.Diagnostic{
				Code: llm.PolicyBodyTooLarge, Class: llm.ClassPolicy, Stage: llm.StagePlan,
				Severity: llm.SeverityFatal, Provider: a.Provider, Model: a.Model, Count: int(n),
				Detail: "the request is larger than this backend accepts, and sending it would be paid for and refused",
			})
		}
	}

	if len(fatal) > 0 {
		e := llm.AsError(llm.LossPolicy{}.Check(fatal))
		if e == nil {
			e = &llm.Error{Kind: llm.KindUnsupported, Message: fatal[0].Detail}
		}
		e.Kind = llm.KindUnsupported
		e.Provider = a.Provider
		e.Model = a.Model
		e.Diagnostics = fatal
		e.Sent = false
		e.Retryable = true
		return e
	}

	if !a.Credential.Empty() && !credentialTravels(a, caps) {
		a.Note(llm.Diagnostic{
			Code: llm.PolicyKeyWithheld, Class: llm.ClassPolicy, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider,
			Detail: "the caller's own credential was minted for another backend, so this attempt uses the operator's",
		})
		a.Credential = llm.Credential{}
	}

	if len(req.Tools) > 0 && !caps.Tools {
		a.Note(llm.Diagnostic{
			Code: llm.DropToolDefinition, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Count: len(req.Tools),
			Detail: "this backend takes no tool definitions, so the model answered without the tools it was offered",
		})
		req.Tools = nil
		a.Tools = nil
	}
	if len(req.MCPServers) > 0 && !caps.MCPServers {
		a.Note(llm.Diagnostic{
			Code: llm.DropMCPServer, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Field: "mcp_servers",
			Count:  len(req.MCPServers),
			Detail: "this backend does not connect to a tool server of its own, so the model answered without the tools it was offered",
		})
		req.MCPServers = nil
	}
	// A tool server the backend dials is as much a tool as a definition is, and
	// a choice over its tools alone governs them the same.
	reached := offerOf(req).keptBy(caps, req.ExtraFrom).any()
	if req.ToolChoice != nil && (!caps.ToolChoice || !reached) {
		detail := "this backend does not honour a tool choice"
		if !reached {
			detail = "no tool reached this backend, so the tool choice had nothing to name"
		}
		a.Note(llm.Diagnostic{
			Code: llm.DropToolDefinition, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider, Field: "tool_choice",
			Detail: detail,
		})
		req.ToolChoice = nil
	}
	if tc := req.ToolChoice; tc != nil && len(tc.Among) > 0 && !caps.ToolChoiceAmong && outsideOf(a, tc.Among) {
		a.Note(llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Field: "tool_choice",
			Detail: "this backend asks a call of one named tool or of any, so the few it was narrowed to did not travel, and another it is offered may be called",
		})
	}
	if tc := req.ToolChoice; tc != nil && tc.Mode == llm.ToolSpecific && tc.Name == "" {
		a.Note(llm.Diagnostic{
			Code: llm.DropToolDefinition, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Field: "tool_choice",
			Detail: "the tool choice named no tool, so the backend was left to choose for itself",
		})
		req.ToolChoice = nil
	}
	if f := req.ResponseFormat; f != nil && f.Type == "" && len(f.Schema) == 0 {
		a.Note(llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider, Field: "response_format",
			Detail: "the response format named no type and carried no schema, so there was nothing to ask for",
		})
		req.ResponseFormat = nil
	}
	if req.ResponseFormat != nil && !caps.ResponseFormat {
		a.Note(llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Field: "response_format",
			Detail: "this backend cannot be asked for a structured answer, so the reply may not parse",
		})
		req.ResponseFormat = nil
	}
	if !caps.SystemPrompt && hasSystem(req) {
		foldSystem(req)
		a.Note(llm.Diagnostic{
			Code: llm.DropSystemPrompt, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider, Field: "system",
			Detail: "this backend has no system channel, so the prompt was folded into the conversation and is billed as fresh input every call",
		})
	}
	if caps.SystemPrompt && systemNamed(req) {
		a.Note(llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider, Field: "name",
			Detail: "the system turns a conversation leads with go as one system prompt, sent without a participant's name, so the name did not travel",
		})
	}
	if len(req.Extra) > 0 && !caps.Takes(req.ExtraFrom) {
		fields := make([]string, 0, len(req.Extra))
		for k := range req.Extra {
			fields = append(fields, k)
		}
		sort.Strings(fields)
		a.Note(llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Count: len(fields),
			Field:  named(fields),
			Detail: extraDetail(req.ExtraFrom, caps),
		})
		req.Extra = nil
	}
	fields, n, breakpoints := stripCarried(req, caps)
	if n > 0 {
		a.Note(llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Count: n, Field: fields,
			Detail: "what a vendor wrote beside a text or a file, such as citations, belongs to that vendor's wire, which is not the one this backend speaks",
		})
	}
	if breakpoints > 0 {
		a.Note(llm.Diagnostic{
			Code: llm.DropCacheHint, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Count: breakpoints,
			Detail: "a breakpoint a document carried on another vendor's wire has no place here",
		})
	}
	if req.Thinking != nil && !caps.Thinking {
		a.Note(llm.Diagnostic{
			Code: llm.DropThinking, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider, Field: "thinking",
			Detail: "this backend has no extended thinking to enable",
		})
		req.Thinking = nil
	}
	if req.Effort != "" && !caps.Effort {
		a.Note(llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider, Field: "reasoning_effort",
			Detail: "this backend has no effort setting",
		})
		req.Effort = ""
	}
	if n := stripSignatures(req, caps); n > 0 {
		detail := "another vendor minted this signature and this backend refuses one it cannot verify, so the part was replayed without it"
		if !caps.ThinkingSignatures {
			detail = "this backend cannot verify a signature, so the part was replayed without one"
		}
		a.Note(llm.Diagnostic{
			Code: llm.DropSignature, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Count: n, Detail: detail,
		})
	}
	if !caps.RedactedThinking && stripRedacted(req) {
		a.Note(llm.Diagnostic{
			Code: llm.DropThinking, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider,
			Detail: "this backend has no redacted thinking block, so the reasoning it stood for was dropped",
		})
	}
	if !caps.ToolErrors && hasFailedToolResult(req) {
		a.Note(llm.Diagnostic{
			Code: llm.DropToolError, Class: llm.ClassContent, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Field: "is_error",
			Detail: "this backend has no field marking a tool result as a failure, so only the text of the failure travelled",
		})
	}
	if !caps.ParallelTools && hasParallelTools(req) {
		a.Note(llm.Diagnostic{
			Code: llm.CapParallelTools, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider,
			Detail: "this backend issues one tool call at a time; a history that ran two together may not replay",
		})
	}
	if a.Session != "" && !caps.Sessions {
		a.Note(llm.Diagnostic{
			Code: llm.CapNoSessions, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider,
			Detail: "this backend has no session to resume, so the handle was not used",
		})
		a.Session = ""
	}
	if caps.CacheBreakpoints == 0 && hasCacheHint(req) {
		a.Note(llm.Diagnostic{
			Code: llm.CapCacheBreakpoint, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider,
			Detail: "this backend cannot express a cache breakpoint, so the whole prompt is billed fresh",
		})
		clearCacheHints(req)
	} else if dropped := trimCacheHints(req, caps); dropped > 0 {
		a.Note(llm.Diagnostic{
			Code: llm.DropCacheHint, Class: llm.ClassCapability, Stage: llm.StagePlan,
			Severity: llm.SeverityLoss, Provider: a.Provider, Count: dropped,
			Detail: "this backend takes a limited number of cache breakpoints, so the later ones were not sent",
		})
	}
	if caps.Usage.MultiTurn {
		a.Note(llm.Diagnostic{
			Code: llm.AcctMultiTurn, Class: llm.ClassAccounting, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider,
			Detail: "this backend runs several billed turns inside one call, so what it reports is their total rather than one turn's",
		})
	}
	if !caps.Usage.StreamUsage && a.Stream {
		a.Note(llm.Diagnostic{
			Code: llm.CapNoStreamUsage, Class: llm.ClassAccounting, Stage: llm.StagePlan,
			Severity: llm.SeverityInfo, Provider: a.Provider,
			Detail: "this backend reports no usage while streaming, so the call books as unmeasured",
		})
	}
	return nil
}

// forced says a tool choice leaves the model no answer but a tool call. One
// naming no tool is dropped as meaningless wherever it goes, so it forces
// nothing.
func forced(tc *llm.ToolChoice) bool {
	return tc != nil && (tc.Mode == llm.ToolRequired || tc.Mode == llm.ToolSpecific && tc.Name != "")
}

// An offer is what a request hands the model to act with: the tools goose
// models, the tool servers a backend dials for itself, and the tools that
// travel as written for the one wire that knows them.
type offer struct{ tools, servers, carried bool }

func offerOf(req *llm.Request) offer {
	_, carried := req.Extra["tools"]
	return offer{tools: len(req.Tools) > 0, servers: len(req.MCPServers) > 0, carried: carried}
}

// keptBy is what of the offer a backend takes as it stands.
func (o offer) keptBy(caps llm.Capabilities, extraFrom string) offer {
	return offer{
		tools:   o.tools && caps.Tools,
		servers: o.servers && caps.MCPServers,
		carried: o.carried && caps.Takes(extraFrom),
	}
}

func (o offer) any() bool { return o.tools || o.servers || o.carried }

// carries says a backend can take a request's tools as they stand and be held
// to the call it insists on, if it insists on one. Where the caller's format
// has no field for a tool call, none can: a backend that takes the tools is
// refused there, and one that strips them serves.
func carries(caps llm.Capabilities, req *llm.Request, renders llm.Renders) bool {
	o := offerOf(req)
	if o.tools && renders.Declared() && !renders.ToolCalls {
		return false
	}
	return o.keptBy(caps, req.ExtraFrom) == o && !unheld(req, caps)
}

// unheld says a request insists on a tool call this backend cannot be held to:
// it keeps none of the tools the call could be made with, or it cannot be told
// to make one. A choice that travels as written reaches only a backend that
// takes the wire it came from.
func unheld(req *llm.Request, caps llm.Capabilities) bool {
	if forced(req.ToolChoice) {
		o := offerOf(req)
		return o.any() && (!caps.ToolChoice || !o.keptBy(caps, req.ExtraFrom).any())
	}
	switch carriedChoice(req) {
	case llm.ToolRequired, llm.ToolSpecific:
		return !caps.Takes(req.ExtraFrom)
	}
	return false
}

// declined says the caller forbade a tool call, so a backend that strips the
// tools takes nothing the answer would have used.
func declined(req *llm.Request) bool {
	if req.ToolChoice != nil {
		return req.ToolChoice.Mode == llm.ToolNone
	}
	return carriedChoice(req) == llm.ToolNone
}

// carriedChoice reads a tool choice that travels as written beside the tools it
// governs, as the mode goose would have read it as: one that names a tool
// insists on that tool, and one that names a mode says which.
func carriedChoice(req *llm.Request) llm.ToolMode {
	raw, ok := req.Extra["tool_choice"]
	if !ok {
		return ""
	}
	var mode string
	if json.Unmarshal(raw, &mode) == nil {
		return llm.ToolMode(mode)
	}
	var named struct {
		Mode string `json:"mode"`
	}
	if json.Unmarshal(raw, &named) != nil {
		return ""
	}
	if named.Mode != "" {
		return llm.ToolMode(named.Mode)
	}
	return llm.ToolSpecific
}

func hasImage(req *llm.Request) bool {
	return firstPart(req, func(p llm.Part) bool { return p.Kind() == llm.KindImage }) != nil
}

// unreadableImage is the media type of the first image the request carries
// that is none of types, or empty when every one is. An empty list, or an
// image whose type nobody can tell, leaves it to the backend.
func unreadableImage(req *llm.Request, types []string) string {
	if len(types) == 0 {
		return ""
	}
	img, _ := firstPart(req, func(p llm.Part) bool {
		img, ok := p.(*llm.Image)
		if !ok {
			return false
		}
		mt := img.MediaType()
		return mt != "" && !slices.Contains(types, mt)
	}).(*llm.Image)
	if img == nil {
		return ""
	}
	return img.MediaType()
}

// unreadableFile is the media type of the first file the request carries that
// the backend does not read, or empty when it reads every one. A file whose
// type nobody can tell is one it cannot be shown to read.
func unreadableFile(req *llm.Request, caps llm.Capabilities) (string, bool) {
	f, _ := firstPart(req, func(p llm.Part) bool {
		f, ok := p.(*llm.File)
		return ok && !caps.TakesFile(f.MediaType())
	}).(*llm.File)
	if f == nil {
		return "", false
	}
	if mt := f.MediaType(); mt != "" {
		return mt, true
	}
	return "a file of a type nobody can tell", true
}

// firstPart is the first part in the request's turns that match accepts,
// looking in a tool's result as well as in each turn.
func firstPart(req *llm.Request, match func(llm.Part) bool) llm.Part {
	in := func(parts []llm.Part) llm.Part {
		for _, p := range parts {
			if match(p) {
				return p
			}
			if tr, ok := p.(*llm.ToolResult); ok {
				for _, q := range tr.Content {
					if match(q) {
						return q
					}
				}
			}
		}
		return nil
	}
	// A system prompt, and the system turns a conversation leads with, which
	// are sent as it, are not looked in: a backend that takes it as text leaves
	// what else it holds out and names it, whatever its type.
	_, msgs := req.SystemAndMessages()
	for _, m := range msgs {
		if p := in(m.Content); p != nil {
			return p
		}
	}
	return nil
}

func hasFailedToolResult(req *llm.Request) bool {
	for _, m := range req.Messages {
		for _, p := range m.Content {
			if tr, ok := p.(*llm.ToolResult); ok && tr.IsError {
				return true
			}
		}
	}
	return false
}

func hasCacheHint(req *llm.Request) bool {
	if req.SystemCache != nil {
		return true
	}
	for _, m := range req.Messages {
		if m.Cache != nil {
			return true
		}
	}
	for _, t := range req.Tools {
		if t.Cache != nil {
			return true
		}
	}
	return false
}

func credentialTravels(a *llm.Attempt, caps llm.Capabilities) bool {
	if a.Credential.Scheme != "" && caps.KeyScheme != "" {
		return a.Credential.Scheme == caps.KeyScheme
	}
	return a.Index == 0
}

func hasToolResult(req *llm.Request) bool {
	for _, m := range req.Messages {
		if llm.HasKind(m.Content, llm.KindToolResult) {
			return true
		}
	}
	return false
}

func hasSystem(req *llm.Request) bool {
	if len(req.System) > 0 {
		return true
	}
	for _, m := range req.Messages {
		if m.Role == llm.RoleSystem || m.Role == llm.RoleDeveloper {
			return true
		}
	}
	return false
}

// outsideOf says the attempt offers a tool a call was not narrowed to.
func outsideOf(a *llm.Attempt, among []string) bool {
	tools := a.Tools
	if len(tools) == 0 {
		tools = a.Request.Tools
	}
	narrowed := make(map[string]bool, len(among))
	for _, name := range among {
		narrowed[name] = true
	}
	return slices.ContainsFunc(tools, func(t llm.Tool) bool { return !narrowed[t.Name] })
}

// systemNamed says a system turn the conversation leads with names its
// participant.
func systemNamed(req *llm.Request) bool {
	for _, m := range req.Messages {
		if m.Role != llm.RoleSystem && m.Role != llm.RoleDeveloper {
			return false
		}
		if m.Name != "" {
			return true
		}
	}
	return false
}

// foldSystem turns every system turn into an ordinary one. A backend with no
// system channel has nowhere to put one wherever it stands, and leaving a turn
// behind while reporting it folded fails a caller who refuses the loss only
// after the call has been paid for. What a turn carried — its cache
// breakpoint — travels with it.
func foldSystem(req *llm.Request) {
	folded := make([]llm.Message, 0, len(req.Messages)+1)
	if len(req.System) > 0 {
		folded = append(folded, llm.Message{
			Role: llm.RoleUser, Content: req.System, Cache: req.SystemCache,
		})
	}
	req.System, req.SystemCache = nil, nil
	for _, m := range req.Messages {
		if m.Role == llm.RoleSystem || m.Role == llm.RoleDeveloper {
			m.Role = llm.RoleUser
		}
		folded = append(folded, m)
	}
	req.Messages = folded
}

// The keys are the caller's to name and the list is written to the ledger once
// for every link of a chain, so what it can cost is not the caller's to choose.
const maxNamedFields = 512

func named(fields []string) string {
	var b strings.Builder
	for i, f := range fields {
		sep := 0
		if i > 0 {
			sep = 1
		}
		if b.Len()+sep+len(f) > maxNamedFields {
			if i > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, "… and %d more", len(fields)-i)
			break
		}
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(f)
	}
	return b.String()
}

func hasParallelTools(req *llm.Request) bool {
	for _, m := range req.Messages {
		calls := 0
		for _, p := range m.Content {
			if p.Kind() == llm.KindToolUse {
				calls++
			}
		}
		if calls > 1 {
			return true
		}
	}
	return false
}

// stripSignatures takes off every signature the backend cannot verify, which is
// all of them where it verifies none and those another family minted where it
// does. One nobody attributed is left for the backend to judge. A part that
// held nothing but its signature goes with it, and so does the name a foreign
// backend gave a thinking block, which names nothing here either.
func stripSignatures(req *llm.Request, caps llm.Capabilities) int {
	n := 0
	for i := range req.Messages {
		kept := req.Messages[i].Content[:0]
		for _, p := range req.Messages[i].Content {
			sig, signer := wirecore.Signed(p)
			foreign := caps.ThinkingSignatures && signer != "" && caps.Signer != "" && signer != caps.Signer
			if sig == "" || caps.ThinkingSignatures && !foreign {
				kept = append(kept, p)
				continue
			}
			n++
			switch v := p.(type) {
			case *llm.Text:
				v.Signature, v.Signer = "", ""
				if v.Text == "" {
					continue
				}
			case *llm.Thinking:
				v.Signature, v.Signer = "", ""
				if foreign {
					v.ID = ""
				}
				if v.Text == "" && len(v.Redacted) == 0 && v.ID == "" {
					continue
				}
			case *llm.ToolUse:
				v.Signature, v.Signer = "", ""
			case *llm.Image:
				v.Signature, v.Signer = "", ""
			case *llm.File:
				v.Signature, v.Signer = "", ""
			}
			kept = append(kept, p)
		}
		req.Messages[i].Content = kept
	}
	return n
}

func stripRedacted(req *llm.Request) bool {
	found := false
	for i := range req.Messages {
		kept := req.Messages[i].Content[:0]
		for _, p := range req.Messages[i].Content {
			t, ok := p.(*llm.Thinking)
			if !ok || len(t.Redacted) == 0 {
				kept = append(kept, p)
				continue
			}
			found = true
			t.Redacted = nil
			if t.Text != "" {
				kept = append(kept, t)
			}
		}
		req.Messages[i].Content = kept
	}
	return found
}

func approxBytes(req *llm.Request) int64 {
	var n int64
	n += partBytes(req.System)
	for _, m := range req.Messages {
		n += int64(len(m.Name)) + partBytes(m.Content)
	}
	for _, t := range req.Tools {
		n += int64(len(t.Name) + len(t.Description) + len(t.Schema) + len(t.OutputSchema))
	}
	// Extras, tool servers and the settings beside the turns are the caller's
	// to size too, and a ceiling that does not weigh them is one a caller can
	// walk past.
	n += extraBytes(req.Extra)
	for _, s := range req.MCPServers {
		n += int64(len(s.Name) + len(s.URL) + len(s.Connector) + len(s.Description) + len(s.Token))
		for k, v := range s.Headers {
			n += int64(len(k) + len(v))
		}
		n += namesBytes(s.AllowedTools, s.DeniedTools, s.ApprovalTools)
	}
	for k, v := range req.Metadata {
		n += int64(len(k) + len(v))
	}
	if f := req.ResponseFormat; f != nil {
		n += int64(len(f.Type) + len(f.Name) + len(f.Schema))
	}
	if tc := req.ToolChoice; tc != nil {
		n += int64(len(tc.Name)) + namesBytes(tc.Among)
	}
	return n + namesBytes(req.Stop, req.Betas)
}

func extraBytes(extra map[string]json.RawMessage) int64 {
	var n int64
	for k, v := range extra {
		n += int64(len(k) + len(v))
	}
	return n
}

func namesBytes(lists ...[]string) int64 {
	var n int64
	for _, list := range lists {
		for _, name := range list {
			n += int64(len(name))
		}
	}
	return n
}

func partBytes(parts []llm.Part) int64 {
	var n int64
	for _, p := range parts {
		switch v := p.(type) {
		case *llm.Text:
			n += int64(len(v.Text)+len(v.Signature)) + extraBytes(v.Extra)
		case *llm.Thinking:
			n += int64(len(v.Text) + len(v.Signature) + len(v.Redacted))
		case *llm.ToolUse:
			n += int64(len(v.ID) + len(v.Name) + len(v.Args) + len(v.Signature))
		case *llm.ToolResult:
			n += int64(len(v.ID)+len(v.Name)) + partBytes(v.Content)
		case *llm.Image:
			n += int64(len(v.MIME)+len(v.Signature)) + int64(len(v.Data)+len(v.URL))*4/3
		case *llm.File:
			n += int64(len(v.MIME)+len(v.Name)+len(v.Signature)) + int64(len(v.Data)+len(v.URL))*4/3 + extraBytes(v.Extra)
		case *llm.Refusal:
			n += int64(len(v.Text))
		case *llm.Raw:
			n += int64(len(v.JSON))
		}
	}
	return n
}

func clearCacheHints(req *llm.Request) {
	req.SystemCache = nil
	for i := range req.Messages {
		req.Messages[i].Cache = nil
	}
	for i := range req.Tools {
		req.Tools[i].Cache = nil
	}
}

func trimCacheHints(req *llm.Request, caps llm.Capabilities) int {
	if caps.CacheBreakpoints <= 0 {
		return 0
	}
	left, dropped := caps.CacheBreakpoints, 0
	take := func(h **llm.CacheHint) {
		if *h == nil {
			return
		}
		if left > 0 {
			left--
			return
		}
		*h = nil
		dropped++
	}
	// A document keeps its own breakpoint where the backend writes it back,
	// and each spends the budget as a turn's does, where it stands; so does a
	// block carried as written to a backend on its wire, which sends its
	// breakpoint with it.
	documents := func(parts []llm.Part) {
		for _, p := range parts {
			files := []llm.Part{p}
			if tr, ok := p.(*llm.ToolResult); ok {
				files = tr.Content
			}
			for _, q := range files {
				if r, ok := q.(*llm.Raw); ok && caps.Takes(r.Vendor) && bytes.Contains(r.JSON, []byte(`"cache_control"`)) {
					var block map[string]json.RawMessage
					if json.Unmarshal(r.JSON, &block) != nil {
						continue
					}
					if marked, ok := block["cache_control"]; !ok || string(marked) == "null" {
						continue
					}
					if left > 0 {
						left--
						continue
					}
					delete(block, "cache_control")
					if b, err := json.Marshal(block); err == nil {
						r.JSON = b
						dropped++
					}
					continue
				}
				f, ok := q.(*llm.File)
				if !ok {
					continue
				}
				if _, marked := f.Extra["cache_control"]; !marked {
					continue
				}
				if left > 0 {
					left--
					continue
				}
				delete(f.Extra, "cache_control")
				dropped++
			}
		}
	}
	for i := range req.Tools {
		take(&req.Tools[i].Cache)
	}
	take(&req.SystemCache)
	for i := range req.Messages {
		documents(req.Messages[i].Content)
		take(&req.Messages[i].Cache)
	}
	return dropped
}

func extraDetail(from string, caps llm.Capabilities) string {
	if len(caps.Extensions) == 0 {
		return "this backend refuses request fields it does not know, so they were not sent"
	}
	if from == "" {
		return "these fields name no wire, so there is no backend they are known to be good for"
	}
	return "these fields belong to the " + from + " wire, which is not the one this backend speaks"
}

// stripCarried takes what a vendor wrote beside a text or a file off every
// one the backend would not take it on, and says which fields went and from
// how many. A cache breakpoint is a hint about cost rather than content, so it
// is counted apart, as a breakpoint the backend has no room for always is.
func stripCarried(req *llm.Request, caps llm.Capabilities) (fields string, n, breakpoints int) {
	gone := map[string]json.RawMessage{}
	drop := func(extra *map[string]json.RawMessage, from *string) {
		if len(*extra) == 0 || caps.Takes(*from) {
			return
		}
		content := false
		for k, raw := range *extra {
			if k == "cache_control" {
				breakpoints++
				continue
			}
			gone[k], content = raw, true
		}
		if content {
			n++
		}
		*extra, *from = nil, ""
	}
	one := func(p llm.Part) {
		switch v := p.(type) {
		case *llm.Text:
			drop(&v.Extra, &v.ExtraFrom)
		case *llm.File:
			drop(&v.Extra, &v.ExtraFrom)
		}
	}
	strip := func(parts []llm.Part) {
		for _, p := range parts {
			one(p)
			if tr, ok := p.(*llm.ToolResult); ok {
				for _, q := range tr.Content {
					one(q)
				}
			}
		}
	}
	strip(req.System)
	for _, m := range req.Messages {
		strip(m.Content)
	}
	return llm.ExtraFields(gone), n, breakpoints
}

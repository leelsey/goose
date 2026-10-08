// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package llm

import (
	"slices"
	"unicode/utf8"
)

type Severity int

const (
	SeverityInfo Severity = iota
	SeverityLoss
	SeverityFatal
)

func (s Severity) String() string {
	switch s {
	case SeverityInfo:
		return "info"
	case SeverityLoss:
		return "loss"
	case SeverityFatal:
		return "fatal"
	default:
		return "unknown"
	}
}

type Class string

const (
	ClassContent    Class = "content"
	ClassCapability Class = "capability"
	ClassAccounting Class = "accounting"
	ClassTransport  Class = "transport"
	ClassPolicy     Class = "policy"
)

type Stage string

const (
	StageDecode   Stage = "decode"
	StagePlan     Stage = "plan"
	StageRequest  Stage = "request"
	StageResponse Stage = "response"
	StageEncode   Stage = "encode"
)

type Diagnostic struct {
	Code     string   `json:"code"`
	Class    Class    `json:"class"`
	Stage    Stage    `json:"stage"`
	Severity Severity `json:"severity"`

	Provider string `json:"provider,omitempty"`
	Model    string `json:"model,omitempty"`
	Format   string `json:"format,omitempty"`
	Field    string `json:"field,omitempty"`
	Detail   string `json:"detail,omitempty"`
	Count    int    `json:"count,omitempty"`
}

const (
	DropThinking       = "drop.thinking"
	DropSignature      = "drop.signature"
	DropToolCall       = "drop.tool_call"
	DropToolResult     = "drop.tool_result"
	DropToolError      = "drop.tool_error"
	DropImage          = "drop.image"
	DropFile           = "drop.file"
	DropCandidate      = "drop.candidate"
	DropUnknownBlock   = "drop.unknown_block"
	DropRefusal        = "drop.refusal"
	DropSystemPrompt   = "drop.system_prompt"
	DropExtraField     = "drop.extra_field"
	DropCacheHint      = "drop.cache_hint"
	DropToolDefinition = "drop.tool_definition"
	DropMCPServer      = "drop.mcp_server"
	DropMessage        = "drop.message"

	CapNoStreamUsage    = "cap.no_stream_usage"
	CapNoSessions       = "cap.no_sessions"
	CapSessionElsewhere = "cap.session_elsewhere"
	CapCeilingRespelt   = "cap.ceiling_respelt"
	CapCeilingSupplied  = "cap.ceiling_supplied"
	// CapNoCount is a backend that cannot count tokens, on a token count.
	CapNoCount         = "cap.no_count"
	CapCacheBreakpoint = "cap.cache_breakpoint_budget"
	CapCandidatesOne   = "cap.candidates_one"
	CapParallelTools   = "cap.parallel_tools"
	CapNoModelList     = "cap.no_model_list"

	AcctRowDropped      = "acct.row_dropped"
	AcctTurnRestate     = "acct.turn_restated"
	AcctMultiTurn       = "acct.multi_turn"
	AcctFigureUncarried = "acct.figure_uncarried"

	WireFrameMalformed = "wire.frame_malformed"
	WireErrorInBody    = "wire.error_in_body"
	WireNoFinish       = "wire.no_finish_reason"
	WireBufferFull     = "wire.buffer_full"

	PolicyBodyTooLarge      = "policy.body_too_large"
	PolicySaturated         = "policy.saturated"
	PolicyBreakerOpen       = "policy.breaker_open"
	PolicyKeyWithheld       = "policy.client_key_withheld"
	PolicyPromptOnArgv      = "policy.prompt_on_argv"
	PolicyAgentUnrestricted = "policy.agent_unrestricted"
)

func Codes() []string {
	return []string{
		DropThinking, DropSignature, DropToolCall, DropToolResult, DropImage, DropFile,
		DropCandidate, DropUnknownBlock, DropRefusal, DropSystemPrompt, DropExtraField,
		DropCacheHint, DropToolDefinition, DropMCPServer, DropMessage, DropToolError,
		CapNoStreamUsage, CapNoSessions, CapSessionElsewhere, CapCeilingRespelt,
		CapCacheBreakpoint, CapCandidatesOne, CapParallelTools, CapNoModelList,
		CapCeilingSupplied, CapNoCount,
		AcctRowDropped, AcctTurnRestate, AcctMultiTurn, AcctFigureUncarried,
		WireFrameMalformed, WireErrorInBody, WireNoFinish, WireBufferFull,
		PolicyBodyTooLarge, PolicySaturated, PolicyBreakerOpen, PolicyKeyWithheld,
		PolicyPromptOnArgv, PolicyAgentUnrestricted,
	}
}

func KnownCode(code string) bool {
	return slices.Contains(Codes(), code)
}

type Recorder interface {
	Note(Diagnostic)
}

type Diagnostics []Diagnostic

// Note adds x as Add does, so a list a call keeps notes in holds no more than
// Add lets it, however many a client's request or a backend's answer gives.
func (d *Diagnostics) Note(x Diagnostic) { *d = d.Add(x) }

// Add adds diagnostics to d, a repeat of one of the latest it holds standing
// for that one rather than beside it: a loss a stream repeats on every chunk is
// otherwise a copy for every token, in memory and on the row the call books.
// Only the latest are looked at, so adding costs the same however long d grows.
// What a Count counts is the diagnostic's own, so a repeat adds nothing to it:
// one that counts what a stream lost keeps its own total. Past maxDiagnostics,
// one already held of a diagnostic's kind stands for it too: a backend names
// what it likes, as often as it likes, and what a policy weighs of it is its
// kind alone.
func (d Diagnostics) Add(more ...Diagnostic) Diagnostics {
	for _, x := range more {
		x = x.clipped()
		if !d.recent(x) && (len(d) < maxDiagnostics || !d.holdsKind(x)) {
			d = append(d, x)
		}
	}
	return d
}

// maxText is as long as Add keeps what a diagnostic names or says: a client
// or a backend chooses the names, and a row keeps them.
const maxText = 512

// clipped is d with what it names and says, and the model a backend named,
// held to maxText, cut where a character begins.
func (d Diagnostic) clipped() Diagnostic {
	d.Field, d.Detail, d.Model = Clip(d.Field), Clip(d.Detail), Clip(d.Model)
	return d
}

// Clip is s held to so much as a ledger row or a log line keeps of words a
// client or a backend chose, cut where a character begins.
func Clip(s string) string {
	if len(s) <= maxText {
		return s
	}
	cut := maxText - len("…")
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + "…"
}

// Holds says d holds x, or, holding so many that one of a kind stands for the
// rest, one of x's kind.
func (d Diagnostics) Holds(x Diagnostic) bool {
	x = x.clipped()
	return slices.Contains(d, x) || len(d) >= maxDiagnostics && d.holdsKind(x)
}

// maxDiagnostics is how many Add holds before one of a kind stands for the
// rest of that kind.
const maxDiagnostics = 256

// holdsKind says d holds a diagnostic that differs from x only in what it
// names or says, looking from the latest, where a kind repeated is found.
func (d Diagnostics) holdsKind(x Diagnostic) bool {
	for i := len(d) - 1; i >= 0; i-- {
		y := d[i]
		if y.Code == x.Code && y.Class == x.Class && y.Stage == x.Stage && y.Severity == x.Severity &&
			y.Provider == x.Provider && y.Model == x.Model && y.Format == x.Format {
			return true
		}
	}
	return false
}

// recentDiagnostics is how far back Add looks for the one a diagnostic repeats.
const recentDiagnostics = 32

func (d Diagnostics) recent(x Diagnostic) bool {
	for i := len(d) - 1; i >= 0 && i >= len(d)-recentDiagnostics; i-- {
		if d[i] == x {
			return true
		}
	}
	return false
}

func (d Diagnostics) Worst() Severity {
	worst := SeverityInfo
	for _, x := range d {
		if x.Severity > worst {
			worst = x.Severity
		}
	}
	return worst
}

func (d Diagnostics) Codes() []string {
	out := make([]string, 0, len(d))
	for _, x := range d {
		if !slices.Contains(out, x.Code) {
			out = append(out, x.Code)
		}
	}
	return out
}

func DroppedMessage(role Role, provider, detail string) Diagnostic {
	return Diagnostic{
		Code: DropMessage, Class: ClassContent, Stage: StageRequest,
		Severity: SeverityLoss, Provider: provider, Field: string(role),
		Detail: detail,
	}
}

func (d Diagnostics) Has(code string) bool {
	for _, x := range d {
		if x.Code == code {
			return true
		}
	}
	return false
}

func (d Diagnostics) Find(code string) Diagnostics {
	var out Diagnostics
	for _, x := range d {
		if x.Code == code {
			out = append(out, x)
		}
	}
	return out
}

type NopRecorder struct{}

func (NopRecorder) Note(Diagnostic) {}

type LossPolicy struct {
	Strict bool
	Allow  []string
	Deny   []string
}

// Apply is the severity a diagnostic has under the policy. Strict promotes
// every content loss, whatever severity its site chose, but not a block that
// was carried through whole: nothing was lost in carrying it, and whether the
// destination can write it out is weighed against what it renders, as
// Renders.Unrendered says.
func (p LossPolicy) Apply(d Diagnostic) Diagnostic {
	switch {
	case slices.Contains(p.Deny, d.Code):
		d.Severity = SeverityFatal
	case slices.Contains(p.Allow, d.Code):
		d.Severity = SeverityInfo
	case p.Strict && d.Class == ClassContent && d.Severity < SeverityFatal && !d.carried():
		d.Severity = SeverityFatal
	}
	return d
}

// carried says an unknown block was kept as Raw rather than dropped. Every site
// that keeps one reports it at info, and one it could not keep at loss.
func (d Diagnostic) carried() bool {
	return d.Code == DropUnknownBlock && d.Severity == SeverityInfo
}

func (p LossPolicy) Check(ds []Diagnostic) error {
	var fatal []Diagnostic
	for _, d := range ds {
		if p.Apply(d).Severity == SeverityFatal {
			fatal = append(fatal, d.clipped())
		}
	}
	if len(fatal) == 0 {
		return nil
	}
	e := &Error{
		Kind:        KindLoss,
		Code:        fatal[0].Code,
		Message:     "translation would lose content: " + fatal[0].Code,
		Diagnostics: fatal,
	}
	if fatal[0].Detail != "" {
		e.Message += " (" + fatal[0].Detail + ")"
	}
	return e
}

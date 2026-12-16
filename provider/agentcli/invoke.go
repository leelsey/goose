// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/internal/spawn"
	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
)

type invocation struct {
	Model      string
	Prompt     string
	System     string
	OnFile     bool
	SystemFile string
	Session    string
	Owner      string
	Stream     bool
	Effort     string
}

type kindSpec struct {
	binary         string
	systemMode     SystemMode
	sessions       bool
	sandbox        bool
	restrictsTools bool
	// efforts are the reasoning efforts the binary is run at, lowest first.
	efforts []string
	args    func(p *Provider, in invocation) []string
	parse   func(p *Provider, line []byte, st *state) ([]*llm.Frame, error)
}

var kinds = map[Kind]kindSpec{
	Claude: {
		binary: "claude", systemMode: SystemFile, sessions: true,
		restrictsTools: true, efforts: effortOrder[2:], args: claudeArgs, parse: claudeParse,
	},
	Codex: {
		binary: "codex", systemMode: SystemPrompt, sessions: true,
		sandbox: true, efforts: effortOrder, args: codexArgs, parse: codexParse,
	},
	Antigravity: {
		binary: "gemini", systemMode: SystemPrompt, sessions: false,
		args: antigravityArgs, parse: antigravityParse,
	},
	Copilot: {
		binary: "copilot", systemMode: SystemPrompt, sessions: true,
		restrictsTools: true, efforts: effortOrder, args: copilotArgs, parse: copilotParse,
	},
}

var effortOrder = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

// effortFor is the effort a binary is run at for the one asked: the same where
// it takes it, and otherwise the nearest below that it does, or its lowest.
// Only a level of its own reaches its argument list.
func effortFor(takes []string, asked llm.Effort, provider string) (string, llm.Diagnostics) {
	if asked == "" || len(takes) == 0 {
		return "", nil
	}
	note := func(detail string) llm.Diagnostics {
		return llm.Diagnostics{{
			Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StageRequest,
			Severity: llm.SeverityInfo, Provider: provider, Field: "reasoning_effort",
			Detail: detail,
		}}
	}
	rank := slices.Index(effortOrder, string(asked))
	if rank < 0 {
		return "", note("this binary takes no effort of that name, so it was run at its own")
	}
	level := takes[0]
	for _, l := range takes {
		if slices.Index(effortOrder, l) <= rank {
			level = l
		}
	}
	if level != string(asked) {
		return level, note("this binary takes no effort of that level, so it was run at the nearest it does")
	}
	return level, nil
}

func (p *Provider) prepare(ctx context.Context, a *llm.Attempt) (invocation, llm.Diagnostics, error) {
	var diags llm.Diagnostics
	system, prompt, fdiags := flatten(a.Request, p.ID())
	diags = append(diags, fdiags...)
	in := invocation{
		Model:   p.model(a),
		Prompt:  prompt,
		System:  system,
		Session: a.Session,
		Stream:  true,
	}
	if err := refused(prompt, in.Model); err != nil {
		return in, diags, err
	}
	effort, d := effortFor(kinds[p.opts.Kind].efforts, a.Request.Effort, p.ID())
	in.Effort = effort
	diags = append(diags, d...)
	diags = append(diags, llm.UnsentSampling(a.Request, p.ID())...)
	if p.toolsUnrestricted() {
		diags = append(diags, llm.Diagnostic{
			Code: llm.PolicyAgentUnrestricted, Class: llm.ClassPolicy, Stage: llm.StageRequest,
			Severity: llm.SeverityInfo, Provider: p.ID(),
			Detail: "this binary runs its own tools on the host for this call; goose cannot restrict them",
		})
	}
	if !kinds[p.opts.Kind].sessions {
		in.Session = ""
	}
	if in.Session != "" {
		by := ownerOf(ctx, a)
		switch {
		case !safeSession(in.Session):
			in.Session = ""
			diags = append(diags, llm.Diagnostic{
				Code: llm.CapSessionElsewhere, Class: llm.ClassPolicy, Stage: llm.StageRequest,
				Severity: llm.SeverityLoss, Provider: p.ID(), Field: "session",
				Detail: "this conversation handle is not one this binary could have issued, so a new conversation was started",
			})
		case !p.resumable(in.Session, by):
			in.Session = ""
			diags = append(diags, llm.Diagnostic{
				Code: llm.CapSessionElsewhere, Class: llm.ClassPolicy, Stage: llm.StageRequest,
				Severity: llm.SeverityLoss, Provider: p.ID(), Field: "session",
				Detail: "this conversation was begun by another caller, so a new one was started rather than taking up theirs",
			})
		default:
			in.Owner = by
		}
	}
	if in.Session == "" {
		in.Owner = ownerOf(ctx, a)
	}

	mode := p.opts.SystemMode
	switch {
	case system == "" || mode == SystemOff:
		in.System = ""
	case (mode == SystemFile || mode == SystemArg) && p.opts.Kind == Claude:
		// Written only once the request is known to be sent.
		in.OnFile = true
	case mode == SystemAppend && p.opts.Kind == Claude:
		diags = append(diags, llm.Diagnostic{
			Code: llm.PolicyPromptOnArgv, Class: llm.ClassPolicy, Stage: llm.StageRequest,
			Severity: llm.SeverityLoss, Provider: p.ID(), Field: "system",
			Detail: "append mode passes the system prompt on the command line, where any local user can read it",
		})
	case mode == SystemFile, mode == SystemArg, mode == SystemAppend:
		if p.opts.Kind != Claude {
			in.Prompt = "System: " + system + "\n\n" + in.Prompt
			in.System = ""
			diags = append(diags, systemFolded(p.ID()))
		}
	default:
		in.Prompt = "System: " + system + "\n\n" + in.Prompt
		in.System = ""
		if p.opts.Kind != Claude {
			diags = append(diags, systemFolded(p.ID()))
		}
	}

	return in, diags, nil
}

func (p *Provider) toolsUnrestricted() bool {
	if !kinds[p.opts.Kind].restrictsTools {
		return true
	}
	switch p.opts.Kind {
	case Claude:
		return strings.EqualFold(p.opts.Tools, "default")
	case Copilot:
		return strings.EqualFold(p.opts.Tools, "all")
	}
	return false
}

func systemFolded(id string) llm.Diagnostic {
	return llm.Diagnostic{
		Code: llm.DropSystemPrompt, Class: llm.ClassCapability, Stage: llm.StageRequest,
		Severity: llm.SeverityInfo, Provider: id,
		Detail: "this binary has no system channel, so the prompt was folded into the conversation and is billed as fresh input every call",
	}
}

// refused is a request this binary is never run for, whatever the policy: one
// with nothing left to ask it, and one whose model could read as a flag. The
// model can come from a request body, and it goes into the child's argument
// list after --model, where whether a leading dash is read as the value or as
// another flag is up to each binary's own parser.
func refused(prompt, model string) error {
	if prompt == "" {
		return llm.Errorf(llm.KindUnsupported, "no prompt survived translation")
	}
	if strings.HasPrefix(model, "-") {
		return llm.Errorf(llm.KindInvalidRequest, "a model name cannot begin with a dash")
	}
	return nil
}

// Precheck finds what flattening the request into a prompt will lose, and a
// request the binary is never run for, ahead of the queue for a slot: either
// costs the queue nothing found here first, where a call that waited for a
// slot it could not use would come back as the wait running out. It does not
// cover every loss prepare finds, such as one tied to the session or the
// system prompt mode, since those need nothing this cheap.
func (p *Provider) Precheck(a *llm.Attempt) (llm.Diagnostics, error) {
	_, prompt, diags := flatten(a.Request, p.ID())
	return diags, refused(prompt, p.model(a))
}

func (p *Provider) Stream(ctx context.Context, a *llm.Attempt) (*llm.Stream, error) {
	in, diags, err := p.prepare(ctx, a)
	// Noted before a refusal too, so the row it leaves says what the request
	// lost on the way, such as the turn that left no prompt.
	for _, d := range diags {
		a.Note(d)
	}
	if err != nil {
		return nil, err
	}
	if err := a.Check(); err != nil {
		return nil, err
	}
	if max := a.Limits.MaxRequestBytes; max > 0 && int64(len(in.Prompt)+len(in.System)) > max {
		return nil, &llm.Error{
			Kind: llm.KindInvalidRequest, Code: llm.PolicyBodyTooLarge, Provider: p.ID(),
			Message: "the request is larger than this route allows",
			Sent:    false, Retryable: true,
		}
	}
	if in.OnFile {
		path, err := p.systemFile(in.System)
		if err != nil {
			return nil, llm.Errorf(llm.KindInternal, "system prompt file: %v", err)
		}
		in.SystemFile = path
	}
	spec := kinds[p.opts.Kind]
	args := spec.args(p, in)

	// Named, so a call this timeout ends is not read as the caller's deadline.
	runCtx, cancel := context.WithTimeoutCause(ctx, p.opts.Timeout,
		fmt.Errorf("%s: the agent binary ran past its timeout of %s: %w", p.ID(), p.opts.Timeout, context.DeadlineExceeded))
	release := func() {
		cancel()
		p.releaseSystemFile(in.SystemFile)
	}

	proc, err := spawn.Start(runCtx, spawn.Options{
		Binary: p.opts.Binary, Args: args, Dir: p.opts.Dir, Env: p.opts.Env,
		Stdin: []byte(in.Prompt), Grace: p.opts.Grace,
	})
	if err != nil {
		// spawn.Start reports a context that ended before or during the
		// spawn as that context's own error, not a fault of the binary or the
		// machine, and it must be read as the timeout or cancellation it is.
		// Read before release, which would end runCtx itself and make every
		// failure here look like one.
		done := runCtx.Err() != nil
		release()
		if done {
			return nil, doneErr(p.ID(), runCtx)
		}
		return nil, &llm.Error{Kind: llm.KindTransport, Provider: p.ID(), Message: err.Error(), Err: err}
	}
	p.track(proc)

	st := &state{owner: in.Owner, redact: a.Redact, resumed: in.Session}
	pr := &parser{
		ctx: runCtx, provider: p.ID(), proc: proc, state: st, parse: spec.parse, owner: p,
		lines:   wirecore.NewLines(httpcore.Capped(proc.Stdout(), a.Limits.MaxResponseBytes, p.ID()), a.Limits.MaxFrameBytes),
		release: release,
	}
	// The prepare diagnostics were already noted on a above (with the caller's
	// loss policy applied), and the chain notes the same copy onto this stream
	// once it holds it; noting them here too would deliver each one twice, the
	// second time with no policy applied at all.
	stream := llm.NewStream(
		llm.StreamMeta{Provider: p.ID(), Model: in.Model, Requested: a.Request.Model, Created: p.now()},
		pr.next,
		pr.close,
	)
	return stream, nil
}

func claudeArgs(p *Provider, in invocation) []string {
	args := []string{"-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages"}
	if in.Model != "" {
		args = append(args, "--model", in.Model)
	}
	if in.Session != "" {
		args = append(args, "--resume", in.Session)
	}
	if in.Effort != "" {
		args = append(args, "--effort", in.Effort)
	}
	switch {
	case in.SystemFile != "":
		args = append(args, "--system-prompt-file", in.SystemFile)
	case in.System != "" && p.opts.SystemMode == SystemAppend:
		args = append(args, "--append-system-prompt", in.System)
	case in.System != "":
		args = append(args, "--system-prompt", in.System)
	}
	if p.opts.MaxTurns > 0 {
		args = append(args, "--max-turns", strconv.Itoa(p.opts.MaxTurns))
	}
	if !strings.EqualFold(p.opts.Tools, "default") {
		args = append(args, "--tools", p.opts.Tools)
	}
	return args
}

func codexArgs(p *Provider, in invocation) []string {
	args := []string{"exec", "--json", "--skip-git-repo-check"}
	sandbox := p.opts.Sandbox
	if sandbox == "" {
		sandbox = "read-only"
	}
	args = append(args, "--sandbox", sandbox)
	if in.Model != "" {
		args = append(args, "--model", in.Model)
	}
	if in.Effort != "" {
		args = append(args, "-c", `model_reasoning_effort="`+in.Effort+`"`)
	}
	if in.Session != "" {
		return append(args, "resume", in.Session, "--", "-")
	}
	return append(args, "--", "-")
}

func antigravityArgs(p *Provider, in invocation) []string {
	// The prompt is read from stdin where none is given; given as "-", it is
	// added after it.
	args := []string{"--output-format", "stream-json"}
	if in.Model != "" {
		args = append(args, "--model", in.Model)
	}
	return args
}

func copilotArgs(p *Provider, in invocation) []string {
	// The prompt is read from stdin where none is given; given as "-", it is
	// sent as written.
	args := []string{"--output-format", "json", "--no-ask-user"}
	if strings.EqualFold(p.opts.Tools, "all") {
		args = append(args, "--allow-all-tools")
	}
	if in.Model != "" {
		args = append(args, "--model", in.Model)
	}
	if in.Session != "" {
		args = append(args, "--resume="+in.Session)
	}
	if in.Effort != "" {
		args = append(args, "--reasoning-effort", in.Effort)
	}
	return args
}

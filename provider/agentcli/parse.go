// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"

	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/internal/spawn"
	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
)

type state struct {
	session string
	// resumed is the session the run was started to take up, if any, and
	// spent the running total its last turn reported, where the binary
	// reports one.
	resumed  string
	spent    *codexUsage
	owner    string
	toolIdx  int
	openTool bool
	finished bool
	// failed says the binary said the run failed, after which no stop is
	// made up for it: it did not end as one that stopped does.
	failed bool
	// framed says a turn framed as Anthropic's began and has not said it
	// ended, so the run's end makes up no stop for it: it was cut short.
	framed bool
	// said is the last error the binary said and went on past, and redact
	// says its words are kept from what the ledger is handed.
	said   string
	redact bool
	// seen holds what a binary streamed in pieces before repeating it whole,
	// with the index of a call among them, and callFailed says the model call
	// a turn made last failed.
	seen        map[string]int
	callFailed  bool
	turnOpen    bool
	streamed    bool
	msg         string
	sawContent  bool
	lastWasTool bool
}

// began records a session the binary has just issued, against the caller it was
// issued to, so that nobody else can take it up later.
func (st *state) began(p *Provider, id string) {
	if id == "" || id == st.session {
		return
	}
	st.session = id
	p.remember(id, st.owner)
}

// toolFrame mints the next tool-call index and opens a frame carrying it.
func (st *state) toolFrame(id, name string, args json.RawMessage) []*llm.Frame {
	idx := st.toolIdx
	st.toolIdx++
	st.lastWasTool = true
	return []*llm.Frame{{Delta: []llm.Part{&llm.ToolUse{
		ID: id, Name: name, Args: args, Index: &idx,
	}}}}
}

// fail records that the binary said the run failed, in its words or, where it
// gave none, in goose's own.
func (st *state) fail(p *Provider, said, own string) *llm.Error {
	st.failed = true
	return &llm.Error{
		Kind: llm.KindUpstream, Provider: p.ID(), Sent: true, Retryable: true,
		Message: firstNonEmpty(said, own), Body: httpcore.ErrorBody([]byte(said)),
	}
}

func (st *state) ending() llm.StopReason {
	if st.finished || st.failed || st.framed {
		return llm.StopNone
	}
	st.finished = true
	if st.lastWasTool {
		return llm.StopToolUse
	}
	return llm.StopEnd
}

type parser struct {
	ctx      context.Context
	provider string
	owner    *Provider
	proc     *spawn.Process
	lines    *wirecore.Lines
	state    *state
	parse    func(p *Provider, line []byte, st *state) ([]*llm.Frame, error)

	release func()

	queue  []*llm.Frame
	done   bool
	closed bool
}

func (pr *parser) next() (*llm.Frame, error) {
	for {
		if len(pr.queue) > 0 {
			f := pr.queue[0]
			pr.queue = pr.queue[1:]
			return f, nil
		}
		if pr.done {
			return nil, nil
		}
		if !pr.lines.Scan() {
			pr.done = true
			if err := pr.lines.Err(); err != nil {
				if typed := llm.AsError(err); typed != nil && typed.Kind != llm.KindInternal {
					return nil, typed
				}
				return nil, httpcore.ReadError(pr.ctx, pr.provider, err)
			}
			err := pr.exit()
			// A run that said an error and ended without saying its turn
			// completed failed for that error, however it exited.
			if st := pr.state; st.said != "" && !st.finished && !st.failed && pr.ctx.Err() == nil {
				return nil, st.fail(pr.owner, st.said, "")
			}
			if err != nil {
				return nil, err
			}
			if stop := pr.state.ending(); stop != llm.StopNone {
				return &llm.Frame{Stop: stop, TurnEnd: true}, nil
			}
			return nil, nil
		}
		line := pr.lines.Bytes()
		if len(strings.TrimSpace(string(line))) == 0 {
			continue
		}
		frames, err := pr.parse(pr.owner, line, pr.state)
		if err != nil {
			pr.done = true
			return nil, err
		}
		pr.queue = append(pr.queue, frames...)
	}
}

func (pr *parser) exit() error {
	err := pr.proc.Wait()
	pr.owner.untrack(pr.proc)
	if err == nil {
		return nil
	}
	// The child was stopped for the call's own context: the caller's deadline,
	// the caller going or this provider's timeout. How it exited then says
	// nothing about the binary.
	if pr.ctx.Err() != nil {
		return httpcore.ReadError(pr.ctx, pr.provider, err)
	}
	detail := pr.proc.Stderr()
	if detail == "" {
		detail = err.Error()
	}
	kind := llm.KindUpstream
	if strings.Contains(strings.ToLower(detail), "not found") || pr.proc.ExitCode() == 127 {
		kind = llm.KindNotFound
	}
	return &llm.Error{
		Kind: kind, Provider: pr.provider, Sent: true,
		Message: pr.provider + ": the agent binary exited " + exitText(pr.proc.ExitCode()),
		Body:    truncate(detail, 2000), Err: err,
	}
}

func (pr *parser) close() error {
	if pr.closed {
		return nil
	}
	pr.closed = true
	pr.owner.untrack(pr.proc)
	// The run's context ends only once the child is reaped, or one that had
	// already exited would be reported as cancelled by this close itself.
	err := pr.proc.Close()
	if pr.release != nil {
		pr.release()
	}
	return err
}

func exitText(code int) string {
	if code < 0 {
		return "without a status"
	}
	return "with status " + strconv.Itoa(code)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

func unmarshal(line []byte, v any, provider string) error {
	if err := json.Unmarshal(line, v); err != nil {
		return &llm.Error{
			Kind: llm.KindUpstream, Provider: provider, Sent: true, Code: llm.WireFrameMalformed,
			Message: "unreadable output line: " + err.Error(), Err: err,
		}
	}
	return nil
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package goose

import (
	"context"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/route"
)

// CountTokens asks the backend the request's route would send it to first how
// many tokens its input is, as that backend counts them. Only that backend is
// asked: another vendor counts with another tokeniser, and its count passed off
// as this one's would be wrong with nothing to say so. A backend that cannot
// count is refused as unsupported, and nothing is billed or booked either way.
// What the request lost on its way to that backend is said beside the count,
// since the count is of what arrived.
func (c *Client) CountTokens(ctx context.Context, req *llm.Request, opts ...CallOption) (int, llm.Diagnostics, error) {
	cc := c.config(false, opts)
	dec, err := c.plan(req, cc)
	if err != nil {
		return 0, nil, err
	}
	// The links are taken in the order a call takes them, and one is passed
	// over where a call would pass over it: refused before anything is sent,
	// behind an open breaker, or failing as the next link might not.
	group := c.groupTools(dec)
	order, lead := c.sequence(dec, req, group, cc.renders)
	var last *llm.Error
	var skipped llm.Diagnostics
	for n, i := range order {
		count, diags, e, walk := c.countOn(ctx, dec, i, req, group, cc, &skipped)
		if e == nil {
			// A link passed over for its breaker is said, as it is beside a
			// call, since another backend's count is in its place.
			return count, append(diags, skipped...), nil
		}
		// The link a call would be answered by is the one whose count is
		// owed, so its being unable to count is the answer.
		if owes(last, e, n >= lead) || !walk && e.Kind == llm.KindUnsupported {
			last = e
		}
		if !walk || ctx.Err() != nil {
			break
		}
	}
	if last == nil {
		last = llm.Errorf(llm.KindNoRoute, "the route produced no usable provider")
	}
	last.Route = dec.Rule
	return 0, nil, last
}

// countOn asks one link, readied as prepare readies one for a call. walk says
// the next link would be asked in its place.
func (c *Client) countOn(ctx context.Context, dec route.Decision, i int, req *llm.Request, group []llm.Tool, cc callConfig, skipped *llm.Diagnostics) (int, llm.Diagnostics, *llm.Error, bool) {
	target := dec.Targets[i]
	p, ok := c.providers[target.Provider]
	if !ok {
		return 0, nil, llm.Errorf(llm.KindNoRoute, "provider %q is not registered", target.Provider), true
	}
	diags := new(llm.Diagnostics)
	a := c.attemptFor(dec, target, i, req, group, cc, diags)
	for _, d := range cc.noted {
		diags.Note(a.Policy.Apply(d))
	}
	pr, ok := c.breaker.allow(target.Provider)
	if !ok {
		*skipped = append(*skipped, a.Policy.Apply(breakerOpen(target.Provider)))
		return 0, nil, llm.Errorf(llm.KindOverloaded, "%s has been failing and was skipped", target.Provider), true
	}
	// A count says nothing of how the backend answers, so a probe it was let
	// through on is given back for a call to take.
	defer c.breaker.abandoned(target.Provider, pr)
	refused := func(err error) (int, llm.Diagnostics, *llm.Error, bool) {
		e := llm.AsError(err)
		e.Provider, e.Model = target.Provider, a.Model
		return 0, nil, e, fallbackWorthy(e)
	}
	if err := negotiate(a, p.Capabilities()); err != nil {
		return refused(err)
	}
	if err := a.Policy.Check(*diags); err != nil {
		return refused(err)
	}
	if pc, ok := p.(llm.Precheck); ok {
		found, err := pc.Precheck(a)
		if err == nil {
			err = a.Policy.Check(found)
		}
		if err != nil {
			return refused(err)
		}
	}
	counter, ok := p.(llm.Counter)
	if !ok {
		return 0, nil, &llm.Error{
			Kind: llm.KindUnsupported, Provider: target.Provider,
			Message: "this route's backend does not count tokens",
		}, false
	}
	actx, cancel := deadline(ctx, wall(a.Limits.Timeout))
	defer cancel()
	n, err := counter.CountTokens(actx, a)
	if err != nil {
		e := llm.AsError(err)
		e.Provider = target.Provider
		// One that cannot count this request, as Claude on Vertex cannot, is
		// the link a call would be answered by all the same.
		return 0, nil, e, e.Kind != llm.KindUnsupported && fallbackWorthy(e) && !queued(e)
	}
	return n, *diags, nil, false
}

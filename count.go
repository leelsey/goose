// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package goose

import (
	"context"
	"slices"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/route"
)

// CountTokens asks the backend a call would be sent to how many tokens the
// request's input is, as that backend counts them. The links are taken in the
// order a call takes them, and one is passed over where it cannot carry the
// request whole, as negotiation, the policy and the backend's own precheck
// find, where its count refuses the request it builds before sending, and
// where its breaker is open, which is said. A refusal only building the
// request for an answer would find is not foreseen, nor is a backend's being
// at its limit of calls, since a count takes none of them: a backend that
// cannot count is the answer even where a call would have been passed over. The link that is asked answers alone, its count or its failure: another
// vendor counts with another tokeniser, and its count passed off as this one's
// would be wrong. A backend that cannot count is refused as unsupported with
// llm.CapNoCount, and nothing is billed or booked either way. What the request
// lost on its way to that backend is said beside the count, since the count is
// of what arrived.
func (c *Client) CountTokens(ctx context.Context, req *llm.Request, opts ...CallOption) (int, llm.Diagnostics, error) {
	cc := c.config(false, opts)
	dec, err := c.plan(req, cc)
	if err != nil {
		return 0, nil, err
	}
	group := c.groupTools(dec)
	order, lead := c.sequence(dec, req, group, cc.renders)
	var last *llm.Error
	var skipped llm.Diagnostics
	for n, i := range order {
		count, diags, e, passed := c.countOn(ctx, dec, i, req, group, cc, &skipped)
		if e == nil {
			return count, append(diags, skipped...), nil
		}
		// The link that was asked is the one whose answer is owed.
		if !passed || owes(last, e, n >= lead) {
			last = e
		}
		if !passed || ctx.Err() != nil {
			break
		}
	}
	if last == nil {
		last = llm.Errorf(llm.KindNoRoute, "the route produced no usable provider")
	}
	last.Route = dec.Rule
	last.Diagnostics = append(last.Diagnostics, skipped...)
	return 0, nil, last
}

// countOn readies one link as prepare readies one for a call, and asks it.
// passed says it was passed over before anything was sent, as a call would
// pass it over, so the next link is asked in its place.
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
	// A count says nothing of how the backend answers, so it takes no probe a
	// call recovering the backend would be let through on.
	if c.breaker.open(target.Provider) {
		*skipped = append(*skipped, a.Policy.Apply(breakerOpen(target.Provider)))
		return 0, nil, llm.Errorf(llm.KindOverloaded, "%s has been failing and was skipped", target.Provider), true
	}
	failed := func(err error) (int, llm.Diagnostics, *llm.Error, bool) {
		e := llm.AsError(err)
		e.Provider, e.Model = target.Provider, a.Model
		return 0, nil, e, refusedUnsent(e)
	}
	if err := negotiate(a, p.Capabilities()); err != nil {
		return failed(err)
	}
	if err := a.Policy.Check(*diags); err != nil {
		return failed(err)
	}
	if pc, ok := p.(llm.Precheck); ok {
		found, err := pc.Precheck(a)
		if err == nil {
			err = a.Policy.Check(found)
		}
		if err != nil {
			return failed(err)
		}
	}
	counter, ok := p.(llm.Counter)
	if !ok {
		return 0, nil, &llm.Error{
			Kind: llm.KindUnsupported, Code: llm.CapNoCount, Provider: target.Provider,
			Message: "this route's backend does not count tokens",
		}, false
	}
	actx, cancel := deadline(ctx, wall(a.Limits.Timeout))
	defer cancel()
	n, err := counter.CountTokens(actx, a)
	if err != nil {
		return failed(err)
	}
	// What the count lost is held to the policy as an answer's is.
	if err := a.Policy.Check(*diags); err != nil {
		e := llm.AsError(err)
		e.Provider, e.Model, e.Sent = target.Provider, a.Model, true
		return 0, nil, e, false
	}
	return n, *diags, nil, false
}

// refusedUnsent says a link refused a request before sending it, for what the
// request asks rather than for its own health: a call would pass it over the
// same way, and the next link's count is the one a call would be answered by.
// A backend that cannot count at all is the answer, not a link to pass over.
func refusedUnsent(e *llm.Error) bool {
	if e.Sent || e.Code == llm.CapNoCount {
		return false
	}
	return slices.Contains([]llm.ErrorKind{llm.KindUnsupported, llm.KindLoss, llm.KindNoRoute}, e.Kind)
}

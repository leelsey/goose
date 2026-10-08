// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package goose

import (
	"context"

	"github.com/leelsey/goose/llm"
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
	if len(dec.Targets) == 0 {
		return 0, nil, llm.Errorf(llm.KindNoRoute, "the route produced no usable provider")
	}
	// The links are taken in the order a call takes them, and one that could
	// not carry the request is passed over as a call passes it over.
	group := c.groupTools(dec)
	order, _ := c.sequence(dec, req, group, cc.renders)
	var last error
	for _, i := range order {
		target := dec.Targets[i]
		p, ok := c.providers[target.Provider]
		if !ok {
			last = llm.Errorf(llm.KindNoRoute, "provider %q is not registered", target.Provider)
			continue
		}
		diags := new(llm.Diagnostics)
		a := c.attemptFor(dec, target, i, req, group, cc, diags)
		for _, d := range cc.noted {
			diags.Note(a.Policy.Apply(d))
		}
		if err := negotiate(a, p.Capabilities()); err != nil {
			if last = err; !fallbackWorthy(llm.AsError(err)) {
				return 0, nil, err
			}
			continue
		}
		counter, ok := p.(llm.Counter)
		if !ok {
			return 0, nil, &llm.Error{
				Kind: llm.KindUnsupported, Provider: target.Provider, Route: dec.Rule,
				Message: "this route's backend does not count tokens",
			}
		}
		actx, cancel := deadline(ctx, wall(a.Limits.Timeout))
		defer cancel()
		n, err := counter.CountTokens(actx, a)
		if err != nil {
			e := llm.AsError(err)
			e.Provider, e.Route = target.Provider, dec.Rule
			return 0, nil, e
		}
		return n, *diags, nil
	}
	return 0, nil, last
}

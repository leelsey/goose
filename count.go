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
	target := dec.Targets[0]
	p, ok := c.providers[target.Provider]
	if !ok {
		return 0, nil, llm.Errorf(llm.KindNoRoute, "provider %q is not registered", target.Provider)
	}
	counter, ok := p.(llm.Counter)
	if !ok {
		return 0, nil, &llm.Error{
			Kind: llm.KindUnsupported, Provider: target.Provider, Route: dec.Rule,
			Message: "this route's backend does not count tokens",
		}
	}
	diags := new(llm.Diagnostics)
	a := c.attemptFor(dec, target, 0, req, c.groupTools(dec), cc, diags)
	for _, d := range cc.noted {
		diags.Note(a.Policy.Apply(d))
	}
	if err := negotiate(a, p.Capabilities()); err != nil {
		return 0, nil, err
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

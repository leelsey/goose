// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT
// by Leelsey (le@elsey.me.uk) - https://leelsey.me.uk

// Package goose routes an LLM call to the upstream that serves it.
package goose

import (
	"context"
	"log/slog"
	"net/http"
	"sync"
	"time"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/route"
	"github.com/leelsey/goose/usage"
)

type Client struct {
	providers     map[string]llm.Provider
	order         []string
	table         *route.Table
	sinks         usage.Multi
	tools         map[string][]llm.Tool
	sources       map[string]func() []llm.Tool
	env           llm.Env
	policy        llm.LossPolicy
	limits        llm.Limits
	breakerPolicy *Breaker
	abandon       time.Duration
	breaker       *breakers
	redact        bool
	pricer        Pricer
}

const DefaultAbandonGrace = 2 * time.Second

func (c *Client) abandonGrace() time.Duration {
	if c.abandon > 0 {
		return c.abandon
	}
	return DefaultAbandonGrace
}

type Option func(*Client) error

func WithProvider(p llm.Provider) Option {
	return func(c *Client) error {
		if p == nil {
			return llm.Errorf(llm.KindInvalidRequest, "nil provider")
		}
		id := p.ID()
		if id == "" {
			return llm.Errorf(llm.KindInvalidRequest, "provider has no id")
		}
		if _, exists := c.providers[id]; exists {
			return llm.Errorf(llm.KindInvalidRequest, "provider %q is registered twice", id)
		}
		c.providers[id] = p
		c.order = append(c.order, id)
		return nil
	}
}

func WithRoutes(rules ...route.Rule) Option {
	return func(c *Client) error {
		c.table.Rules = append(c.table.Rules, rules...)
		return nil
	}
}

func WithSelector(fn func(*route.Call) []route.Target) Option {
	return func(c *Client) error {
		c.table.Selector = fn
		return nil
	}
}

func WithDefaultTools(groups ...string) Option {
	return func(c *Client) error {
		c.table.Defaults.Tools = append(c.table.Defaults.Tools, groups...)
		return nil
	}
}

func WithUsage(sinks ...usage.Sink) Option {
	return func(c *Client) error {
		c.sinks = append(c.sinks, sinks...)
		return nil
	}
}

func WithTools(group string, tools []llm.Tool) Option {
	return func(c *Client) error {
		c.tools[group] = tools
		return nil
	}
}

func WithToolSource(group string, fn func() []llm.Tool) Option {
	return func(c *Client) error {
		if fn == nil {
			return llm.Errorf(llm.KindInvalidRequest, "tool source %q is nil", group)
		}
		c.sources[group] = fn
		return nil
	}
}

func WithHTTPClient(h *http.Client) Option {
	return func(c *Client) error { c.env.HTTP = h; return nil }
}

func WithLogger(l *slog.Logger) Option {
	return func(c *Client) error { c.env.Logger = l; return nil }
}

func WithClock(now func() time.Time) Option {
	return func(c *Client) error { c.env.Now = now; return nil }
}

func WithLossPolicy(p llm.LossPolicy) Option {
	return func(c *Client) error {
		c.policy = p
		c.table.Defaults.Policy = p
		return nil
	}
}

func WithBreaker(b Breaker) Option {
	return func(c *Client) error {
		if b.Failures < 0 {
			return llm.Errorf(llm.KindInvalidRequest, "breaker failures is %d; a count cannot be negative", b.Failures)
		}
		if b.Failures == 0 {
			b.Failures = DefaultBreakerFailures
		}
		c.breakerPolicy = &b
		return nil
	}
}

// WithRedactedErrors keeps an upstream's own words out of the usage ledger. A
// backend's refusal routinely quotes the request back — the offending message,
// the filtered passage — so a record meant to say what a call cost can end up
// holding what it said. The error the caller receives is unaffected.
func WithRedactedErrors() Option {
	return func(c *Client) error { c.redact = true; return nil }
}

func (c *Client) detail(e *llm.Error) string { return e.Detail(c.redact) }

func (c *Client) reason(e *llm.Error) string { return e.Reason(c.redact) }

// Pricer is what a call cost, from the provider that served it, the model and
// what the backend measured, or nil where it has no price for them.
// usage.Prices.Price is one.
type Pricer func(provider, model string, u llm.Usage) *llm.Cost

// WithPricing prices every call a backend measured and did not price itself,
// so its rows and the usage a caller is handed say what it cost.
func WithPricing(p Pricer) Option {
	return func(c *Client) error {
		c.pricer = p
		return nil
	}
}

// priced is u with what it cost, where the backend did not say and the
// pricing can. A backend that prices its own calls is the only one that knows
// what they cost, so one that left a call unpriced is left that way and said
// to have.
func (c *Client) priced(p llm.Provider, model string, u llm.Usage) llm.Usage {
	if c.pricer == nil || u.Cost != nil || !u.Reported || p.Capabilities().Usage.Cost {
		return u
	}
	provider := p.ID()
	if cost := c.pricer(provider, model, u); cost != nil {
		priced := *cost
		u.Cost = &priced
	}
	return u
}

func WithLimits(l llm.Limits) Option {
	return func(c *Client) error {
		c.limits = l
		c.table.Defaults.Limits = l
		return nil
	}
}

func New(opts ...Option) (*Client, error) {
	c := &Client{
		providers: map[string]llm.Provider{},
		table:     &route.Table{},
		tools:     map[string][]llm.Tool{},
		sources:   map[string]func() []llm.Tool{},
	}
	for _, o := range opts {
		if o == nil {
			continue
		}
		if err := o(c); err != nil {
			return nil, err
		}
	}
	if len(c.providers) == 0 {
		return nil, llm.Errorf(llm.KindInvalidRequest, "no providers registered")
	}
	if len(c.table.Rules) == 0 && c.table.Selector == nil {
		if len(c.providers) > 1 {
			return nil, llm.Errorf(llm.KindInvalidRequest,
				"%d providers are registered but no routes; add WithRoutes or WithSelector", len(c.providers))
		}
		c.table.Rules = []route.Rule{{
			Name:  "default",
			Match: route.Always(),
			Chain: []route.Target{{Provider: c.order[0]}},
		}}
	}
	for i, r := range c.table.Rules {
		for _, t := range r.Chain {
			if _, ok := c.providers[t.Provider]; !ok {
				return nil, llm.Errorf(llm.KindInvalidRequest, "route %d names unregistered provider %q", i, t.Provider)
			}
		}
		// A group nobody registered contributes nothing at call time and says
		// nothing about it, so every call on the route would reach its backend
		// short of the tools it was configured with.
		if name, ok := c.unknownGroup(r.Tools); ok {
			return nil, llm.Errorf(llm.KindInvalidRequest, "route %d names unregistered tool group %q", i, name)
		}
	}
	if name, ok := c.unknownGroup(c.table.Defaults.Tools); ok {
		return nil, llm.Errorf(llm.KindInvalidRequest, "the default tools name unregistered tool group %q", name)
	}
	if c.breakerPolicy != nil {
		c.breaker = newBreakers(*c.breakerPolicy, c.env.Now)
	}
	for _, id := range c.order {
		if b, ok := c.providers[id].(llm.Binder); ok {
			if err := b.Bind(c.env); err != nil {
				return nil, err
			}
		}
	}
	return c, nil
}

func (c *Client) unknownGroup(groups []string) (string, bool) {
	for _, name := range groups {
		_, listed := c.tools[name]
		_, sourced := c.sources[name]
		if !listed && !sourced {
			return name, true
		}
	}
	return "", false
}

func (c *Client) Provider(id string) (llm.Provider, bool) {
	p, ok := c.providers[id]
	return p, ok
}

func (c *Client) Providers() []string { return append([]string(nil), c.order...) }

func (c *Client) Env() llm.Env { return c.env }

func (c *Client) Record(ctx context.Context, rec llm.Attempted, format string) {
	c.book(ctx, rec, callConfig{format: format}, nil)
}

// A provider is someone else's code, and asking several at once puts it on a
// goroutine of its own where a panic would take the process with it. It is
// reported as that provider's failure instead, as it was when the call ran on
// the caller's own goroutine.
func panicked(provider string, p any) error {
	return llm.Errorf(llm.KindInternal, "%s panicked: %v", provider, p)
}

// upstreamFailure is what a failed model listing or readiness probe may be
// blamed on. It reached a backend rather than being refused before goose sent
// anything, so its words are usually the vendor's — its body, or, dialling one
// that never answered, its own address — and redact withholds them here the
// same way the listener does wherever else a call reaches an upstream.
func upstreamFailure(err error, redact bool) string {
	e := llm.AsError(err)
	if !redact || refusal(e) {
		return e.Message
	}
	return string(e.Kind)
}

// refusal says a failure is goose's own rather than an upstream's: a known
// code goose itself raises, no vendor body, and either refused before being
// sent or a loss the policy would not take. It is the rule httpx's listener
// uses to tell the two apart.
func refusal(e *llm.Error) bool {
	if e.Body != "" || !llm.KnownCode(e.Code) {
		return false
	}
	return !e.Sent || e.Kind == llm.KindLoss
}

func (c *Client) Models(ctx context.Context, redact bool) ([]llm.Model, llm.Diagnostics) {
	// Every backend is asked at once, but they are read back in the configured
	// order, so which one a shared model id belongs to does not depend on
	// whichever answered first.
	type listing struct {
		models []llm.Model
		err    error
	}
	got := make([]listing, len(c.order))
	var wg sync.WaitGroup
	for i, id := range c.order {
		lister, ok := c.providers[id].(llm.Lister)
		if !ok {
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() {
				if p := recover(); p != nil {
					got[i].err = panicked(id, p)
				}
			}()
			got[i].models, got[i].err = lister.Models(ctx)
		}()
	}
	wg.Wait()

	var out []llm.Model
	var diags llm.Diagnostics
	seen := map[string]bool{}
	for i, id := range c.order {
		if _, ok := c.providers[id].(llm.Lister); !ok {
			diags = append(diags, llm.Diagnostic{
				Code: llm.CapNoModelList, Class: llm.ClassCapability, Stage: llm.StageResponse,
				Severity: llm.SeverityInfo, Provider: id,
				Detail: "this backend has no model list, so nothing of what it serves is in this one",
			})
			continue
		}
		if got[i].err != nil {
			diags = append(diags, llm.Diagnostic{
				Code: llm.CapNoModelList, Class: llm.ClassCapability, Stage: llm.StageResponse,
				Severity: llm.SeverityLoss, Provider: id,
				Detail: "the model list could not be read: " + upstreamFailure(got[i].err, redact),
			})
			continue
		}
		for _, m := range got[i].models {
			if seen[m.ID] {
				continue
			}
			seen[m.ID] = true
			out = append(out, m)
		}
	}
	return out, diags
}

type Health struct {
	Provider string `json:"provider"`
	Ready    bool   `json:"ready"`
	Known    bool   `json:"known"`
	Err      string `json:"error,omitempty"`
}

func (c *Client) Ready(ctx context.Context, redact bool) ([]Health, bool) {
	// One slow backend must not add its wait to every backend after it.
	out := make([]Health, len(c.order))
	var wg sync.WaitGroup
	for i, id := range c.order {
		out[i] = Health{Provider: id, Ready: true}
		prober, can := c.providers[id].(llm.Prober)
		if !can {
			continue
		}
		out[i].Known = true
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() {
				if p := recover(); p != nil {
					out[i].Ready, out[i].Err = false, upstreamFailure(panicked(id, p), redact)
				}
			}()
			if err := prober.Probe(ctx); err != nil {
				out[i].Ready, out[i].Err = false, upstreamFailure(err, redact)
			}
		}()
	}
	wg.Wait()

	ok := true
	for _, h := range out {
		if !h.Ready {
			ok = false
		}
	}
	return out, ok
}

func (c *Client) Close(ctx context.Context) error {
	var first error
	for _, id := range c.order {
		closer, ok := c.providers[id].(llm.Closer)
		if !ok {
			continue
		}
		if err := closer.Close(ctx); err != nil && first == nil {
			first = err
		}
	}
	return first
}

func (c *Client) now() time.Time {
	if c.env.Now != nil {
		return c.env.Now()
	}
	return time.Now()
}

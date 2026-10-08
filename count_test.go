// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package goose

import (
	"context"
	"encoding/json"
	"sync/atomic"
	"testing"
	"time"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/route"
)

// tallying is a backend that reads tools and images and counts tokens.
type tallying struct{ stub }

func (t *tallying) Capabilities() llm.Capabilities {
	return llm.Capabilities{Streaming: true, Tools: true, ToolChoice: true, ParallelTools: true, ToolResults: true, ImageIn: true}
}

func (t *tallying) CountTokens(context.Context, *llm.Attempt) (int, error) { return 42, nil }

// A count is asked of the link a call would be answered by, which is not
// always the first one the route lists.
func TestATokenCountAsksTheLinkACallWouldReach(t *testing.T) {
	c, err := New(WithProvider(&stub{id: "plain"}), WithProvider(&tallying{stub{id: "tally"}}), WithRoutes(
		route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "plain"}, {Provider: "tally"}}},
	))
	if err != nil {
		t.Fatal(err)
	}
	ask := func(parts ...llm.Part) llm.Request {
		return llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: append([]llm.Part{&llm.Text{Text: "hi"}}, parts...)}}}
	}
	withTools := ask()
	withTools.Tools = []llm.Tool{{Name: "f"}}
	withImage := ask(&llm.Image{MIME: "image/png", Data: []byte("\x89PNG\r\n\x1a\n")})
	for name, req := range map[string]llm.Request{"tools the first link lacks": withTools, "an image the first link cannot read": withImage} {
		if n, _, err := c.CountTokens(context.Background(), &req); err != nil || n != 42 {
			t.Errorf("%s: n = %d, err = %v: the link that would answer was not the one asked", name, n, err)
		}
	}
	plain := ask()
	if _, _, err := c.CountTokens(context.Background(), &plain); llm.AsError(err).Kind != llm.KindUnsupported {
		t.Fatalf("err = %v: the link that would answer cannot count, and another's tokeniser is not its", err)
	}
}

// precounting counts, and says ahead of building its request what that
// request would lose.
type precounting struct {
	tallying
	found llm.Diagnostics
}

func (p *precounting) Precheck(*llm.Attempt) (llm.Diagnostics, error) { return p.found, nil }

// A link whose own request would lose what the caller will not have lost is
// passed over for a count as it is for a call.
func TestATokenCountPassesOverALinkItsPrecheckRefuses(t *testing.T) {
	loss := llm.Diagnostics{{Code: llm.DropToolCall, Class: llm.ClassContent, Stage: llm.StageRequest, Severity: llm.SeverityLoss}}
	first := &precounting{tallying: tallying{stub{id: "first"}}, found: loss}
	c, err := New(WithProvider(first), WithProvider(&counted{tallying{stub{id: "second"}}, 7}),
		WithLossPolicy(llm.LossPolicy{Strict: true}), WithRoutes(
			route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "first"}, {Provider: "second"}}},
		))
	if err != nil {
		t.Fatal(err)
	}
	req := llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}}
	if n, _, err := c.CountTokens(context.Background(), &req); err != nil || n != 7 {
		t.Fatalf("n = %d, err = %v: a call is answered by the second link, so the second counts", n, err)
	}
}

// counted is a tallying backend that gives a count of its own.
type counted struct {
	tallying
	n int
}

func (c *counted) CountTokens(context.Context, *llm.Attempt) (int, error) { return c.n, nil }

// taking counts, and takes what the "x" wire writes beside a text.
type taking struct{ counted }

func (t *taking) Capabilities() llm.Capabilities {
	caps := t.counted.Capabilities()
	caps.Extensions = []string{"x"}
	return caps
}

// A link a strict caller's loss turns away before anything is built is passed
// over for a count as it is for a call.
func TestATokenCountPassesOverALinkAStrictCallerRefuses(t *testing.T) {
	c, err := New(WithProvider(&tallying{stub{id: "first"}}), WithProvider(&taking{counted{tallying{stub{id: "second"}}, 7}}),
		WithLossPolicy(llm.LossPolicy{Strict: true}), WithRoutes(
			route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "first"}, {Provider: "second"}}},
		))
	if err != nil {
		t.Fatal(err)
	}
	cited := &llm.Text{Text: "hi", Extra: map[string]json.RawMessage{"citations": json.RawMessage(`[1]`)}, ExtraFrom: "x"}
	req := llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{cited}}}}
	if n, _, err := c.CountTokens(context.Background(), &req); err != nil || n != 7 {
		t.Fatalf("n = %d, err = %v: what the first link would lose is refused, so the second counts", n, err)
	}
}

// recovering failed its first call, and counts slowly.
type recovering struct {
	tallying
	failed            atomic.Bool
	counting, release chan struct{}
}

func (r *recovering) Complete(ctx context.Context, a *llm.Attempt) (*llm.Response, error) {
	if !r.failed.Swap(true) {
		return nil, &llm.Error{Kind: llm.KindUpstream, Status: 503, Sent: true, Message: "down"}
	}
	return r.tallying.Complete(ctx, a)
}

func (r *recovering) CountTokens(context.Context, *llm.Attempt) (int, error) {
	close(r.counting)
	<-r.release
	return 42, nil
}

// A count says nothing of how a backend answers, so it does not take the one
// call a breaker lets through to find out whether the backend has recovered.
func TestATokenCountLeavesTheBreakersProbeToACall(t *testing.T) {
	p := &recovering{tallying: tallying{stub{id: "only"}}, counting: make(chan struct{}), release: make(chan struct{})}
	c, err := New(WithProvider(p), WithBreaker(Breaker{Failures: 1, Cooldown: time.Millisecond}))
	if err != nil {
		t.Fatal(err)
	}
	req := func() *llm.Request {
		return &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}}
	}
	if _, err := c.Chat(context.Background(), req()); err == nil {
		t.Fatal("the first call was meant to fail")
	}
	time.Sleep(10 * time.Millisecond)
	counted := make(chan error, 1)
	go func() {
		_, _, err := c.CountTokens(context.Background(), req())
		counted <- err
	}()
	<-p.counting
	_, err = c.Chat(context.Background(), req())
	close(p.release)
	if err != nil {
		t.Fatalf("err = %v: a count in flight held the call that would find the backend recovered", err)
	}
	if err := <-counted; err != nil {
		t.Fatal(err)
	}
}

// refusingToBuild counts, but refuses the request once it builds it, as a
// backend does a tool server it cannot honour.
type refusingToBuild struct{ tallying }

func (r *refusingToBuild) CountTokens(context.Context, *llm.Attempt) (int, error) {
	return 0, &llm.Error{Kind: llm.KindUnsupported, Message: "cannot honour this"}
}

// losing counts and notes a loss of its own as it builds the request.
type losing struct{ counted }

func (n *losing) CountTokens(ctx context.Context, a *llm.Attempt) (int, error) {
	a.Note(llm.Diagnostic{Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StageRequest, Severity: llm.SeverityLoss})
	return n.counted.CountTokens(ctx, a)
}

func TestATokenCountPassesOverWhatABuildRefusesAndHoldsItsOwnLossToThePolicy(t *testing.T) {
	route2 := func(first, second string) Option {
		return WithRoutes(route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: first}, {Provider: second}}})
	}
	req := func() *llm.Request {
		return &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}}
	}
	c, _ := New(WithProvider(&refusingToBuild{tallying{stub{id: "first"}}}), WithProvider(&counted{tallying{stub{id: "second"}}, 7}), route2("first", "second"))
	if n, _, err := c.CountTokens(context.Background(), req()); err != nil || n != 7 {
		t.Fatalf("n = %d, err = %v: a call passes over a link that refuses the request it builds, and so does a count", n, err)
	}
	denying, _ := New(WithProvider(&losing{counted{tallying{stub{id: "first"}}, 3}}), WithProvider(&counted{tallying{stub{id: "second"}}, 7}),
		route2("first", "second"), WithLossPolicy(llm.LossPolicy{Deny: []string{llm.DropExtraField}}))
	if n, _, err := denying.CountTokens(context.Background(), req()); err == nil {
		t.Fatalf("n = %d: a loss the caller denies was served beside the count", n)
	}
}

// While a call holds the probe a breaker lets through, every other call is
// turned away, and so is a count; and a count that fails says what it passed.
func TestATokenCountReadsTheBreakerAsACallWouldMeetIt(t *testing.T) {
	p := &recovering{tallying: tallying{stub{id: "first"}}, counting: make(chan struct{}), release: make(chan struct{})}
	held := make(chan struct{})
	slow := &slowFirst{recovering: p, held: held, let: make(chan struct{})}
	c, err := New(WithProvider(slow), WithProvider(&refusingCount{tallying{stub{id: "second"}}}),
		WithBreaker(Breaker{Failures: 1, Cooldown: time.Millisecond}), WithRoutes(
			route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "first"}, {Provider: "second"}}},
		))
	if err != nil {
		t.Fatal(err)
	}
	req := func() *llm.Request {
		return &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}}
	}
	_, _ = c.Chat(context.Background(), req())
	time.Sleep(10 * time.Millisecond)
	go func() { _, _ = c.Chat(context.Background(), req()) }()
	<-held
	_, _, err = c.CountTokens(context.Background(), req())
	close(slow.let)
	if e := llm.AsError(err); e == nil || !llm.Diagnostics(e.Diagnostics).Has(llm.PolicyBreakerOpen) {
		t.Fatalf("err = %v: the first link's probe was in flight, so the second was asked, and its failure says the first was passed", err)
	}
}

// slowFirst is a recovering backend whose second call holds its probe until
// let go.
type slowFirst struct {
	*recovering
	held, let chan struct{}
}

func (s *slowFirst) Complete(ctx context.Context, a *llm.Attempt) (*llm.Response, error) {
	if s.failed.Load() {
		close(s.held)
		<-s.let
	}
	return s.recovering.Complete(ctx, a)
}

func (s *slowFirst) CountTokens(context.Context, *llm.Attempt) (int, error) { return 42, nil }

// refusingCount counts and fails at it.
type refusingCount struct{ tallying }

func (r *refusingCount) CountTokens(context.Context, *llm.Attempt) (int, error) {
	return 0, &llm.Error{Kind: llm.KindUpstream, Status: 500, Sent: true, Message: "broken"}
}

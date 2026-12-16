// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/leelsey/goose/internal/race"
	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/usage"
)

func fake(t *testing.T, name string) string {
	t.Helper()
	path, err := filepath.Abs(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return path
}

func provider(t *testing.T, kind Kind, script string, mutate func(*Options)) *Provider {
	t.Helper()
	o := Options{Kind: kind, Binary: fake(t, script), Env: os.Environ(), Grace: time.Second}
	if mutate != nil {
		mutate(&o)
	}
	p, err := New(o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = p.Close(context.Background()) })
	return p
}

func attempt(req *llm.Request) *llm.Attempt {
	return &llm.Attempt{Request: req, Model: "test-model", Recorder: llm.NopRecorder{}}
}

func hello() *llm.Request {
	return &llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}}
}

func TestClaudeTurnsAddAndFramesMerge(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	parts := resp.Choices[0].Message.Content
	th, ok := parts[0].(*llm.Thinking)
	if !ok || th.Text != "considering" || th.Signature != "sig-1" {
		t.Fatalf("thinking = %+v", parts[0])
	}
	if th.Signer != llm.FamilyAnthropic {
		t.Fatalf("thinking = %+v: Claude's signature is Anthropic's, and no backend of another family is sent it", th)
	}
	tu := llm.ToolUses(parts)
	if len(tu) != 1 || string(tu[0].Args) != `{"q":1}` {
		t.Fatalf("tool call = %+v", tu)
	}
	if !strings.Contains(llm.TextOf(parts), "the answer") {
		t.Fatalf("text = %q", llm.TextOf(parts))
	}

	u := resp.Usage
	if u.Prompt != 1012+200 {
		t.Fatalf("prompt = %d: turns add where frames merge", u.Prompt)
	}
	if u.Completion != 47 {
		t.Fatalf("completion = %d", u.Completion)
	}
	if u.CacheRead != 900 || u.CacheWrite != 100 {
		t.Fatalf("cache = %d/%d: the breakdown is announced once and must survive", u.CacheRead, u.CacheWrite)
	}
	if u.Cost == nil || u.Cost.Amount != 0.0123 {
		t.Fatalf("cost = %+v: only this binary reports a price and it must not be lost", u.Cost)
	}
	if u.Turns != 2 {
		t.Fatalf("turns = %d: the invocation ran two billed turns", u.Turns)
	}
}

func TestClaudeSessionReachesTheStream(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	s, err := p.Stream(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for range s.Frames() {
	}
	if s.Meta().Session != "sess-42" {
		t.Fatalf("session = %q: the next turn resumes with it", s.Meta().Session)
	}
}

func TestCodexUsage(t *testing.T) {
	p := provider(t, Codex, "fake-codex.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Usage.Prompt != 90 || resp.Usage.Completion != 12 || resp.Usage.CacheRead != 50 {
		t.Fatalf("usage = %+v", resp.Usage)
	}
	if resp.Usage.Reasoning != 4 {
		t.Fatalf("reasoning = %d", resp.Usage.Reasoning)
	}
	parts := resp.Choices[0].Message.Content
	if _, ok := parts[0].(*llm.Thinking); !ok {
		t.Fatalf("parts = %+v", parts)
	}
}

func TestFailedInvocationKeepsItsAccounting(t *testing.T) {
	p := provider(t, Claude, "fake-claude-fail.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err == nil {
		t.Fatal("an invocation that reported an error must not read as success")
	}
	e := llm.AsError(err)
	if e.Status != 529 || !strings.Contains(e.Message, "overloaded") {
		t.Fatalf("error = %+v", e)
	}
	if resp == nil || resp.Usage.Prompt != 33 {
		t.Fatalf("usage = %+v: the turn ran and was billed before it was rejected", resp)
	}
}

// A context that has already ended by the time the binary is spawned is not
// the binary's fault, or the machine's: it is the timeout or cancellation the
// caller already has, and the caller reads it as one.
func TestADoneContextAtSpawnIsTimeoutOrCancelledNotTransport(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	ctx, cancel := context.WithTimeout(context.Background(), 0)
	cancel()
	<-ctx.Done()
	_, err := p.Stream(ctx, attempt(hello()))
	if e := llm.AsError(err); e == nil || e.Kind != llm.KindTimeout {
		t.Fatalf("err = %v: a deadline that had already passed before the spawn was reported as a transport failure", err)
	}

	ctx, cancel = context.WithCancel(context.Background())
	cancel()
	_, err = p.Stream(ctx, attempt(hello()))
	if e := llm.AsError(err); e == nil || e.Kind != llm.KindCancelled {
		t.Fatalf("err = %v: a caller that had already gone before the spawn was reported as a transport failure", err)
	}
}

// The other side of the same fix: a spawn that fails for a real reason, with
// a context nowhere near ending, must still read as the transport failure it
// is. Releasing the attempt's own timeout context as part of handling the
// spawn error must not make every such failure look like a cancellation.
func TestARealSpawnFailureWithALiveContextIsStillTransport(t *testing.T) {
	p := provider(t, Claude, "does-not-exist-anywhere", nil)
	_, err := p.Stream(context.Background(), attempt(hello()))
	e := llm.AsError(err)
	if e == nil || e.Kind != llm.KindTransport {
		t.Fatalf("err = %v: a binary that does not exist was reported as a cancellation", err)
	}
	if e.Sent {
		t.Fatalf("err = %v: a call that never spawned was booked as sent", err)
	}
}

func TestUnreadableLineIsNotSwallowed(t *testing.T) {
	p := provider(t, Claude, "fake-broken.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err == nil {
		t.Fatal("a line that cannot be parsed is a line that was lost")
	}
	if resp == nil || !strings.Contains(llm.TextOf(resp.Choices[0].Message.Content), "partial") {
		t.Fatalf("what was already delivered must survive: %+v", resp)
	}
}

func TestSystemPromptTravelsOnItsOwnChannelForClaude(t *testing.T) {
	record := filepath.Join(t.TempDir(), "record")
	p := provider(t, Claude, "fake-echo-args.sh", func(o *Options) {
		o.Env = append(os.Environ(), "GOOSE_TEST_RECORD="+record)
		o.TempDir = t.TempDir()
	})
	req := hello()
	req.System = []llm.Part{&llm.Text{Text: "be brief"}}
	if _, err := p.Complete(context.Background(), attempt(req)); err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(record)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(body), "--system-prompt-file") {
		t.Fatalf("argv = %s: the system prompt belongs on the cached channel", body)
	}
	if strings.Contains(string(body), "System: be brief") {
		t.Fatal("the system prompt was also folded into the prompt, so it is billed twice")
	}
}

func TestSystemPromptFoldedElsewhereIsReported(t *testing.T) {
	record := filepath.Join(t.TempDir(), "record")
	p := provider(t, Codex, "fake-echo-args.sh", func(o *Options) {
		o.Env = append(os.Environ(), "GOOSE_TEST_RECORD="+record)
	})
	req := hello()
	req.System = []llm.Part{&llm.Text{Text: "be brief"}}
	var diags llm.Diagnostics
	a := attempt(req)
	a.Recorder = &diags
	if _, err := p.Complete(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	body, _ := os.ReadFile(record)
	if !strings.Contains(string(body), "System: be brief") {
		t.Fatalf("argv = %s: the prompt must still reach the binary", body)
	}
	found := false
	for _, d := range diags {
		if d.Code == llm.DropSystemPrompt {
			found = true
		}
	}
	if !found {
		t.Fatalf("diagnostics = %+v: three of four binaries dropped this silently before", diags)
	}
}

func TestPromptNeverReachesArgv(t *testing.T) {
	for _, kind := range []Kind{Claude, Codex, Antigravity, Copilot} {
		for _, size := range []struct {
			name   string
			prompt string
		}{
			{"short", "SECRET-PROMPT-BODY"},
			{"long", strings.Repeat("x", 100<<10)},
		} {
			t.Run(string(kind)+"/"+size.name, func(t *testing.T) {
				record := filepath.Join(t.TempDir(), "record")
				p := provider(t, kind, "fake-echo-args.sh", func(o *Options) {
					o.Env = append(os.Environ(), "GOOSE_TEST_RECORD="+record)
					o.TempDir = t.TempDir()
				})
				req := hello()
				req.Messages[0].Content = []llm.Part{&llm.Text{Text: size.prompt}}
				if _, err := p.Complete(context.Background(), attempt(req)); err != nil {
					t.Fatal(err)
				}
				body, err := os.ReadFile(record)
				if err != nil {
					t.Fatal(err)
				}
				args := strings.SplitN(string(body), "\n", 2)[0]
				if strings.Contains(args, size.prompt[:min(len(size.prompt), 64)]) {
					t.Fatalf("argv = %.200s: the prompt must never be an argument", args)
				}
				if !strings.Contains(string(body), "STDIN\tUser: ") {
					t.Fatalf("record = %.200s: the prompt must arrive on stdin instead", body)
				}
			})
		}
	}
}

func TestEnvironmentIsScrubbed(t *testing.T) {
	record := filepath.Join(t.TempDir(), "record")
	env := append(os.Environ(), "GOOSE_PROXY_KEY=secret-key", "GOOSE_TEST_RECORD="+record)
	p := provider(t, Claude, "fake-echo-args.sh", func(o *Options) {
		allow := append(DefaultEnvAllowlist(), "GOOSE_TEST_RECORD")
		o.Env = scrub(env, allow)
	})
	if _, err := p.Complete(context.Background(), attempt(hello())); err != nil {
		t.Fatal(err)
	}
	body, _ := os.ReadFile(record)
	if strings.Contains(string(body), "secret-key") {
		t.Fatal("a spawned agent received this proxy's own key")
	}
}

func TestConcurrencyGateQueuesRatherThanSheds(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", func(o *Options) { o.MaxConcurrent = 1 })
	release, err := p.Acquire(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	got := make(chan error, 1)
	go func() {
		next, err := p.Acquire(context.Background())
		if err == nil {
			next()
		}
		got <- err
	}()
	select {
	case err := <-got:
		t.Fatalf("err = %v: a call past the limit waits for a slot, since for a subscription backend there is often no next link to shed it to", err)
	case <-time.After(100 * time.Millisecond):
	}
	release()
	select {
	case err := <-got:
		if err != nil {
			t.Fatalf("the queued call was not given the slot that came free: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the slot was not returned")
	}
	if _, err := p.Acquire(context.Background()); err != nil {
		t.Fatalf("the slot was not returned: %v", err)
	}
}

func TestAQueuedCallEndsWithItsContext(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", func(o *Options) { o.MaxConcurrent = 1 })
	release, err := p.Acquire(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer release()

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := p.Acquire(ctx); err == nil {
		t.Fatal("a call whose deadline passed in the queue was given a slot that was never free")
	} else if e := llm.AsError(err); e.Kind != llm.KindTimeout || e.Sent {
		t.Fatalf("err = %+v: the caller is still there, its deadline is what ran out", e)
	}

	gone, hangUp := context.WithCancel(context.Background())
	time.AfterFunc(50*time.Millisecond, hangUp)
	if _, err := p.Acquire(gone); err == nil {
		t.Fatal("a caller that has gone was given a slot that was never free")
	} else if e := llm.AsError(err); e.Kind != llm.KindCancelled || e.Sent {
		t.Fatalf("err = %+v", e)
	}
}

func TestCancellationEndsTheChild(t *testing.T) {
	p := provider(t, Claude, "fake-slow.sh", nil)
	ctx, cancel := context.WithCancel(context.Background())
	s, err := p.Stream(ctx, attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	cancel()
	done := make(chan struct{})
	go func() {
		_, _ = wirecore.Fold(s, wirecore.FoldOptions{})
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("a cancelled invocation left its child running")
	}
}

func TestUnknownKindIsRefused(t *testing.T) {
	if _, err := New(Options{Kind: "nonsense"}); err == nil {
		t.Fatal("an unknown binary must be refused at construction")
	}
}

func TestUnknownSystemModeIsRefused(t *testing.T) {
	if _, err := New(Options{Kind: Claude, Binary: fake(t, "fake-claude.sh"), SystemMode: "fil"}); err == nil {
		t.Fatal("an unknown system mode must be refused at construction")
	}
	for _, mode := range []SystemMode{SystemFile, SystemArg, SystemAppend, SystemPrompt, SystemOff} {
		if _, err := New(Options{Kind: Claude, Binary: fake(t, "fake-claude.sh"), SystemMode: mode}); err != nil {
			t.Fatalf("%s: %v", mode, err)
		}
	}
}

func scrub(environ, allow []string) []string {
	allowed := map[string]bool{}
	for _, name := range allow {
		allowed[name] = true
	}
	var out []string
	for _, kv := range environ {
		name, _, ok := strings.Cut(kv, "=")
		if ok && allowed[name] {
			out = append(out, kv)
		}
	}
	return out
}

func TestCopilotDoesNotHandOverEveryToolByDefault(t *testing.T) {
	record := filepath.Join(t.TempDir(), "record")
	p := provider(t, Copilot, "fake-echo-args.sh", func(o *Options) {
		o.Env = append(os.Environ(), "GOOSE_TEST_RECORD="+record)
	})
	if _, err := p.Complete(context.Background(), attempt(hello())); err != nil {
		t.Fatal(err)
	}
	body, _ := os.ReadFile(record)
	if strings.Contains(string(body), "--allow-all-tools") {
		t.Fatalf("argv = %.200s: every tool on the host is not a default", body)
	}

	record = filepath.Join(t.TempDir(), "record")
	opted := provider(t, Copilot, "fake-echo-args.sh", func(o *Options) {
		o.Env = append(os.Environ(), "GOOSE_TEST_RECORD="+record)
		o.Tools = "all"
	})
	if _, err := opted.Complete(context.Background(), attempt(hello())); err != nil {
		t.Fatal(err)
	}
	body, _ = os.ReadFile(record)
	if !strings.Contains(string(body), "--allow-all-tools") {
		t.Fatalf("argv = %.200s: an operator who asks for it must get it", body)
	}
}

func TestUnrestrictableAgentIsReportedOnEveryCall(t *testing.T) {
	p := provider(t, Antigravity, "fake-echo-args.sh", nil)
	var diags llm.Diagnostics
	a := attempt(hello())
	a.Recorder = &diags
	if _, err := p.Complete(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	var found bool
	for _, d := range diags {
		if d.Code == llm.PolicyAgentUnrestricted {
			found = true
		}
	}
	if !found {
		t.Fatalf("diagnostics = %+v: an agent goose cannot restrain is a fact the caller needs", diags)
	}
}

// Stream notes each prepare diagnostic onto a with the caller's loss policy
// applied, and the chain notes that same, already-applied copy onto the
// stream once it holds it (chain.go). Stream must not also note the raw
// diagnostic onto the stream itself, or the chain's copy lands beside an
// unpolicied duplicate. Regression test for r3-agentcli-2.
func TestPrepareDiagnosticsReachTheStreamOnlyOnce(t *testing.T) {
	p := provider(t, Antigravity, "fake-echo-args.sh", nil)
	var noted llm.Diagnostics
	a := attempt(hello())
	a.Recorder = &noted
	s, err := p.Stream(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	// This is the chain's own step (chain.go), replayed here so the test does
	// not need the whole routing client to catch a duplicate that only shows
	// up once both sinks are merged, as a real call merges them.
	for _, d := range noted {
		s.Note(d)
	}
	for range s.Frames() {
	}
	n := 0
	for _, d := range s.Diagnostics() {
		if d.Code == llm.PolicyAgentUnrestricted {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("policy.agent_unrestricted noted %d times on the stream, want 1", n)
	}
}

func TestSandboxIsRefusedWhereItCannotBeEnforced(t *testing.T) {
	for _, kind := range []Kind{Claude, Antigravity, Copilot} {
		if _, err := New(Options{Kind: kind, Binary: fake(t, "fake-echo-args.sh"), Sandbox: "read-only"}); err == nil {
			t.Fatalf("%s: a sandbox that cannot be enforced must be refused, not ignored", kind)
		}
	}
	if _, err := New(Options{Kind: Codex, Binary: fake(t, "fake-echo-args.sh"), Sandbox: "read-only"}); err != nil {
		t.Fatalf("codex takes a sandbox: %v", err)
	}
}

func TestToolPolicyIsReportedPerBinary(t *testing.T) {
	cases := []struct {
		kind  Kind
		tools string
		loud  bool
		why   string
	}{
		{Claude, "", false, "an empty list disables claude's tools"},
		{Claude, "default", true, "default leaves the binary's own tools live"},
		{Copilot, "", false, "copilot acts on nothing without the flag"},
		{Copilot, "all", true, "every tool on the host was handed over"},
		{Antigravity, "", true, "this binary cannot be restricted at all"},
		{Codex, "", true, "the sandbox bounds what its tools reach, not whether they run"},
	}
	for _, c := range cases {
		p := provider(t, c.kind, "fake-echo-args.sh", func(o *Options) { o.Tools = c.tools })
		var diags llm.Diagnostics
		a := attempt(hello())
		a.Recorder = &diags
		if _, err := p.Complete(context.Background(), a); err != nil {
			t.Fatal(err)
		}
		var loud bool
		for _, d := range diags {
			if d.Code == llm.PolicyAgentUnrestricted {
				loud = true
			}
		}
		if loud != c.loud {
			t.Errorf("%s tools=%q reported = %v, want %v: %s", c.kind, c.tools, loud, c.loud, c.why)
		}
	}
}

func TestProbeChecksTheBinaryWithoutRunningIt(t *testing.T) {
	present, err := New(Options{ID: "cli", Kind: Claude, Binary: fake(t, "fake-claude.sh")})
	if err != nil {
		t.Fatal(err)
	}
	if err := present.Probe(context.Background()); err != nil {
		t.Fatalf("a binary that is there is ready: %v", err)
	}

	absent, err := New(Options{ID: "cli", Kind: Claude, Binary: "/nonexistent/agent-binary"})
	if err != nil {
		t.Fatal(err)
	}
	if err := absent.Probe(context.Background()); err == nil {
		t.Fatal("a binary that is not there cannot serve")
	}
}

func TestModelsReportsTheConfiguredModelOnly(t *testing.T) {
	with, err := New(Options{ID: "cli", Kind: Claude, Binary: fake(t, "fake-claude.sh"), Model: "claude-sonnet-5"})
	if err != nil {
		t.Fatal(err)
	}
	models, err := with.Models(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 1 || models[0].ID != "claude-sonnet-5" {
		t.Fatalf("models = %+v", models)
	}

	without, err := New(Options{ID: "cli", Kind: Claude, Binary: fake(t, "fake-claude.sh")})
	if err != nil {
		t.Fatal(err)
	}
	if models, err := without.Models(context.Background()); err != nil || len(models) != 0 {
		t.Fatalf("models = %+v, err = %v: an unconfigured binary names no model", models, err)
	}
}

func TestClaudeSummaryIsReconciledNotAdded(t *testing.T) {
	p, err := New(Options{ID: "cli", Kind: Claude, Binary: fake(t, "fake-claude-summary.sh")})
	if err != nil {
		t.Fatal(err)
	}
	s, err := p.Stream(context.Background(), &llm.Attempt{
		Request: &llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for range s.Frames() {
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	u := s.Usage()
	if u.Prompt != 200 || u.Completion != 20 {
		t.Fatalf("usage = %d/%d, want 200/20: the summary was counted as a third turn", u.Prompt, u.Completion)
	}
	if u.Cost == nil || u.Cost.Amount != 0.02 {
		t.Fatalf("cost = %+v: the price is on the summary and nowhere else", u.Cost)
	}
	if u.DurationMS != 1000 {
		t.Fatalf("duration = %d", u.DurationMS)
	}
}

func TestAToolResultIsCarriedAndDeclared(t *testing.T) {
	p, err := New(Options{Kind: Claude, Binary: "claude"})
	if err != nil {
		t.Fatal(err)
	}
	if !p.Capabilities().ToolResults {
		t.Fatal("a backend that folds a tool result into the prompt takes tool results")
	}
	_, prompt, _ := flatten(&llm.Request{Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "what is it"}}},
		{Role: llm.RoleTool, Content: []llm.Part{&llm.ToolResult{ID: "1", Content: []llm.Part{&llm.Text{Text: "42"}}}}},
	}}, "cli")
	if !strings.Contains(prompt, "42") {
		t.Fatalf("prompt = %q", prompt)
	}
}

func TestWhatThePromptCouldNotCarryIsReported(t *testing.T) {
	_, _, diags := flatten(&llm.Request{Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
		{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Thinking{Text: "hmm"}}},
	}}, "cli")
	if !diags.Has(llm.DropThinking) {
		t.Errorf("diagnostics = %v", diags.Codes())
	}
	if !diags.Has(llm.DropMessage) {
		t.Errorf("diagnostics = %v: the turn vanished without a word", diags.Codes())
	}
}

func TestTheWholeTurnShapeIsRead(t *testing.T) {
	p := provider(t, Claude, "fake-claude-whole-turn.sh", nil)
	text, usage := drain(t, p)
	if text != "whole answer" {
		t.Fatalf("text = %q", text)
	}
	if usage.Prompt != 11 || usage.Completion != 4 {
		t.Fatalf("usage = %+v", usage)
	}
	if usage.Cost == nil || usage.Cost.Amount != 0.002 {
		t.Fatalf("cost = %+v", usage.Cost)
	}
}

func TestAStreamedTurnIsNotRepeatedByTheLineThatClosesIt(t *testing.T) {
	p := provider(t, Claude, "fake-claude-partial-then-whole.sh", nil)
	text, usage := drain(t, p)
	if text != "whole answer" {
		t.Fatalf("text = %q: the deltas carried the turn, so restating it whole must not add a second copy", text)
	}
	if usage.Prompt != 11 || usage.Completion != 4 {
		t.Fatalf("usage = %+v", usage)
	}
}

func TestAnAnswerOnlyTheClosingLineCarriesStillArrives(t *testing.T) {
	p := provider(t, Claude, "fake-claude-only-result.sh", nil)
	text, usage := drain(t, p)
	if text != "late answer" {
		t.Fatalf("text = %q", text)
	}
	if usage.Prompt != 7 || usage.Completion != 3 {
		t.Fatalf("usage = %+v", usage)
	}
}

func drain(t *testing.T, p *Provider) (string, llm.Usage) {
	t.Helper()
	s, err := p.Stream(context.Background(), &llm.Attempt{
		Model: "claude-x", Recorder: llm.NopRecorder{},
		Request: &llm.Request{Model: "claude-x", Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	for f := range s.Frames() {
		for _, part := range f.Delta {
			if tx, ok := part.(*llm.Text); ok {
				text.WriteString(tx.Text)
			}
		}
	}
	if err := s.Err(); err != nil {
		t.Fatalf("stream: %v", err)
	}
	return text.String(), s.Usage()
}

func TestARunThatEndsInToolWorkSaysSo(t *testing.T) {
	p := provider(t, Codex, "fake-codex-tools.sh", nil)
	s, err := p.Stream(context.Background(), &llm.Attempt{
		Model: "codex", Recorder: llm.NopRecorder{},
		Request: &llm.Request{Model: "codex", Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var calls []string
	stop := llm.StopNone
	for f := range s.Frames() {
		for _, part := range f.Delta {
			if tu, ok := part.(*llm.ToolUse); ok {
				calls = append(calls, tu.Name)
			}
		}
		if f.Stop != llm.StopNone {
			stop = f.Stop
		}
	}
	if len(calls) != 1 || calls[0] != "command_execution" {
		t.Fatalf("calls = %v", calls)
	}
	if stop != llm.StopToolUse {
		t.Fatalf("stop = %q: a turn that ended in a tool call has not finished answering", stop)
	}
}

func TestTheAnthropicShapedCopilotStreamIsRead(t *testing.T) {
	p := provider(t, Copilot, "fake-copilot-anthropic.sh", nil)
	text, usage := drain(t, p)
	if text != "copilot answered" {
		t.Fatalf("text = %q", text)
	}
	if usage.Prompt != 5 || usage.Completion != 2 {
		t.Fatalf("usage = %+v", usage)
	}
}

// Anthropic's framing as its own API writes it is read whole, the input a turn
// was given, cached and not, among it.
func TestTheAnthropicFramingAsItsAPIWritesItIsRead(t *testing.T) {
	for _, script := range []string{"fake-copilot-anthropic-sse.sh", "fake-copilot-anthropic-sse-start.sh"} {
		p := provider(t, Copilot, script, nil)
		resp, err := p.Complete(context.Background(), attempt(hello()))
		if err != nil {
			t.Fatalf("%s: %v", script, err)
		}
		if text := llm.TextOf(resp.Choices[0].Message.Content); text != "answered" || !resp.Whole {
			t.Fatalf("%s: text = %q, whole = %v", script, text, resp.Whole)
		}
		if u := resp.Usage; u.Prompt < 100 || u.CacheRead != 90 || u.Completion != 7 {
			t.Fatalf("%s: usage = %+v: what the turn was given was not counted as it was said", script, u)
		}
		// Said again on the delta that closes the turn, what it wrote to the
		// cache is counted beside what it read.
		if u := resp.Usage; script == "fake-copilot-anthropic-sse.sh" && (u.CacheWrite != 20 || u.Prompt != 120) {
			t.Fatalf("%s: usage = %+v: what the turn wrote to the cache went uncounted", script, u)
		}
	}
}

// A run that ended without saying why is refused as a stream of it is, and
// let through as one is where the caller's policy allows it.
func TestARunWithNoFinishIsHeldToThePolicyAsAStreamIs(t *testing.T) {
	p := provider(t, Copilot, "fake-copilot-cut.sh", nil)
	if _, err := p.Complete(context.Background(), attempt(hello())); err == nil {
		t.Fatal("a run that never said why it ended was taken for whole")
	}
	a := attempt(hello())
	a.Policy = llm.LossPolicy{Allow: []string{llm.WireNoFinish}}
	resp, err := p.Complete(context.Background(), a)
	if err != nil {
		t.Fatalf("err = %v: what the caller allows on a stream was refused unstreamed", err)
	}
	// Let through, it is still not the whole bill, and it says so once.
	if resp.Whole || !slices.ContainsFunc(resp.Usage.Anomalies, func(an llm.Anomaly) bool { return an.Code == llm.AnomalyOutputUnknown }) {
		t.Fatalf("whole = %v, usage = %+v: a run cut short was booked as the whole bill", resp.Whole, resp.Usage)
	}
	for _, script := range []string{"fake-copilot-cut.sh", "fake-copilot-one-cut.sh"} {
		noted := new(llm.Diagnostics)
		a = attempt(hello())
		a.Policy, a.Recorder = llm.LossPolicy{Allow: []string{llm.WireNoFinish}}, noted
		resp, err = provider(t, Copilot, script, nil).Complete(context.Background(), a)
		if err != nil {
			t.Fatal(err)
		}
		// Said once to the attempt, whose copy the answer's gives way to.
		if said := len(noted.Find(llm.WireNoFinish)); said != 1 || len(resp.Diagnostics.Find(llm.WireNoFinish)) > 1 {
			t.Fatalf("%s: said %d times that the run ended without a finish reason", script, said)
		}
	}
}

// A turn framed as Anthropic's that says it stopped for a tool hands over the
// call it made, and the thinking before it, rather than a stop with no call.
func TestAnAnthropicShapedCopilotTurnHandsOverItsCall(t *testing.T) {
	p := provider(t, Copilot, "fake-copilot-anthropic-tool.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	var call *llm.ToolUse
	var thought string
	for _, part := range resp.Choices[0].Message.Content {
		switch v := part.(type) {
		case *llm.ToolUse:
			call = v
		case *llm.Thinking:
			thought += v.Text
		}
	}
	if resp.Choices[0].Stop != llm.StopToolUse || call == nil || call.Name != "search" || string(call.Args) != `{"q":"goose"}` {
		t.Fatalf("stop = %q, call = %+v: a stop for a tool came without its call", resp.Choices[0].Stop, call)
	}
	if thought != "look it up" {
		t.Fatalf("thinking = %q: what the turn thought went nowhere", thought)
	}
}

// A block a framed turn carries that goose does not read is named, not dropped
// without a word, and the blocks it does read are not.
func TestAFramedBlockNotReadIsNamed(t *testing.T) {
	p := provider(t, Copilot, "fake-copilot-anthropic.sh", nil)
	named := func(line string) []string {
		frames, err := copilotParse(p, []byte(line), &state{})
		if err != nil {
			t.Fatal(err)
		}
		var fields []string
		for _, f := range frames {
			for _, d := range f.Diagnostics {
				if d.Code == llm.DropUnknownBlock {
					fields = append(fields, d.Field)
				}
			}
		}
		return fields
	}
	for line, want := range map[string]string{
		`{"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"x"}}`:                 "redacted_thinking",
		`{"type":"content_block_start","index":1,"content_block":{"type":"server_tool_use","id":"s","name":"web_search"}}`: "server_tool_use",
		`{"type":"content_block_delta","index":2,"delta":{"type":"citations_delta","citation":{"cited_text":"x"}}}`:        "citations_delta",
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`:                               "",
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`:                               "",
	} {
		if got := named(line); want == "" && len(got) > 0 || want != "" && !slices.Equal(got, []string{want}) {
			t.Fatalf("%s: named %v, want %q", line, got, want)
		}
	}
}

// A turn's stop, where it does not say one, is made up from what it produced,
// not from a call an earlier turn made.
func TestAnAnthropicShapedCopilotTurnStopsOnWhatItMade(t *testing.T) {
	p := provider(t, Copilot, "fake-copilot-anthropic-tool-then-thought.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	if stop := resp.Choices[0].Stop; stop != llm.StopEnd {
		t.Fatalf("stop = %q: a turn that only thought took the stop of the call before it", stop)
	}
}

// Each turn of an Anthropic-framed run that does not say why it stopped is
// taken to have ended as the run's last does, an empty one among them.
func TestEveryAnthropicShapedCopilotTurnEnds(t *testing.T) {
	p := provider(t, Copilot, "fake-copilot-anthropic-turns.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err != nil || !resp.Whole || llm.TextOf(resp.Choices[0].Message.Content) != "one two" {
		t.Fatalf("resp = %+v, err = %v: a later turn was taken for one cut short", resp, err)
	}
}

func TestARequestOverTheRouteBoundIsNotSpawned(t *testing.T) {
	p, err := New(Options{ID: "cli", Kind: Claude, Binary: fake(t, "fake-claude.sh")})
	if err != nil {
		t.Fatal(err)
	}
	a := &llm.Attempt{
		Model: "m", Recorder: llm.NopRecorder{},
		Limits:  llm.Limits{MaxRequestBytes: 8},
		Request: &llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: strings.Repeat("x", 64)}}}}},
	}
	_, err = p.Stream(context.Background(), a)
	e := llm.AsError(err)
	if e == nil || e.Code != llm.PolicyBodyTooLarge {
		t.Fatalf("err = %v: the bound is the route's, whatever the backend is", err)
	}
	if e.Sent {
		t.Fatal("nothing was spawned, so nothing was billed")
	}
}

func TestTheConfiguredTimeoutEndsTheChild(t *testing.T) {
	p := provider(t, Claude, "fake-slow.sh", func(o *Options) { o.Timeout = 300 * time.Millisecond })
	s, err := p.Stream(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() {
		_, _ = wirecore.Fold(s, wirecore.FoldOptions{})
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("the invocation outlived the timeout it was given")
	}
}

func TestAnAnswerOverTheRouteBoundIsRefused(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	a := attempt(hello())
	a.Limits = llm.Limits{MaxResponseBytes: 4}
	s, err := p.Stream(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = wirecore.Fold(s, wirecore.FoldOptions{})
	e := llm.AsError(s.Err())
	if e == nil || e.Code != llm.PolicyBodyTooLarge {
		t.Fatalf("err = %v: an answer past the bound is refused, not served", s.Err())
	}
}

func TestTheBinarysOwnTurnCountIsKept(t *testing.T) {
	p := provider(t, Claude, "fake-claude-turns.sh", nil)
	s, err := p.Stream(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := wirecore.Fold(s, wirecore.FoldOptions{}); err != nil {
		t.Fatal(err)
	}
	if got := s.Usage().Turns; got != 5 {
		t.Fatalf("turns = %d, want 5: the binary said how many it billed", got)
	}
}

func TestCodexToolArgumentsCarryTheCallNotItsLabel(t *testing.T) {
	raw := json.RawMessage(`{"id":"i2","type":"command_execution","name":"shell","message":"running","command":"ls -la"}`)
	got := string(codexToolArgs(raw))
	for _, gone := range []string{`"id"`, `"type"`, `"name"`, `"message"`} {
		if strings.Contains(got, gone) {
			t.Fatalf("args = %s: %s names the call, it does not describe it", got, gone)
		}
	}
	if !strings.Contains(got, `"command":"ls -la"`) {
		t.Fatalf("args = %s: what the tool was asked to do must survive", got)
	}
}

func TestARestatedTurnStillCarriesWhatTheDeltasCouldNot(t *testing.T) {
	kept := unstreamed([]llm.Part{
		&llm.Text{Text: "streamed"},
		&llm.Thinking{Text: "streamed"},
		&llm.ToolUse{ID: "t1", Name: "search"},
		&llm.Thinking{Redacted: []byte("opaque")},
		&llm.Raw{Vendor: "anthropic", Type: "server_tool_use"},
	})
	if len(kept) != 2 {
		t.Fatalf("kept = %+v: only the blocks no stream event spells out survive the restatement", kept)
	}
	if th, ok := kept[0].(*llm.Thinking); !ok || len(th.Redacted) == 0 {
		t.Fatalf("kept[0] = %+v: redacted thinking has no delta to arrive on", kept[0])
	}
	if raw, ok := kept[1].(*llm.Raw); !ok || raw.Type != "server_tool_use" {
		t.Fatalf("kept[1] = %+v: a block this parser has no event for must not be dropped", kept[1])
	}
}

func TestAServerToolsStreamedInputIsNotTheClientsCall(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	st := &state{}
	var args strings.Builder
	for _, line := range []string{
		`{"type":"stream_event","event":{"type":"message_start","message":{"id":"m"}}}`,
		`{"type":"stream_event","event":{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_1","name":"search"}}}`,
		`{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":1}"}}}`,
		`{"type":"stream_event","event":{"type":"content_block_start","index":1,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search"}}}`,
		`{"type":"stream_event","event":{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"goose\"}"}}}`,
	} {
		frames, err := claudeParse(p, []byte(line), st)
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range frames {
			for _, tu := range llm.ToolUses(f.Delta) {
				if *tu.Index != 0 {
					t.Fatalf("call %d = %+v: a server tool's input opened a call for the client to run", *tu.Index, tu)
				}
				args.Write(tu.Args)
			}
		}
	}
	if args.String() != `{"q":1}` {
		t.Fatalf("args = %s: a server tool's input was written into the client's call", args.String())
	}
}

func TestAgentsAreGatedByDefault(t *testing.T) {
	p, err := New(Options{Kind: Claude, Binary: fake(t, "fake-claude.sh"), Env: os.Environ()})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = p.Close(context.Background()) })
	if p.gate == nil {
		t.Fatal("every call forks a whole agent CLI, so an ungated provider is bounded only by the host's memory")
	}
	if cap(p.gate) != DefaultMaxConcurrent {
		t.Fatalf("gate = %d, want %d", cap(p.gate), DefaultMaxConcurrent)
	}

	off, err := New(Options{Kind: Claude, Binary: fake(t, "fake-claude.sh"), Env: os.Environ(), MaxConcurrent: -1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = off.Close(context.Background()) })
	if off.gate != nil {
		t.Fatal("a negative limit is how an operator asks for no gate at all")
	}
}

func TestASessionHandleMustLookLikeOne(t *testing.T) {
	for _, bad := range []string{"--sandbox=danger-full-access", "-x", "a b", "a;b", "a$(id)", ""} {
		if safeSession(bad) {
			t.Fatalf("%q was accepted: this reaches a child process's argument list", bad)
		}
	}
	for _, good := range []string{"sess-42", "t1", "01JABC.def:ghi", "a_b-c"} {
		if !safeSession(good) {
			t.Fatalf("%q was refused: this is what the binaries actually issue", good)
		}
	}
}

func TestAModelThatReadsAsAFlagIsRefused(t *testing.T) {
	for _, kind := range []Kind{Claude, Codex, Antigravity, Copilot} {
		t.Run(string(kind), func(t *testing.T) {
			record := filepath.Join(t.TempDir(), "record")
			p := provider(t, kind, "fake-echo-args.sh", func(o *Options) {
				o.Env = append(os.Environ(), "GOOSE_TEST_RECORD="+record)
				o.TempDir = t.TempDir()
			})
			req := hello()
			req.Model = "--yolo"
			a := attempt(req)
			a.Model = ""
			_, err := p.Complete(context.Background(), a)
			if e := llm.AsError(err); e == nil || e.Kind != llm.KindInvalidRequest || e.Sent {
				t.Fatalf("err = %v: a request's model goes into the child's argument list", err)
			}
			if _, err := os.Stat(record); !os.IsNotExist(err) {
				t.Fatal("the binary was run with a model that could read as one of its flags")
			}

			if _, err := p.Complete(context.Background(), attempt(hello())); err != nil {
				t.Fatalf("a model named as models are named must still reach the binary: %v", err)
			}
		})
	}
}

// Tools is false because none of these binaries takes a caller's tool
// definitions: they run their own, and a caller that offers tools is told they
// were dropped. Thinking is false because none of them is given a thinking
// setting, so a caller that asks for one is told rather than ignored; an
// effort reaches those that take one.
func TestTheCapabilitiesAreWhatTheBinariesTake(t *testing.T) {
	for kind, effort := range map[Kind]bool{Claude: true, Codex: true, Antigravity: false, Copilot: true} {
		caps := provider(t, kind, "fake-echo-args.sh", nil).Capabilities()
		if caps.Tools || caps.ToolChoice || caps.MCPServers {
			t.Errorf("%s: caps = %+v: no tool definition reaches the binary", kind, caps)
		}
		if caps.Thinking || caps.Effort != effort {
			t.Errorf("%s: caps = %+v: a thinking setting reaches no binary, and an effort only one that takes it", kind, caps)
		}
	}
}

func TestOneCallersSessionIsNotAnothersToResume(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	p.remember("sess-42", llm.Credential{Key: "tenant-a"}.Digest())

	req := hello()
	a := attempt(req)
	a.Session = "sess-42"
	a.Credential = llm.Credential{Key: "tenant-b"}
	var diags llm.Diagnostics
	a.Recorder = &diags

	in, _, err := p.prepare(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	if in.Session != "" {
		t.Fatal("another caller's conversation was taken up, with its history and its working directory")
	}

	a2 := attempt(hello())
	a2.Session = "sess-42"
	a2.Credential = llm.Credential{Key: "tenant-a"}
	in2, _, err := p.prepare(context.Background(), a2)
	if err != nil {
		t.Fatal(err)
	}
	if in2.Session != "sess-42" {
		t.Fatal("the caller it was issued to must still be able to resume it")
	}
}

// Callers the proxy tells apart only by the keys it gave them are told apart
// here too: one does not take up another's conversation, nor one goose never
// issued.
func TestOneKeysSessionIsNotAnothersToResume(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	a := usage.WithCaller(context.Background(), "tenant-a")
	b := usage.WithCaller(context.Background(), "tenant-b")
	p.remember("sess-42", ownerOf(a, &llm.Attempt{Credential: llm.Credential{Key: "dummy"}}))
	for _, c := range []struct {
		ctx     context.Context
		session string
		resumed bool
	}{{b, "sess-42", false}, {b, "someone-elses", false}, {a, "sess-42", true}} {
		at := attempt(hello())
		at.Session = c.session
		// A credential both send, such as a placeholder, makes them no one.
		at.Credential = llm.Credential{Key: "dummy"}
		in, _, err := p.prepare(c.ctx, at)
		if err != nil {
			t.Fatal(err)
		}
		if resumed := in.Session != ""; resumed != c.resumed {
			t.Fatalf("%s by %s: resumed = %v", c.session, usage.CallerOf(c.ctx), resumed)
		}
	}
}

// Every flag goose writes is one the binary has. A CLI is free to rename or
// drop one between releases, and the first anyone would hear of it is a call
// failing in production, so the binary itself is asked where there is one.
func TestTheFlagsTheseBinariesAreGivenExist(t *testing.T) {
	for _, tc := range []struct {
		binary string
		flags  []string
	}{
		{"claude", []string{
			"--output-format", "--include-partial-messages", "--model", "--resume",
			"--system-prompt-file", "--append-system-prompt", "--system-prompt",
			"--max-turns", "--tools",
		}},
		{"copilot", []string{"--output-format", "--no-ask-user", "--allow-all-tools", "--model", "--resume"}},
	} {
		t.Run(tc.binary, func(t *testing.T) {
			path, err := exec.LookPath(tc.binary)
			if err != nil {
				t.Skipf("%s is not installed here, so its own grammar cannot be asked", tc.binary)
			}
			for _, flag := range tc.flags {
				ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
				cmd := exec.CommandContext(ctx, path, flag)
				cmd.Stdin = strings.NewReader("")
				out, _ := cmd.CombinedOutput()
				cancel()
				// A flag that exists but was given no value says so; one that
				// does not exist is refused as unknown.
				for _, unknown := range []string{"unknown option", "unexpected argument", "unknown flag", "unrecognized"} {
					if bytes.Contains(bytes.ToLower(out), []byte(unknown)) {
						t.Errorf("%s %s: %s", tc.binary, flag, bytes.TrimSpace(out))
					}
				}
			}
		})
	}
}

// The order matters: codex takes its own flags before the subcommand, and a
// flag written after `resume` is read as a positional argument and refused.
// Run against the real binary where there is one, since the grammar is its.
func TestTheCodexArgumentsParse(t *testing.T) {
	binary, err := exec.LookPath("codex")
	if err != nil {
		t.Skip("codex is not installed here, so its own grammar cannot be asked")
	}
	for _, tc := range []struct {
		name string
		in   invocation
	}{
		{"a fresh session", invocation{Model: "gpt-5"}},
		{"a resumed one", invocation{Model: "gpt-5", Session: "00000000-0000-0000-0000-000000000000"}},
		{"no model", invocation{}},
		{"an effort", invocation{Model: "gpt-5", Effort: "xhigh"}},
		{"an effort, resumed", invocation{Effort: "low", Session: "00000000-0000-0000-0000-000000000000"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := codexArgs(&Provider{}, tc.in)
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			cmd := exec.CommandContext(ctx, binary, args...)
			cmd.Stdin = strings.NewReader("")
			out, _ := cmd.CombinedOutput()
			// An empty prompt stops it before it reaches the network, which is
			// past the point where the arguments have already been read.
			if bytes.Contains(out, []byte("unexpected argument")) ||
				bytes.Contains(out, []byte("unrecognized subcommand")) {
				t.Fatalf("codex %s: %s", strings.Join(args, " "), out)
			}
		})
	}
}

func TestSystemTurnsAreSetApartInTheSystemPrompt(t *testing.T) {
	system, _, _ := flatten(&llm.Request{Messages: []llm.Message{
		{Role: llm.RoleSystem, Content: []llm.Part{&llm.Text{Text: "be brief"}}},
		{Role: llm.RoleDeveloper, Content: []llm.Part{&llm.Text{Text: "x"}}},
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}}, "cli")
	if system != "be brief\n\nx" {
		t.Fatalf("system = %q: the turns ran together", system)
	}
}

// A conversation flattened to text has no place for a participant's name,
// which is named as not sent rather than dropped without a word.
func TestAParticipantsNameIsNamedAsNotSent(t *testing.T) {
	_, prompt, diags := flatten(&llm.Request{Messages: []llm.Message{
		{Role: llm.RoleUser, Name: "bob", Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}}, "cli")
	if strings.Contains(prompt, "bob") || !slices.ContainsFunc(diags, func(d llm.Diagnostic) bool { return d.Code == llm.DropExtraField && d.Field == "name" }) {
		t.Fatalf("prompt %q, diagnostics %+v: the name went without a word", prompt, diags)
	}
}

// A run that said it failed before its answer had run to its end is not taken
// for one that ran to it, read whole or read up to the failure; one that
// finished its answer and then said it failed is.
func TestARunThatFailedIsWholeOnlyWhereItsAnswerWas(t *testing.T) {
	for _, c := range []struct {
		kind   Kind
		script string
		whole  bool
	}{
		{Claude, "fake-claude-fail.sh", false}, {Claude, "fake-claude-out-of-turns.sh", true},
		{Claude, "fake-claude-second-turn-fails.sh", false}, {Copilot, "fake-copilot-second-turn-fails.sh", false},
		{Copilot, "fake-copilot-cut.sh", false}, {Claude, "fake-claude-first-turn-cut.sh", false},
	} {
		script, whole := c.script, c.whole
		p := provider(t, c.kind, script, nil)
		resp, err := p.Complete(context.Background(), attempt(hello()))
		if err == nil || resp == nil || resp.Whole != whole {
			t.Fatalf("%s: whole = %v, err = %v", script, resp != nil && resp.Whole, err)
		}
		s, err := p.Stream(context.Background(), attempt(hello()))
		if err != nil {
			t.Fatal(err)
		}
		for f := range s.Frames() {
			if f.Err != nil {
				break
			}
		}
		_ = s.Close()
		if s.Whole() != whole {
			t.Fatalf("%s streamed: whole = %v", script, s.Whole())
		}
	}
}

// A closing line that names an upstream failure is the failure's words, not an
// answer, whatever it calls itself.
func TestAFailuresWordsAreNotTakenForTheAnswer(t *testing.T) {
	p := provider(t, Claude, "fake-claude-status-only.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err == nil || resp == nil || strings.Contains(llm.TextOf(resp.Choices[0].Message.Content), "Overloaded") {
		t.Fatalf("err = %v, answer %+v: the failure was served as the answer", err, resp)
	}
}

// What the folding of a binary's stream notes is noted as the attempt notes
// anything: named for its backend and weighed by its policy.
func TestWhatTheFoldNotesIsWeighed(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	noted := new(llm.Diagnostics)
	a := attempt(hello())
	a.Provider, a.Recorder, a.Limits.MaxBufferBytes = "cli", noted, 4
	a.Policy = llm.LossPolicy{Allow: []string{llm.WireBufferFull}}
	_, _ = p.Complete(context.Background(), a)
	full := noted.Find(llm.WireBufferFull)
	if len(full) == 0 || full[0].Severity != llm.SeverityInfo || full[0].Provider != "cli" {
		t.Fatalf("noted %+v: the fold's note was not weighed as the attempt's are", full)
	}
}

// A binary that said its run failed has no stop made up for it afterwards,
// and one framed as Anthropic's says why its turn stopped.
func TestNoStopIsMadeUpAfterAFailureAndOneSaidIsKept(t *testing.T) {
	p := provider(t, Codex, "fake-codex.sh", nil)
	st := &state{}
	for _, line := range []string{`{"type":"turn.failed","error":{"message":"no"}}`, `{"type":"turn.completed","usage":{"input_tokens":1}}`} {
		frames, err := codexParse(p, []byte(line), st)
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range frames {
			if f.Stop != llm.StopNone {
				t.Fatalf("%s: stop = %q made up after the run failed", line, f.Stop)
			}
		}
	}
	frames, err := copilotParse(p, []byte(`{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":3}}`), &state{})
	if err != nil || len(frames) != 1 || frames[0].Stop != llm.StopLength {
		t.Fatalf("frames = %+v (%v): the stop the turn said was not kept", frames, err)
	}
}

// A caller that keeps no notes of its own is handed what folding noted on the
// answer, as before the attempt weighed them.
func TestWhatTheFoldNotesStaysOnTheAnswerWithoutARecorder(t *testing.T) {
	p := provider(t, Claude, "fake-claude.sh", nil)
	a := &llm.Attempt{Request: hello(), Model: "test-model"}
	a.Limits.MaxBufferBytes = 4
	resp, _ := p.Complete(context.Background(), a)
	if resp == nil || !resp.Diagnostics.Has(llm.WireBufferFull) {
		t.Fatalf("answer = %+v: what folding noted went nowhere", resp)
	}
}

// Each turn framed as Anthropic's says why it stopped, not only the first.
func TestEveryAnthropicFramedTurnKeepsItsStop(t *testing.T) {
	p := provider(t, Codex, "fake-codex.sh", nil)
	st := &state{}
	var stops []llm.StopReason
	for _, line := range []string{
		`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":3}}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`,
	} {
		frames, err := copilotParse(p, []byte(line), st)
		if err != nil || len(frames) != 1 {
			t.Fatalf("frames = %+v (%v)", frames, err)
		}
		stops = append(stops, frames[0].Stop)
	}
	if stops[0] != llm.StopToolUse || stops[1] != llm.StopEnd {
		t.Fatalf("stops = %v: a later turn's stop was not the one it said", stops)
	}
}

// A run cut off while it was still at work, a turn having stopped to call a
// tool, is not whole: what it went on to ask was never said.
func TestARunCutOffAfterATurnIsNotWhole(t *testing.T) {
	p := provider(t, Claude, "fake-claude-tool-then-wait.sh", nil)
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	resp, err := p.Complete(ctx, attempt(hello()))
	if err == nil || resp == nil || resp.Whole {
		t.Fatalf("whole = %v, err = %v: a run cut off was taken for one that ended", resp != nil && resp.Whole, err)
	}
}

// No binary that said its run failed has a stop made up for it afterwards.
func TestNoStopIsMadeUpAfterAnyBinarySaidItFailed(t *testing.T) {
	p := provider(t, Codex, "fake-codex.sh", nil)
	for name, c := range map[string]struct {
		parse func(*Provider, []byte, *state) ([]*llm.Frame, error)
		lines []string
	}{
		"codex":          {codexParse, []string{`{"type":"error","message":"no"}`, `{"type":"turn.failed","error":{"message":"no"}}`, `{"type":"turn.completed","usage":{"input_tokens":1}}`}},
		"gemini":         {antigravityParse, []string{`{"type":"error","severity":"error","message":"no"}`, `{"type":"result","status":"error","error":{"type":"x","message":"no"},"stats":{"input_tokens":1}}`}},
		"copilot":        {copilotParse, []string{`{"type":"error","error":{"message":"no"}}`, `{"type":"completed","usage":{"input_tokens":1}}`}},
		"copilot stated": {copilotParse, []string{`{"type":"error","error":{"message":"no"}}`, `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":1}}`}},
	} {
		st := &state{}
		for _, line := range c.lines {
			frames, err := c.parse(p, []byte(line), st)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			for _, f := range frames {
				if f.Stop != llm.StopNone {
					t.Fatalf("%s: %s: stop = %q made up after the run failed", name, line, f.Stop)
				}
			}
		}
	}
}

// A line whose text comes in many pieces is read in time its pieces take.
func TestACopilotLineOfManyPiecesIsReadInTimeItTakes(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	pieces := strings.TrimSuffix(strings.Repeat(`{"type":"text","text":"x"},`, 600000), ",")
	start := time.Now()
	if text := jsonText(json.RawMessage("[" + pieces + "]")); len(text) != 600000 {
		t.Fatalf("read %d bytes of 600000", len(text))
	}
	if took := time.Since(start); took > 2*time.Second {
		t.Fatalf("took %v: the text was copied again for every piece", took)
	}
}

// A reader that leaves a run early has not had it fail: a binary that had
// already finished is not reported as cancelled by the stream's own close.
func TestLeavingARunEarlyIsNoFailure(t *testing.T) {
	p := provider(t, Claude, "fake-claude-cited.sh", nil)
	for i := range 20 {
		s, err := p.Stream(context.Background(), attempt(hello()))
		if err != nil {
			t.Fatal(err)
		}
		for range s.Frames() {
			break
		}
		time.Sleep(20 * time.Millisecond)
		if err := s.Close(); err != nil || s.Err() != nil {
			t.Fatalf("run %d: closing after the reader left failed: %v, %v", i, err, s.Err())
		}
	}
}

// withHelper is a provider in front of a binary whose tool left a helper
// running, and where that helper's pid will be.
func withHelper(t *testing.T, env ...string) (*Provider, string) {
	t.Helper()
	pidfile := filepath.Join(t.TempDir(), "helper.pid")
	p := provider(t, Claude, "fake-claude-helper.sh", func(o *Options) {
		o.Env = append(append(os.Environ(), "GOOSE_TEST_PIDFILE="+pidfile), env...)
		o.Grace = 300 * time.Millisecond
	})
	return p, pidfile
}

func helperPid(t *testing.T, pidfile string) int {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
		b, _ := os.ReadFile(pidfile)
		if pid, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil && pid > 0 {
			t.Cleanup(func() { _ = exec.Command("kill", "-9", strconv.Itoa(pid)).Run() })
			return pid
		}
	}
	t.Fatal("the helper never said where it was")
	return 0
}

// helperRunning says the helper is still there a moment after the run ended.
func helperRunning(pid int) bool {
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(50 * time.Millisecond) {
		if exec.Command("kill", "-0", strconv.Itoa(pid)).Run() != nil {
			return false
		}
	}
	return true
}

// A run cancelled, out of time or left early ends what its binary started,
// though that ignores the hint the binary is given.
func TestARunCutShortEndsWhatItsBinaryStarted(t *testing.T) {
	for _, how := range []string{"cancelled", "timed out", "closed"} {
		t.Run(how, func(t *testing.T) {
			p, pidfile := withHelper(t, "GOOSE_TEST_SLOW=1")
			if how == "timed out" {
				p.opts.Timeout = 300 * time.Millisecond
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			s, err := p.Stream(ctx, attempt(hello()))
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Prime(); err != nil {
				t.Fatal(err)
			}
			pid := helperPid(t, pidfile)
			time.Sleep(200 * time.Millisecond)
			switch how {
			case "cancelled":
				cancel()
				_, _ = wirecore.Fold(s, wirecore.FoldOptions{})
			case "timed out":
				_, _ = wirecore.Fold(s, wirecore.FoldOptions{})
			}
			_ = s.Close()
			if helperRunning(pid) {
				t.Fatalf("%s: the helper the binary started, %d, outlived the run", how, pid)
			}
		})
	}
}

// A binary asked to stop part-way through its answer was cut short, though it
// exits 0 when interrupted: the run reads as the timeout or the cancellation
// it was, not as an answer that came to its end or a backend's failure.
func TestARunInterruptedPartWayIsCutShortThoughItsBinaryExitsCleanly(t *testing.T) {
	for _, tc := range []struct {
		how  string
		want llm.ErrorKind
	}{{"timed out", llm.KindTimeout}, {"cancelled", llm.KindCancelled}} {
		t.Run(tc.how, func(t *testing.T) {
			p := provider(t, Claude, "fake-claude-cut-clean.sh", func(o *Options) {
				o.Grace = time.Second
				if tc.want == llm.KindTimeout {
					o.Timeout = 300 * time.Millisecond
				}
			})
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if tc.want == llm.KindCancelled {
				time.AfterFunc(300*time.Millisecond, cancel)
			}
			s, err := p.Stream(ctx, attempt(hello()))
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			_, err = wirecore.Fold(s, wirecore.FoldOptions{})
			if e := llm.AsError(err); e == nil || e.Kind != tc.want {
				t.Fatalf("err = %v: a run %s part-way is not its answer's end", err, tc.how)
			}
		})
	}
}

// A binary that answered in full and exited cleanly has succeeded, and at once,
// whatever a helper it left behind still holds of its output; the helper ends
// with it where it can be reached.
func TestARunIsWholeThoughItsBinaryLeftAHelperHoldingItsOutput(t *testing.T) {
	for _, hold := range []string{"stdout", "stderr", "escaped"} {
		t.Run(hold, func(t *testing.T) {
			p, pidfile := withHelper(t, "GOOSE_TEST_HOLD="+hold)
			p.opts.Timeout = 5 * time.Second
			start := time.Now()
			resp, err := p.Complete(context.Background(), attempt(hello()))
			took := time.Since(start)
			pid := helperPid(t, pidfile)
			if err != nil || resp == nil || !resp.Whole || llm.TextOf(resp.Choices[0].Message.Content) != "done" {
				t.Fatalf("resp = %+v, err = %v: a run that answered and exited cleanly failed", resp, err)
			}
			if took > 2*time.Second {
				t.Fatalf("took %v: the run was held open by what its binary left behind", took)
			}
			if hold != "escaped" && helperRunning(pid) {
				t.Fatalf("the helper the binary left, %d, outlived the run", pid)
			}
		})
	}
}

// A system prompt's file is there for the run it was written for and goes with
// it, and one for a request refused before it ran is never written.
func TestASystemPromptFileLastsAsLongAsItsRun(t *testing.T) {
	tmp := t.TempDir()
	p := provider(t, Claude, "fake-claude-system-file.sh", func(o *Options) { o.TempDir = tmp })
	for i := range 3 {
		req := hello()
		system := "be brief " + strconv.Itoa(i)
		req.System = []llm.Part{&llm.Text{Text: system}}
		resp, err := p.Complete(context.Background(), attempt(req))
		if err != nil || llm.TextOf(resp.Choices[0].Message.Content) != system {
			t.Fatalf("resp = %+v, err = %v: the binary did not read its system prompt", resp, err)
		}
	}
	req := hello()
	req.System = []llm.Part{&llm.Text{Text: strings.Repeat("x", 4096)}}
	a := attempt(req)
	a.Limits.MaxRequestBytes = 1024
	if _, err := p.Complete(context.Background(), a); llm.AsError(err) == nil || llm.AsError(err).Code != llm.PolicyBodyTooLarge {
		t.Fatalf("err = %v", err)
	}
	var left []string
	_ = filepath.WalkDir(tmp, func(path string, d os.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			left = append(left, filepath.Base(path))
		}
		return nil
	})
	if len(left) > 0 {
		t.Fatalf("left on disk once every run had ended: %v", left)
	}
}

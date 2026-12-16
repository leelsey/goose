// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"context"
	"strings"
	"testing"

	"github.com/leelsey/goose/llm"
)

// Codex says a warning as an error item and a retry as an error event, and
// goes on to answer. Neither is the run failing: only a turn that says it
// failed is.
func TestACodexNoticeIsNotAFailure(t *testing.T) {
	p := provider(t, Codex, "fake-codex-notices.sh", nil)
	for _, redact := range []bool{false, true} {
		a := attempt(hello())
		a.Redact = redact
		resp, err := p.Complete(context.Background(), a)
		if err != nil {
			t.Fatalf("redact %v: a run that warned and went on was failed: %v", redact, err)
		}
		if got := llm.TextOf(resp.Choices[0].Message.Content); got != "done" || resp.Choices[0].Stop != llm.StopEnd {
			t.Fatalf("redact %v: answer = %q, stop = %q", redact, got, resp.Choices[0].Stop)
		}
		if resp.Usage.Prompt != 20 || resp.Session != "thread-9" {
			t.Fatalf("redact %v: usage = %+v, session = %q", redact, resp.Usage, resp.Session)
		}
		// Told in goose's own words, two notices read the same and are one.
		notes := resp.Diagnostics.Find(llm.WireErrorInBody)
		if want := map[bool]int{false: 2, true: 1}[redact]; len(notes) != want {
			t.Fatalf("redact %v: notes = %+v: each notice is told once", redact, notes)
		}
		for _, d := range notes {
			if d.Severity != llm.SeverityInfo {
				t.Fatalf("note = %+v: nothing of the answer was lost", d)
			}
			if said := strings.Contains(d.Detail, "metadata") || strings.Contains(d.Detail, "Reconnecting"); said == redact {
				t.Fatalf("redact %v: detail = %q", redact, d.Detail)
			}
		}
	}
}

// The same holds for a caller reading the run as it comes.
func TestACodexNoticeDoesNotEndAStream(t *testing.T) {
	p := provider(t, Codex, "fake-codex-notices.sh", nil)
	s, err := p.Stream(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	var text strings.Builder
	stop := llm.StopNone
	for f := range s.Frames() {
		text.WriteString(llm.TextOf(f.Delta))
		if f.Stop != llm.StopNone {
			stop = f.Stop
		}
	}
	if s.Err() != nil || text.String() != "done" || stop != llm.StopEnd {
		t.Fatalf("text = %q, stop = %q, err = %v", text.String(), stop, s.Err())
	}
}

// An error the run said is why it failed where the turn that failed brings no
// words of its own, and where the run leaves without saying how the turn
// ended, whatever status it left with.
func TestAnErrorCodexSaidIsWhyTheRunFailed(t *testing.T) {
	p := provider(t, Codex, "fake-codex.sh", nil)
	st := &state{}
	var failed *llm.Error
	for _, line := range []string{`{"type":"error","message":"out of credit"}`, `{"type":"turn.failed"}`} {
		frames, err := codexParse(p, []byte(line), st)
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range frames {
			if f.Err != nil {
				failed = f.Err
			}
		}
	}
	if failed == nil || failed.Message != "out of credit" || !st.failed {
		t.Fatalf("failed = %+v: the turn failed for what the run said", failed)
	}

	for _, status := range []string{"0", "1"} {
		p := provider(t, Codex, "fake-codex-said-then-left.sh", func(o *Options) {
			o.Env = append(o.Env, "FAKE_CODEX_STATUS="+status)
		})
		resp, err := p.Complete(context.Background(), attempt(hello()))
		e := llm.AsError(err)
		if e == nil || e.Kind != llm.KindUpstream || e.Message != "the token could not be refreshed" {
			t.Fatalf("status %s: err = %+v: the run said why it failed", status, e)
		}
		if resp != nil && resp.Whole {
			t.Fatalf("status %s: a run that failed was taken for one that ended", status)
		}
	}
}

// Codex reports what the whole conversation has used, not what one run of it
// did, so a run that takes a conversation up is counted from where the run
// before it left the total. Where that was not counted here, as after a
// restart, the total cannot be divided, and it is marked as more than the
// run's own rather than booked as if it were.
func TestACodexRunTakenUpIsCountedFromWhereTheLastLeftIt(t *testing.T) {
	p := provider(t, Codex, "fake-codex-resumed.sh", nil)
	run := func(p *Provider, session string) llm.Usage {
		t.Helper()
		a := attempt(hello())
		a.Session = session
		resp, err := p.Complete(context.Background(), a)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Session != "thread-3" {
			t.Fatalf("session = %q", resp.Session)
		}
		return resp.Usage
	}
	if u := run(p, ""); u.Prompt != 200 || u.Completion != 40 || u.CacheRead != 50 || u.Reasoning != 10 || len(u.Anomalies) != 0 {
		t.Fatalf("usage = %+v: a new conversation's total is its first run's own", u)
	}
	if u := run(p, "thread-3"); u.Prompt != 100 || u.Completion != 20 || u.CacheRead != 70 || u.Reasoning != 5 || len(u.Anomalies) != 0 {
		t.Fatalf("usage = %+v: the run before it was counted twice", u)
	}
	// A binary that names a new conversation as it named an old one is still
	// starting one.
	if u := run(p, ""); u.Prompt != 200 || len(u.Anomalies) != 0 {
		t.Fatalf("usage = %+v: a new conversation counts from nothing", u)
	}

	restarted := provider(t, Codex, "fake-codex-resumed.sh", nil)
	u := run(restarted, "thread-3")
	if u.Prompt != 300 || u.Completion != 60 {
		t.Fatalf("usage = %+v: what the binary said is kept where it cannot be divided", u)
	}
	marked := map[string]bool{}
	for _, a := range u.Anomalies {
		marked[a.Code] = true
	}
	if !marked[llm.AnomalyInputUnknown] || !marked[llm.AnomalyOutputUnknown] {
		t.Fatalf("anomalies = %+v: a total that holds earlier turns is not this run's bill", u.Anomalies)
	}

	// A run of more than one turn says the total after each.
	st := &state{}
	var turns []llm.Usage
	for _, line := range []string{
		`{"type":"turn.completed","usage":{"input_tokens":100,"output_tokens":10}}`,
		`{"type":"turn.completed","usage":{"input_tokens":150,"output_tokens":30}}`,
	} {
		frames, err := codexParse(p, []byte(line), st)
		if err != nil {
			t.Fatal(err)
		}
		turns = append(turns, *frames[0].Usage)
	}
	if turns[0].Prompt != 100 || turns[1].Prompt != 50 || turns[1].Completion != 20 {
		t.Fatalf("turns = %+v: each turn is what it added to the total", turns)
	}
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"context"
	"strings"
	"testing"

	"github.com/leelsey/goose/llm"
)

// parts sorts an answer's parts by kind, in the order they came.
func parts(content []llm.Part) (thoughts, words []string, calls []*llm.ToolUse) {
	for _, p := range content {
		switch v := p.(type) {
		case *llm.Thinking:
			thoughts = append(thoughts, v.Text)
		case *llm.Text:
			words = append(words, v.Text)
		case *llm.ToolUse:
			calls = append(calls, v)
		}
	}
	return thoughts, words, calls
}

// Copilot CLI names its events by what they belong to and streams each part
// before it repeats it whole, so each part is read once, from its pieces where
// it streamed and whole where it did not. The prompt reaches it on stdin, the
// session is the one it named, and the requests a run cost are not taken for
// the tokens it used.
func TestCopilotSessionEventsAreReadOnce(t *testing.T) {
	cases := []struct {
		script, session string
		thoughts        []string
		words           string
		call            string
		args            string
	}{
		{"fake-copilot-session.sh", "cp-1", []string{"considering"}, "one file", "bash", `{"command":"ls"}`},
		{"fake-copilot-session-whole.sh", "cp-2", []string{"thought whole"}, "looking", "view", `{"path":"a.txt"}`},
	}
	for _, c := range cases {
		p := provider(t, Copilot, c.script, nil)
		resp, err := p.Complete(context.Background(), attempt(hello()))
		if err != nil {
			t.Fatalf("%s: %v", c.script, err)
		}
		thoughts, words, calls := parts(resp.Choices[0].Message.Content)
		if strings.Join(thoughts, "|") != strings.Join(c.thoughts, "|") || strings.Join(words, "") != c.words {
			t.Fatalf("%s: thoughts = %q, words = %q", c.script, thoughts, words)
		}
		if len(calls) != 1 || calls[0].Name != c.call || string(calls[0].Args) != c.args {
			t.Fatalf("%s: calls = %+v: each call is read once, with its arguments whole", c.script, calls)
		}
		if resp.Session != c.session {
			t.Fatalf("%s: session = %q", c.script, resp.Session)
		}
		if resp.Usage.Reported || resp.Usage.Prompt != 0 {
			t.Fatalf("%s: usage = %+v: a count of requests is not a count of tokens", c.script, resp.Usage)
		}
	}
}

// A model call the binary could not make fails the run in the binary's words,
// and no stop is made up for the turn it ended.
func TestACopilotSessionErrorFailsTheRun(t *testing.T) {
	p := provider(t, Copilot, "fake-copilot-session-fail.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	e := llm.AsError(err)
	if e == nil || e.Kind != llm.KindUpstream || !strings.Contains(e.Message, "the model refused the request") {
		t.Fatalf("err = %+v", err)
	}
	if resp != nil && resp.Whole {
		t.Fatalf("a run that failed was taken for one that ended")
	}

	s, err := p.Stream(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for f := range s.Frames() {
		if f.Stop != llm.StopNone {
			t.Fatalf("frame = %+v: no stop is made up for a turn whose call failed", f)
		}
	}
	if s.Err() == nil {
		t.Fatal("the stream ended without its failure")
	}
}

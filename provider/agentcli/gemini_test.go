// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"context"
	"strings"
	"testing"

	"github.com/leelsey/goose/llm"
)

// The Gemini CLI echoes the prompt as the user's message, which is not the
// answer; names a call's tool and parameters as it documents them; warns and
// goes on; and reports a total that counts more than its input and output.
func TestTheGeminiCLIStreamIsReadAsDocumented(t *testing.T) {
	p := provider(t, Antigravity, "fake-gemini-stream.sh", nil)
	resp, err := p.Complete(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	_, words, calls := parts(resp.Choices[0].Message.Content)
	if strings.Join(words, "") != "looking done" {
		t.Fatalf("words = %q: the prompt is not the answer", words)
	}
	if len(calls) != 1 || calls[0].Name != "read_file" || calls[0].ID != "call-1" || string(calls[0].Args) != `{"path":"a.txt"}` {
		t.Fatalf("calls = %+v", calls)
	}
	if resp.Session != "g-1" || resp.Choices[0].Stop != llm.StopEnd {
		t.Fatalf("session = %q, stop = %q", resp.Session, resp.Choices[0].Stop)
	}
	if notes := resp.Diagnostics.Find(llm.WireErrorInBody); len(notes) != 1 || notes[0].Severity != llm.SeverityInfo {
		t.Fatalf("diagnostics = %+v: a warning it went on past is noted, not a failure", resp.Diagnostics)
	}
	u := resp.Usage
	if u.Prompt != 100 || u.Completion != 20 || u.CacheRead != 40 || !u.Reported {
		t.Fatalf("usage = %+v", u)
	}
	marked := false
	for _, a := range u.Anomalies {
		marked = marked || a.Code == llm.AnomalyOutputUnknown
	}
	if !marked {
		t.Fatalf("anomalies = %+v: a total past what it breaks out is not the whole of the output", u.Anomalies)
	}
}

func TestAGeminiCLIResultInErrorFailsTheRun(t *testing.T) {
	p := provider(t, Antigravity, "fake-gemini-fail.sh", nil)
	_, err := p.Complete(context.Background(), attempt(hello()))
	e := llm.AsError(err)
	if e == nil || e.Kind != llm.KindUpstream || !strings.Contains(e.Message, "the credentials were refused") {
		t.Fatalf("err = %+v", err)
	}
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"context"
	"testing"

	"github.com/leelsey/goose/llm"
)

// The claude binary reports each run's own tokens but the running cost of the
// whole conversation, so a run that takes one up is costed from where the run
// before it left the total. Where that was not counted here, no cost is booked
// rather than one for more than the run.
func TestAClaudeRunTakenUpIsCostedFromWhereTheLastLeftIt(t *testing.T) {
	p := provider(t, Claude, "fake-claude-running-cost.sh", nil)
	run := func(p *Provider, session string) llm.Usage {
		t.Helper()
		a := attempt(hello())
		a.Session = session
		resp, err := p.Complete(context.Background(), a)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Usage.Prompt != 100 || resp.Usage.Completion != 20 {
			t.Fatalf("usage = %+v: each run's tokens are its own", resp.Usage)
		}
		return resp.Usage
	}
	if u := run(p, ""); u.Cost == nil || u.Cost.Amount != 0.001 {
		t.Fatalf("cost = %+v", u.Cost)
	}
	if u := run(p, "s9"); u.Cost == nil || u.Cost.Amount != 0.002 || len(u.Anomalies) != 0 {
		t.Fatalf("usage = %+v: the run before it was costed again", u)
	}

	restarted := provider(t, Claude, "fake-claude-running-cost.sh", nil)
	u := run(restarted, "s9")
	if u.Cost != nil {
		t.Fatalf("cost = %+v: a running total that cannot be divided is not this run's", u.Cost)
	}
	if len(u.Anomalies) == 0 || u.Anomalies[0].Code != llm.AnomalyPriceMissing {
		t.Fatalf("anomalies = %+v: the call is not to read as priced", u.Anomalies)
	}
}

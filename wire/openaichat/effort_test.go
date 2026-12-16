// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package openaichat

import (
	"testing"

	"github.com/leelsey/goose/wire"
)

// An effort is reasoning asked for, as on the Responses wire, and "none" is
// none. The thoughts are kept hidden where this wire has no field for them.
func TestAnEffortAsksForReasoning(t *testing.T) {
	for _, c := range []struct {
		effort, field string
		on, hidden    bool
	}{
		{"low", "", true, true},
		{"high", "reasoning_content", true, false},
		{"none", "", false, false},
		{"", "", false, false},
	} {
		body := `{"model":"m","messages":[{"role":"user","content":"hi"}]`
		if c.effort != "" {
			body += `,"reasoning_effort":"` + c.effort + `"`
		}
		req, _, _, err := New(Options{ReasoningField: c.field}).Decode(&wire.Inbound{Method: "POST", Body: []byte(body + "}")})
		if err != nil {
			t.Fatal(err)
		}
		on := req.Thinking != nil && req.Thinking.Enabled
		if on != c.on || on && (req.Thinking.Hidden != c.hidden || !req.Thinking.Implied) || string(req.Effort) != c.effort {
			t.Errorf("effort %q, field %q: thinking = %+v, effort = %q", c.effort, c.field, req.Thinking, req.Effort)
		}
	}
}

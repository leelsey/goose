// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/leelsey/goose/llm"
)

// An effort reaches a binary that takes one by its own flag, at the level it
// takes or the nearest below, and a name it does not know reaches none: only a
// level of its own is put in its argument list.
func TestAnEffortReachesTheBinaryByItsOwnFlag(t *testing.T) {
	cases := []struct {
		kind  Kind
		asked llm.Effort
		want  string
		note  bool
	}{
		{Claude, "minimal", "\t--effort\tlow", true},
		{Claude, "xhigh", "\t--effort\txhigh", false},
		{Codex, "xhigh", "\t-c\tmodel_reasoning_effort=\"xhigh\"", false},
		{Copilot, "high", "\t--reasoning-effort\thigh", false},
		{Copilot, "turbo; rm -rf", "", true},
	}
	for _, c := range cases {
		record := filepath.Join(t.TempDir(), "record")
		p := provider(t, c.kind, "fake-echo-args.sh", func(o *Options) {
			o.Env = append(os.Environ(), "GOOSE_TEST_RECORD="+record)
		})
		a := attempt(hello())
		a.Request.Effort = c.asked
		var diags llm.Diagnostics
		a.Recorder = &diags
		if _, err := p.Complete(context.Background(), a); err != nil {
			t.Fatal(err)
		}
		body, _ := os.ReadFile(record)
		args := strings.SplitN(string(body), "\n", 2)[0]
		switch {
		case c.want != "" && !strings.Contains(args, c.want):
			t.Errorf("%s asked %q: argv = %q, want %q", c.kind, c.asked, args, c.want)
		case c.want == "" && (strings.Contains(args, "effort") || strings.Contains(args, "rm -rf")):
			t.Errorf("%s asked %q: argv = %q: a name the binary does not take is not given it", c.kind, c.asked, args)
		}
		noted := false
		for _, d := range diags {
			noted = noted || d.Field == "reasoning_effort"
		}
		if noted != c.note {
			t.Errorf("%s asked %q: diagnostics = %+v: a changed effort is named, and only then", c.kind, c.asked, diags)
		}
		if c.kind == Copilot && strings.Contains(args, "\t-p") {
			t.Errorf("argv = %q: the prompt goes on stdin, not as an argument read as the prompt", args)
		}
	}
}

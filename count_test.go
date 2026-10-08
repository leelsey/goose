// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package goose

import (
	"context"
	"testing"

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

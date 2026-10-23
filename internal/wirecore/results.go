// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"strconv"

	"github.com/leelsey/goose/llm"
)

// Unanswered refuses, before anything is sent, a conversation holding a
// tool's result whose call it does not hold, or that names no call, as one continuing a stored
// response does: a backend that takes each result beside its call refuses
// it, where another, the one holding the conversation, may carry it.
func Unanswered(msgs []llm.Message, provider string) *llm.Error {
	called := map[string]bool{}
	for _, m := range msgs {
		for _, p := range m.Content {
			switch v := p.(type) {
			case *llm.ToolUse:
				called[v.ID] = true
			case *llm.ToolResult:
				switch {
				case v.ID == "":
					return &llm.Error{
						Kind: llm.KindUnsupported, Provider: provider, Sent: false,
						Message: "a tool result names no call it answers, and this backend takes a result only beside its call",
					}
				case !called[v.ID]:
					return &llm.Error{
						Kind: llm.KindUnsupported, Provider: provider, Sent: false,
						Message: "tool result " + strconv.Quote(llm.Clip(v.ID)) + " answers no call earlier in the conversation, " +
							"and this backend takes a result only beside its call",
					}
				}
			}
		}
	}
	return nil
}

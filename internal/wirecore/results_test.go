// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"testing"

	"github.com/leelsey/goose/llm"
)

// A result is refused only where it names a call the conversation does not
// hold; one naming none is left to the backend to judge.
func TestAResultIsUnansweredOnlyWhereItsCallIsMissing(t *testing.T) {
	call := llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{&llm.ToolUse{ID: "c1", Name: "f"}}}
	result := func(id string) llm.Message {
		return llm.Message{Role: llm.RoleTool, Content: []llm.Part{&llm.ToolResult{ID: id}}}
	}
	for _, c := range []struct {
		msgs    []llm.Message
		refused bool
	}{
		{[]llm.Message{call, result("c1")}, false},
		{[]llm.Message{result("c1")}, true},
		{[]llm.Message{call, result("")}, false},
	} {
		if err := Unanswered(c.msgs, "p"); (err != nil) != c.refused {
			t.Fatalf("%+v: refused = %v", c.msgs, err)
		}
	}
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"strings"
	"testing"
	"unicode/utf8"
)

// A minted id goes on to whichever backend the conversation reaches next, and
// OpenAI's chat completions refuses one over forty bytes.
func TestAMintedIDFitsEveryBackend(t *testing.T) {
	long := "mcp__github__create_pull_request_review_comment"
	names := []string{long, long, long + "s", "도구__" + strings.Repeat("가", 20), "get_weather"}
	for _, m := range []*IDMinter{NewIDMinter(), NewAnswerIDMinter()} {
		seen := map[string]bool{}
		for _, name := range names {
			id := m.Next(name)
			if len(id) > maxID || !utf8.ValidString(id) {
				t.Errorf("id = %q, %d bytes: want text of at most %d", id, len(id), maxID)
			}
			if seen[id] {
				t.Errorf("id = %q minted twice: two long names that start alike are two calls", id)
			}
			seen[id] = true
		}
	}
	if id := NewIDMinter().Next("get_weather"); id != "call_get_weather_0" {
		t.Errorf("id = %q: a name that fits is kept whole", id)
	}
	if a, b := NewIDMinter().Next(long), NewIDMinter().Next(long); a != b {
		t.Errorf("ids = %q, %q: a call and its result are paired by minting alike", a, b)
	}
}

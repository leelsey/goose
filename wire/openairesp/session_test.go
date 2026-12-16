// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package openairesp

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire"
)

// A client takes a conversation up by the id of its last response. A backend
// that keeps its conversations under a name of their own, as an agent CLI
// does, is answered for under that name, streamed or not: under an id made up
// here the next turn would ask it for a conversation it never held.
func TestAnAnswerIsNamedForTheSessionItCanBeTakenUpBy(t *testing.T) {
	for _, tc := range []struct{ name, session, id, want string }{
		{"a session and no id", "thread-9", "", "thread-9"},
		{"a session beside a message's id", "thread-9", "msg_1", "thread-9"},
		{"an id alone", "", "resp_1", "resp_1"},
		{"neither", "", "", "resp_goose"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resp := &llm.Response{ID: tc.id, Session: tc.session, Model: "m", Choices: []llm.Choice{{
				Message: llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Text{Text: "hi"}}}, Stop: llm.StopEnd,
			}}}
			out, _, err := New(Options{}).EncodeResponse(resp, wire.Options{})
			if err != nil {
				t.Fatal(err)
			}
			var body struct {
				ID string `json:"id"`
			}
			if err := json.Unmarshal(out.Body, &body); err != nil {
				t.Fatal(err)
			}
			if body.ID != tc.want {
				t.Fatalf("id = %q, want %q", body.ID, tc.want)
			}

			s := llm.StaticStream(llm.StreamMeta{ID: tc.id, Session: tc.session, Model: "m"}, []*llm.Frame{
				{Delta: []llm.Part{&llm.Text{Text: "hi"}}},
				{Stop: llm.StopEnd, TurnEnd: true},
			})
			w := &wire.BufferWriter{}
			if _, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{Stream: true}, w); err != nil {
				t.Fatal(err)
			}
			if n := strings.Count(w.Body.String(), `"id":"`+tc.want+`"`); n < 2 {
				t.Fatalf("stream = %s: the response it opens and the one it completes are named %q", w.Body.String(), tc.want)
			}
		})
	}
}

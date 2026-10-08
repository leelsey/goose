// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpx

import (
	"io"
	"net/http"
	"testing"

	"github.com/leelsey/goose/llm"
)

// A value a backend chose rides a header only once it is one a client can read:
// a control character in it would cost the client the whole answer.
func TestABackendsOwnWordsCannotBreakTheAnswersHeaders(t *testing.T) {
	p := &stub{resp: &llm.Response{
		Session: "resp\x7f\x01_1",
		Usage:   llm.Usage{Prompt: 1, Completion: 1, Reported: true, Tier: "fl\x00ex"},
		Choices: []llm.Choice{{Message: llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Text{Text: "hi"}}}, Stop: llm.StopEnd}},
	}}
	srv := server(t, p, Options{})
	resp := post(t, srv, "/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, nil)
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, err = %v: %s", resp.StatusCode, err, body)
	}
	if got := resp.Header.Get(SessionHeader); got != "resp_1" {
		t.Fatalf("session = %q", got)
	}
}

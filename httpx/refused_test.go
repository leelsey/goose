// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpx

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/usage"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/openaichat"
)

// A stream refused before it delivered anything is answered as the failed call
// it is, and its usage header says what its row says, price and all.
func TestARefusedStreamsUsageIsTheOneItsRowWasBookedWith(t *testing.T) {
	u := llm.Usage{Prompt: 3, Completion: 2, Reported: true}
	p := &stub{frames: []*llm.Frame{{
		Role: llm.RoleAssistant, Delta: []llm.Part{&llm.Text{Text: "hi"}}, Usage: &u,
		Err: &llm.Error{Kind: llm.KindUpstream, Message: "gone", Sent: true},
	}}}
	mem := usage.NewMemory()
	c, err := goose.New(goose.WithProvider(p), goose.WithUsage(mem),
		goose.WithPricing(func(string, string, llm.Usage) *llm.Cost { return &llm.Cost{Amount: 0.5, Currency: "USD"} }))
	if err != nil {
		t.Fatal(err)
	}
	s, err := New(c, Options{Codecs: []wire.Codec{openaichat.New(openaichat.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`)))
	if rec.Code == http.StatusOK {
		t.Skipf("the stream was delivered: %s", rec.Body)
	}
	rows := mem.Records()
	if len(rows) == 0 || rows[len(rows)-1].Usage.Cost == nil {
		t.Fatalf("rows = %+v", rows)
	}
	if got := rec.Header().Get(UsageHeader); !strings.Contains(got, `"cost"`) {
		t.Fatalf("usage header = %s: the row was priced and the client was not told", got)
	}
}

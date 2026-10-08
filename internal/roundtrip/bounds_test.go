// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package roundtrip

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/internal/race"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/openai"
	"github.com/leelsey/goose/usage"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/anthropicmsg"
	"github.com/leelsey/goose/wire/geminiapi"
	"github.com/leelsey/goose/wire/ollamaapi"
	"github.com/leelsey/goose/wire/openaichat"
	"github.com/leelsey/goose/wire/openairesp"
)

// heldAtMost is what a call may hold of diagnostics a request or an answer
// names without end: so many, and one of each kind past them.
const heldAtMost = 300

func blocks(n int) string {
	var b strings.Builder
	for i := range n {
		fmt.Fprintf(&b, `{"type":"x%d"},`, i)
	}
	return b.String()
}

// A client's request of blocks without end, each named its own way, grows
// what the call books of them only so far.
func TestARequestOfBlocksWithoutEndIsBookedOnlySoFar(t *testing.T) {
	up, _ := recorder(t, claudeAnswer)
	p, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, _ := goose.New(goose.WithProvider(p), goose.WithUsage(mem))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(
		`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[`+blocks(3000)+`{"type":"text","text":"hi"}]}]}`)))
	rows := mem.Records()
	if len(rows) != 1 || len(rows[0].Diags) > heldAtMost || !llm.Diagnostics(rows[0].Diags).Has(llm.DropUnknownBlock) {
		n := 0
		if len(rows) > 0 {
			n = len(rows[0].Diags)
		}
		t.Fatalf("status = %d, rows = %d, diagnostics on the row = %d: a client grew the row as far as it liked", rec.Code, len(rows), n)
	}
}

// A backend's answer of blocks without end grows what the answer holds of
// them only so far.
func TestAnAnswerOfBlocksWithoutEndIsHeldOnlySoFar(t *testing.T) {
	up, _ := recorder(t, `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[`+blocks(3000)+
		`{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	p, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(p))
	resp, err := c.Chat(context.Background(), &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}})
	if err != nil {
		t.Fatal(err)
	}
	if n := len(resp.Diagnostics); n > heldAtMost {
		t.Fatalf("held %d diagnostics: the backend grew the answer's as far as it liked", n)
	}
}

// What a stream's parts lose on a client's wire is held only so far, and the
// signatures they lose are counted on one diagnostic, however long the stream.
func TestWhatAStreamsPartsLoseIsHeldOnlySoFar(t *testing.T) {
	var frames []*llm.Frame
	for i := range 3000 {
		frames = append(frames, &llm.Frame{Delta: []llm.Part{
			&llm.Text{Text: "a", Signature: "s", Signer: llm.FamilyGoogle},
			&llm.Raw{Vendor: "v", Type: fmt.Sprintf("x%d", i), JSON: []byte(`{}`)},
			&llm.Text{Text: "b", Signature: "t", Signer: llm.FamilyGoogle},
		}, Diagnostics: llm.Diagnostics{{Code: llm.DropExtraField, Class: llm.ClassCapability, Severity: llm.SeverityInfo, Field: fmt.Sprintf("y%d", i)}}})
	}
	frames = append(frames, &llm.Frame{Stop: llm.StopEnd})
	for _, c := range []wire.Codec{
		anthropicmsg.New(anthropicmsg.Options{}), openairesp.New(openairesp.Options{}), openaichat.New(openaichat.Options{}),
		ollamaapi.NewChat(ollamaapi.Options{}), ollamaapi.NewGenerate(ollamaapi.Options{}), geminiapi.New(geminiapi.Options{}),
	} {
		s := llm.StaticStream(llm.StreamMeta{ID: "x", Model: "m"}, frames)
		diags, err := c.EncodeStream(context.Background(), s, wire.Options{Stream: true}, &wire.BufferWriter{})
		if err != nil {
			t.Fatalf("%s: %v", c.Name(), err)
		}
		if len(diags) > heldAtMost {
			t.Errorf("%s: held %d diagnostics: the backend grew them as far as it liked", c.Name(), len(diags))
		}
		if lost := diags.Find(llm.DropSignature); c.Name() != geminiapi.Name && (len(lost) != 1 || lost[0].Count != 6000) {
			t.Errorf("%s: signatures lost = %+v: six thousand went", c.Name(), lost)
		}
	}
}

// A name a client gives a field goose does not read is held to so much on the
// row the call books, however long the client made it.
func TestAFieldNameAClientChoseIsBookedOnlySoLong(t *testing.T) {
	up, _ := recorder(t, gptAnswer)
	p, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, _ := goose.New(goose.WithProvider(p), goose.WithUsage(mem))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openaichat.New(openaichat.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(
		`{"model":"m","messages":[{"role":"user","content":"hi","`+strings.Repeat("k", 1<<20)+`":1},{"role":"assistant","content":"a"},{"role":"user","content":"b"}]}`)))
	rows := mem.Records()
	if len(rows) != 1 {
		t.Fatalf("status = %d, rows = %d", rec.Code, len(rows))
	}
	for _, d := range rows[0].Diags {
		if len(d.Field)+len(d.Detail) > 2048 {
			t.Fatalf("a diagnostic of %d bytes was booked: the client chose how long the row grew", len(d.Field)+len(d.Detail))
		}
	}
}

// A stream of candidates without end, each stopping for a reason a client's
// wire has no name for, grows what its encoder holds only so far.
func TestAStreamOfCandidatesWithoutEndIsHeldOnlySoFar(t *testing.T) {
	var frames []*llm.Frame
	for i := range 3000 {
		idx := i
		frames = append(frames, &llm.Frame{Choice: &idx, Delta: []llm.Part{&llm.Text{Text: "a"}}, Stop: llm.StopReason("weird")})
	}
	s := llm.StaticStream(llm.StreamMeta{ID: "x", Model: "m"}, frames)
	diags, _ := geminiapi.New(geminiapi.Options{}).EncodeStream(context.Background(), s, wire.Options{Stream: true}, &wire.BufferWriter{})
	if len(diags) > heldAtMost || !diags.Has(llm.DropUnknownBlock) {
		t.Fatalf("held %d diagnostics: the backend grew them as far as it liked", len(diags))
	}
}

// What a backend names its model and its tier is held to so much on the row
// the call books and the header a client reads, however long it made them.
func TestWhatABackendNamesIsBookedOnlySoLong(t *testing.T) {
	long := strings.Repeat("x", 100000)
	up, _ := recorder(t, `{"id":"c","object":"chat.completion","created":1,"model":"`+long+`","service_tier":"`+long+`","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	p, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, _ := goose.New(goose.WithProvider(p), goose.WithUsage(mem))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openaichat.New(openaichat.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`)))
	if n := len(rec.Header().Get(httpx.UsageHeader)); rec.Code != http.StatusOK || n > 2048 {
		t.Fatalf("status = %d, usage header of %d bytes", rec.Code, n)
	}
	rows := mem.Records()
	if len(rows) != 1 || len(rows[0].Usage.Tier) > 1024 || len(rows[0].Model) > 1024 {
		t.Fatalf("rows = %d: the backend's names were booked whole", len(rows))
	}
}

// The session a backend names, which a client's codec writes on its own
// header, is held to so much there as on goose's; so is the model a stream
// with no finish named, on the row.
func TestASessionAndAModelABackendNamedAreHeldToSoMuch(t *testing.T) {
	long := strings.Repeat("x", 100000)
	up, _ := recorder(t, `{"id":"`+long+`","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1}}`)
	p, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
	rec := proxyTo(t, p, openairesp.New(openairesp.Options{}), "/v1/responses", `{"model":"m","input":"hi"}`)
	if n := len(rec.Header().Get(httpx.SessionHeader)); rec.Code != http.StatusOK || n > 1024 {
		t.Fatalf("status = %d, session header of %d bytes", rec.Code, n)
	}

	backend, emit := sseBackend(t, "text/event-stream")
	emit([]string{
		"data: " + `{"id":"c","object":"chat.completion.chunk","model":"` + long + `","choices":[{"index":0,"delta":{"content":"hi"}}]}` + "\n\n",
		"data: [DONE]\n\n",
	})
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, _ := goose.New(goose.WithProvider(cp), goose.WithUsage(mem))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openaichat.New(openaichat.Options{})}})
	srec := httptest.NewRecorder()
	s.ServeHTTP(srec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`)))
	for _, row := range mem.Records() {
		for _, d := range row.Diags {
			if len(d.Model) > 1024 {
				t.Fatalf("a diagnostic named a model of %d bytes on the row", len(d.Model))
			}
		}
	}
}

// A call narrowed to many functions is weighed against the tools a backend is
// offered in time they take, not their number again for each.
func TestANarrowingOfManyFunctionsIsWeighedInTimeTheyTake(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	var decls, names strings.Builder
	for i := range 60000 {
		if i > 0 {
			decls.WriteString(",")
			names.WriteString(",")
		}
		fmt.Fprintf(&decls, `{"name":"f%d"}`, i)
		fmt.Fprintf(&names, `"f%d"`, i)
	}
	up, _ := recorder(t, gptAnswer)
	p, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	start := time.Now()
	rec := proxyTo(t, p, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent",
		`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[`+decls.String()+`]}],`+
			`"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":[`+names.String()+`]}}}`)
	if took := time.Since(start); rec.Code != http.StatusOK || took > 2*time.Second {
		t.Fatalf("status = %d, took %v: each tool was looked for among every name", rec.Code, took)
	}
}

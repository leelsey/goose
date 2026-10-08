// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package roundtrip

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/openai"
	"github.com/leelsey/goose/usage"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/anthropicmsg"
	"github.com/leelsey/goose/wire/openaichat"
	"github.com/leelsey/goose/wire/openairesp"
)

const citation = `{"type":"char_location","cited_text":"The grass is green.","document_index":0,"document_title":"Doc","start_char_index":0,"end_char_index":20}`

const cited = `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[
	{"type":"text","text":"The grass is green.","citations":[` + citation + `]},
	{"type":"text","text":" Uncited."}],
	"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}`

func TestCitationsSurviveTheirOwnWire(t *testing.T) {
	srv, answer := vendorProxy(t, func(url string) (llm.Provider, error) {
		return anthropic.New(anthropic.Options{ID: "up", BaseURL: url, APIKey: "k"})
	}, anthropicmsg.New(anthropicmsg.Options{}))
	answer(cited)
	status, _, raw := ask(t, srv, "/v1/messages", `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`)
	if status != http.StatusOK {
		t.Fatalf("status = %d: %s", status, raw)
	}
	if !strings.Contains(raw, `"citations":[`+citation+`]`) {
		t.Fatalf("the citations went missing:\n%s", raw)
	}
	if strings.Count(raw, `"type":"text"`) != 2 {
		t.Fatalf("each block keeps its own citations, so the blocks stay apart:\n%s", raw)
	}
}

func TestCitationsAnotherWireCannotCarryAreReported(t *testing.T) {
	srv, answer := vendorProxy(t, func(url string) (llm.Provider, error) {
		return anthropic.New(anthropic.Options{ID: "up", BaseURL: url, APIKey: "k"})
	}, openaichat.New(openaichat.Options{}))
	answer(cited)
	resp, err := srv.Client().Post(srv.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "The grass is green.") {
		t.Fatalf("status = %d: %s", resp.StatusCode, body)
	}
	if !strings.Contains(resp.Header.Get(httpx.DiagnosticsHeader), llm.DropExtraField) {
		t.Fatalf("diagnostics = %q: the citations were lost and nothing said so", resp.Header.Get(httpx.DiagnosticsHeader))
	}
}

func TestStreamedCitationsSurviveTheirOwnWire(t *testing.T) {
	backend, emit := sseBackend(t, "text/event-stream")
	emit([]string{
		"event: message_start\ndata: " + `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":3,"output_tokens":0}}}` + "\n\n",
		"event: content_block_start\ndata: " + `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n",
		"event: content_block_delta\ndata: " + `{"type":"content_block_delta","index":0,"delta":{"type":"citations_delta","citation":` + citation + `}}` + "\n\n",
		"event: content_block_delta\ndata: " + `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"The grass is green."}}` + "\n\n",
		"event: content_block_stop\ndata: " + `{"type":"content_block_stop","index":0}` + "\n\n",
		"event: message_delta\ndata: " + `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}` + "\n\n",
		"event: message_stop\ndata: " + `{"type":"message_stop"}` + "\n\n",
	})
	p, err := anthropic.New(anthropic.Options{ID: "up", BaseURL: backend.URL, APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	srv := front(t, p, anthropicmsg.New(anthropicmsg.Options{}))
	resp, err := srv.Client().Post(srv.URL+"/v1/messages", "application/json",
		strings.NewReader(`{"model":"m","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(body), `"type":"citations_delta"`) || !strings.Contains(string(body), `"cited_text":"The grass is green."`) {
		t.Fatalf("the streamed citation went missing:\n%s", body)
	}
	if i, j := strings.Index(string(body), "citations_delta"), strings.Index(string(body), "message_stop"); i < 0 || j < i {
		t.Fatalf("the citation was not written inside the message:\n%s", body)
	}
}

func TestAStreamDeltaGooseCannotReadIsReported(t *testing.T) {
	backend, emit := sseBackend(t, "text/event-stream")
	emit([]string{
		"event: message_start\ndata: " + `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":3,"output_tokens":0}}}` + "\n\n",
		"event: content_block_start\ndata: " + `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n",
		"event: content_block_delta\ndata: " + `{"type":"content_block_delta","index":0,"delta":{"type":"hologram_delta","hologram":"x"}}` + "\n\n",
		"event: content_block_delta\ndata: " + `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}` + "\n\n",
		"event: content_block_stop\ndata: " + `{"type":"content_block_stop","index":0}` + "\n\n",
		"event: message_delta\ndata: " + `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}` + "\n\n",
		"event: message_stop\ndata: " + `{"type":"message_stop"}` + "\n\n",
	})
	p, err := anthropic.New(anthropic.Options{ID: "up", BaseURL: backend.URL, APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	c, err := goose.New(goose.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	s, err := c.Stream(t.Context(), &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}})
	if err != nil {
		t.Fatal(err)
	}
	for range s.Frames() {
	}
	_ = s.Close()
	if !s.Diagnostics().Has(llm.DropUnknownBlock) {
		t.Fatalf("diagnostics = %v: a delta nobody read went unreported", s.Diagnostics().Codes())
	}
}

// A client replays a cited answer as history. Its own wire's backend is handed
// the citations back; another backend cannot take them, and says so.
func TestCitationsInHistoryReachOnlyTheirOwnWire(t *testing.T) {
	history := `{"model":"m","max_tokens":16,"messages":[
		{"role":"user","content":"what colour is grass?"},
		{"role":"assistant","content":[{"type":"text","text":"The grass is green.","citations":[` + citation + `]}]},
		{"role":"user","content":"and the sky?"}]}`

	var seen string
	claudeUp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		seen = string(b)
		_, _ = w.Write([]byte(`{"id":"msg_2","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"blue"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`))
	}))
	t.Cleanup(claudeUp.Close)
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: claudeUp.URL, APIKey: "k"})
	srv := front(t, cp, anthropicmsg.New(anthropicmsg.Options{}))
	if status, _, raw := ask(t, srv, "/v1/messages", history); status != http.StatusOK {
		t.Fatalf("status = %d: %s", status, raw)
	}
	if !strings.Contains(seen, `"cited_text":"The grass is green."`) {
		t.Fatalf("the backend was not handed the citations back:\n%s", seen)
	}

	gptUp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		_, _ = w.Write([]byte(`{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"blue"},"finish_reason":"stop"}]}`))
	}))
	t.Cleanup(gptUp.Close)
	gp, _ := openai.New(openai.Options{ID: "gpt", BaseURL: gptUp.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, err := goose.New(goose.WithProvider(gp), goose.WithUsage(mem))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(history)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	rows := mem.Records()
	if len(rows) != 1 || !llm.Diagnostics(rows[0].Diags).Has(llm.DropExtraField) {
		t.Fatalf("rows = %+v: the citations another backend could not take went unreported", rows)
	}
}

const annotation = `{"type":"url_citation","start_index":0,"end_index":13,"url":"https://leelsey.com","title":"Leelsey"}`

func TestAnnotationsSurviveTheirOwnWire(t *testing.T) {
	for _, c := range []struct {
		name, reply, path, request string
		codec                      wire.Codec
	}{
		{"responses", `{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"See the site.","annotations":[` + annotation + `]}]}],"usage":{"input_tokens":3,"output_tokens":2}}`,
			"/v1/responses", `{"model":"m","input":"hi"}`, openairesp.New(openairesp.Options{})},
		{"chat", `{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"See the site.","annotations":[` + annotation + `]},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`,
			"/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, openaichat.New(openaichat.Options{})},
	} {
		srv, answer := vendorProxy(t, func(url string) (llm.Provider, error) {
			return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
		}, c.codec)
		answer(c.reply)
		status, _, raw := ask(t, srv, c.path, c.request)
		if status != http.StatusOK || !strings.Contains(raw, `"annotations":[`+annotation+`]`) {
			t.Fatalf("%s: status = %d, the annotations went missing:\n%s", c.name, status, raw)
		}
	}
}

func TestAnnotationsAnotherWireCannotCarryAreReported(t *testing.T) {
	srv, answer := vendorProxy(t, func(url string) (llm.Provider, error) {
		return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
	}, anthropicmsg.New(anthropicmsg.Options{}))
	answer(`{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"See the site.","annotations":[` + annotation + `]},"finish_reason":"stop"}]}`)
	resp, err := srv.Client().Post(srv.URL+"/v1/messages", "application/json",
		strings.NewReader(`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	if !strings.Contains(resp.Header.Get(httpx.DiagnosticsHeader), llm.DropExtraField) {
		t.Fatalf("diagnostics = %q: the annotations were lost and nothing said so", resp.Header.Get(httpx.DiagnosticsHeader))
	}
}

func TestStreamedAnnotationsSurviveTheirOwnWire(t *testing.T) {
	backend, emit := sseBackend(t, "text/event-stream")
	emit([]string{
		"event: response.created\ndata: " + `{"type":"response.created","response":{"id":"resp_1","model":"m","status":"in_progress"}}` + "\n\n",
		"event: response.output_item.added\ndata: " + `{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]}}` + "\n\n",
		"event: response.output_text.delta\ndata: " + `{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"See the site."}` + "\n\n",
		"event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"See the site.","annotations":[` + annotation + `]}]}}` + "\n\n",
		"event: response.completed\ndata: " + `{"type":"response.completed","response":{"id":"resp_1","model":"m","status":"completed","usage":{"input_tokens":3,"output_tokens":2}}}` + "\n\n",
	})
	p, err := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
	if err != nil {
		t.Fatal(err)
	}
	srv := front(t, p, openairesp.New(openairesp.Options{}))
	resp, err := srv.Client().Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"m","input":"hi","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(body), "response.output_text.annotation.added") || !strings.Contains(string(body), `"url":"https://leelsey.com"`) {
		t.Fatalf("the streamed annotation went missing:\n%s", body)
	}
	if strings.Count(string(body), "See the site.") < 1 {
		t.Fatalf("the text went missing:\n%s", body)
	}
}

// A strict caller refuses a loss, and fields its own wire writes back are none.
func TestStrictTakesTheFieldsItsOwnWireWritesBack(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		_, _ = w.Write([]byte(`{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"See the site.","annotations":[` + annotation + `]},"finish_reason":"stop"}]}`))
	}))
	t.Cleanup(up.Close)
	p, err := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		codec       wire.Codec
		path, body  string
		wantRefused bool
	}{
		{openaichat.New(openaichat.Options{}), "/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, false},
		{anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages", `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, true},
	} {
		gc, err := goose.New(goose.WithProvider(p), goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
		if err != nil {
			t.Fatal(err)
		}
		s, err := httpx.New(gc, httpx.Options{Codecs: []wire.Codec{c.codec}})
		if err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", c.path, strings.NewReader(c.body)))
		if refused := rec.Code != http.StatusOK; refused != c.wantRefused {
			t.Fatalf("%s: status = %d, want refused = %v: %s", c.codec.Name(), rec.Code, c.wantRefused, rec.Body)
		}
	}
}

// A backend's fields beside an empty text, such as a chat backend's reasoning
// beside the call it decided on, are said to be lost where they cannot go.
func TestFieldsBesideAnEmptyTextAreNamedWhereTheyCannotGo(t *testing.T) {
	srv, answer := vendorProxy(t, func(url string) (llm.Provider, error) {
		return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
	}, anthropicmsg.New(anthropicmsg.Options{}))
	answer(`{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"","reasoning":"I should call the weather tool.",
		"tool_calls":[{"id":"t1","type":"function","function":{"name":"weather","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`)
	resp, err := srv.Client().Post(srv.URL+"/v1/messages", "application/json",
		strings.NewReader(`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"weather?"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	if !strings.Contains(resp.Header.Get(httpx.DiagnosticsHeader), llm.DropExtraField) {
		t.Fatalf("diagnostics = %q: the reasoning went without a word", resp.Header.Get(httpx.DiagnosticsHeader))
	}
}

// One stream writes two messages' text as one, so the second's annotations
// would point into the first's words; that is said rather than served as right.
func TestAnnotationsOfALaterStreamedMessageAreNamed(t *testing.T) {
	backend, emit := sseBackend(t, "text/event-stream")
	item := func(id, text string) []string {
		return []string{
			"event: response.output_item.added\ndata: " + `{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"` + id + `","role":"assistant","status":"in_progress","content":[]}}` + "\n\n",
			"event: response.output_text.delta\ndata: " + `{"type":"response.output_text.delta","item_id":"` + id + `","output_index":0,"content_index":0,"delta":"` + text + `"}` + "\n\n",
			"event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"` + id + `","role":"assistant","status":"completed","content":[{"type":"output_text","text":"` + text + `","annotations":[` + annotation + `]}]}}` + "\n\n",
		}
	}
	events := []string{"event: response.created\ndata: " + `{"type":"response.created","response":{"id":"resp_1","model":"m","status":"in_progress"}}` + "\n\n"}
	events = append(events, item("msg_1", "Alpha")...)
	events = append(events, item("msg_2", "Bravo")...)
	events = append(events, "event: response.completed\ndata: "+`{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}`+"\n\n")
	emit(events)
	p, _ := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
	c, _ := goose.New(goose.WithProvider(p))
	s, err := c.Stream(t.Context(), &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}},
		goose.WithFormat(openairesp.Name))
	if err != nil {
		t.Fatal(err)
	}
	for range s.Frames() {
	}
	_ = s.Close()
	found := 0
	for _, d := range s.Diagnostics() {
		if d.Code == llm.DropExtraField && d.Field == "annotations" {
			found++
		}
	}
	if found != 1 {
		t.Fatalf("diagnostics = %+v: only the second message's annotations are misplaced, and they are said to be", s.Diagnostics())
	}
}

// One message's parts are streamed as one text, which keeps one value of a
// field each part wrote beside it; the values that did not travel are named.
func TestFieldsPartsOfAStreamedMessageWroteDifferentlyAreNamed(t *testing.T) {
	for _, c := range []struct {
		a, b string
		lost bool
	}{{`"a"`, `"b"`, true}, {`"a"`, `"a"`, false}} {
		backend, emit := sseBackend(t, "text/event-stream")
		emit([]string{
			"event: response.created\ndata: " + `{"type":"response.created","response":{"id":"resp_1","model":"m","status":"in_progress"}}` + "\n\n",
			"event: response.output_text.delta\ndata: " + `{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"Alpha"}` + "\n\n",
			"event: response.output_text.delta\ndata: " + `{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":1,"delta":"Bravo"}` + "\n\n",
			"event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[` +
				`{"type":"output_text","text":"Alpha","seed":` + c.a + `},{"type":"output_text","text":"Bravo","seed":` + c.b + `}]}}` + "\n\n",
			"event: response.completed\ndata: " + `{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}` + "\n\n",
		})
		p, _ := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
		gc, _ := goose.New(goose.WithProvider(p))
		s, err := gc.Stream(t.Context(), &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}},
			goose.WithFormat(openairesp.Name))
		if err != nil {
			t.Fatal(err)
		}
		for range s.Frames() {
		}
		_ = s.Close()
		if named := s.Diagnostics().Has(llm.DropExtraField); named != c.lost {
			t.Fatalf("%s then %s: diagnostics = %+v", c.a, c.b, s.Diagnostics())
		}
	}
}

// An item between two messages ends the first on the Responses wire, so the
// second's annotations point at its own text and nothing is lost; text that is
// streamed after other text in one run is what misplaces them.
func TestAnnotationsAreNamedOnlyWhereAStreamMisplacesThem(t *testing.T) {
	message := func(id string, parts ...string) []string {
		var content []string
		for i, text := range parts {
			c := `{"type":"output_text","text":"` + text + `"}`
			if i == len(parts)-1 {
				c = `{"type":"output_text","text":"` + text + `","annotations":[` + annotation + `]}`
			}
			content = append(content, c)
		}
		events := []string{"event: response.output_item.added\ndata: " + `{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"` + id + `","role":"assistant","status":"in_progress","content":[]}}` + "\n\n"}
		for i, text := range parts {
			events = append(events, "event: response.output_text.delta\ndata: "+`{"type":"response.output_text.delta","item_id":"`+id+`","output_index":0,"content_index":`+string(rune('0'+i))+`,"delta":"`+text+`"}`+"\n\n")
		}
		return append(events, "event: response.output_item.done\ndata: "+`{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"`+id+`","role":"assistant","status":"completed","content":[`+strings.Join(content, ",")+`]}}`+"\n\n")
	}
	// An item between two messages ends the first on this wire only where
	// it is written as an item of its own: one that streams nothing leaves
	// the message open, and the second's text runs on in it.
	between := func(item string) []string {
		events := append(message("msg_1", "Alpha"),
			"event: response.output_item.added\ndata: "+`{"type":"response.output_item.added","output_index":1,"item":`+item+`}`+"\n\n",
			"event: response.output_item.done\ndata: "+`{"type":"response.output_item.done","output_index":1,"item":`+item+`}`+"\n\n")
		return append(events, message("msg_2", "Bravo")...)
	}
	spelledOtherwise := []string{
		"event: response.output_item.added\ndata: " + `{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]}}` + "\n\n",
		"event: response.output_text.delta\ndata: " + `{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"Alpha"}` + "\n\n",
		"event: response.output_text.delta\ndata: " + `{"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":1,"delta":"Bravo"}` + "\n\n",
		"event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Alpha"},{"type":"output_text","text":"Bravo","Annotations":[` + annotation + `]}]}}` + "\n\n",
	}
	// A backend that never announces its items still names them as they
	// close, and the second's text runs on after the first's.
	var unannounced []string
	for _, m := range [][2]string{{"msg_1", `{"type":"output_text","text":"Alpha"}`}, {"msg_2", `{"type":"output_text","text":"Bravo","annotations":[` + annotation + `]}`}} {
		unannounced = append(unannounced, "event: response.output_item.done\ndata: "+`{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"`+m[0]+`","role":"assistant","status":"completed","content":[`+m[1]+`]}}`+"\n\n")
	}
	for _, c := range []struct {
		name      string
		events    []string
		misplaced bool
	}{
		{"a search between", between(`{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"q"}}`), false},
		{"a reasoning item between", between(`{"type":"reasoning","id":"rs_1","summary":[]}`), false},
		{"a generated image between", between(`{"type":"image_generation_call","id":"ig_1","status":"completed","result":"iVBORw0KGgo="}`), false},
		{"a failed image between", between(`{"type":"image_generation_call","id":"ig_1","status":"failed","result":null}`), true},
		{"an empty reasoning item between", between(`{"type":"reasoning","summary":[]}`), true},
		{"two parts of one message", message("msg_1", "Alpha", "Bravo"), true},
		{"two parts, annotations spelled another way", spelledOtherwise, true},
		{"two messages never announced", unannounced, true},
		{"one message alone", message("msg_1", "Alpha"), false},
	} {
		backend, emit := sseBackend(t, "text/event-stream")
		events := append([]string{"event: response.created\ndata: " + `{"type":"response.created","response":{"id":"resp_1","model":"m","status":"in_progress"}}` + "\n\n"}, c.events...)
		emit(append(events, "event: response.completed\ndata: "+`{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}`+"\n\n"))
		p, _ := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
		gc, _ := goose.New(goose.WithProvider(p), goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
		s, _ := httpx.New(gc, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"m","input":"hi","stream":true}`)))
		failed := strings.Contains(rec.Body.String(), "response.failed")
		if failed != c.misplaced {
			t.Fatalf("%s: refused = %v, want %v:\n%s", c.name, failed, c.misplaced, rec.Body)
		}
	}

	// Nor is a message's text written twice where its deltas do not name it.
	{
		backend, emit := sseBackend(t, "text/event-stream")
		emit([]string{
			"event: response.output_item.added\ndata: " + `{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]}}` + "\n\n",
			"event: response.output_text.delta\ndata: " + `{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"Hello"}` + "\n\n",
			"event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello"}]}}` + "\n\n",
			"event: response.completed\ndata: " + `{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}` + "\n\n",
		})
		p, _ := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
		gc, _ := goose.New(goose.WithProvider(p))
		s, _ := httpx.New(gc, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"m","input":"hi","stream":true}`)))
		if n := strings.Count(rec.Body.String(), `"delta":"Hello"`); n != 1 {
			t.Fatalf("the text went %d times:\n%s", n, rec.Body)
		}
	}

	// Nor where its deltas name nothing and its close names it.
	{
		backend, emit := sseBackend(t, "text/event-stream")
		var events []string
		for _, m := range [][2]string{{"msg_1", "Hello"}, {"msg_2", "Again"}} {
			events = append(events,
				"event: response.output_text.delta\ndata: "+`{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"`+m[1]+`"}`+"\n\n",
				"event: response.output_item.done\ndata: "+`{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"`+m[0]+`","role":"assistant","status":"completed","content":[{"type":"output_text","text":"`+m[1]+`"}]}}`+"\n\n")
		}
		emit(append(events, "event: response.completed\ndata: "+`{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}`+"\n\n"))
		p, _ := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
		gc, _ := goose.New(goose.WithProvider(p))
		s, _ := httpx.New(gc, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"m","input":"hi","stream":true}`)))
		for _, word := range []string{"Hello", "Again"} {
			if n := strings.Count(rec.Body.String(), `"delta":"`+word+`"`); n != 1 {
				t.Fatalf("%s went %d times:\n%s", word, n, rec.Body)
			}
		}
	}

	// Nor is the second's text lost for the first having streamed none.
	{
		backend, emit := sseBackend(t, "text/event-stream")
		emit(append(unannounced, "event: response.completed\ndata: "+`{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}`+"\n\n"))
		p, _ := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
		gc, _ := goose.New(goose.WithProvider(p))
		s, _ := httpx.New(gc, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"m","input":"hi","stream":true}`)))
		if !strings.Contains(rec.Body.String(), `"delta":"Bravo"`) {
			t.Fatalf("the second message's text was lost:\n%s", rec.Body)
		}
	}

	// An item the stream cannot write leaves the message open too; it is a
	// loss of its own, so the run it leaves is read without a strict caller.
	backend, emit := sseBackend(t, "text/event-stream")
	events := append([]string{"event: response.created\ndata: " + `{"type":"response.created","response":{"id":"resp_1","model":"m","status":"in_progress"}}` + "\n\n"},
		between(`{"id":"x_1","status":"completed"}`)...)
	emit(append(events, "event: response.completed\ndata: "+`{"type":"response.completed","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}`+"\n\n"))
	p, _ := openai.New(openai.Options{ID: "up", BaseURL: backend.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
	gc, _ := goose.New(goose.WithProvider(p))
	s, _ := httpx.New(gc, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"m","input":"hi","stream":true}`)))
	if d := rec.Result().Trailer.Get(httpx.DiagnosticsHeader); !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("diagnostics %q: the annotations were read against text that was not theirs", d)
	}
}

// Annotations that are not a list are no annotations the Responses wire can
// write, and are said to be lost rather than written as an empty list.
func TestAnnotationsThatAreNotAListAreNamed(t *testing.T) {
	srv, answer := vendorProxy(t, func(url string) (llm.Provider, error) {
		return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
	}, openairesp.New(openairesp.Options{}))
	answer(`{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"See.","annotations":` + annotation + `}]}],"usage":{"input_tokens":1,"output_tokens":1}}`)
	resp, err := srv.Client().Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"m","input":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	if !strings.Contains(resp.Header.Get(httpx.DiagnosticsHeader), llm.DropExtraField) {
		t.Fatalf("diagnostics = %q: the annotations went without a word", resp.Header.Get(httpx.DiagnosticsHeader))
	}
}

// Annotations a backend spelled in another case are its annotations, written
// once under the wire's own name rather than shadowed by an empty list.
func TestAnnotationsSpelledAnotherWayAreTheAnnotations(t *testing.T) {
	srv, answer := vendorProxy(t, func(url string) (llm.Provider, error) {
		return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
	}, openairesp.New(openairesp.Options{}))
	answer(`{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"See.","Annotations":[` + annotation + `]}]}],"usage":{"input_tokens":1,"output_tokens":1}}`)
	resp, err := srv.Client().Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"m","input":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if strings.Contains(string(body), `"Annotations"`) || strings.Contains(string(body), `"annotations":[]`) {
		t.Fatalf("answer %s: the annotations were shadowed by an empty list", body)
	}
}

// Annotations given in two spellings are written once, and the other is said
// not to have travelled.
func TestAnnotationsGivenTwiceAreNamed(t *testing.T) {
	srv, answer := vendorProxy(t, func(url string) (llm.Provider, error) {
		return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
	}, openairesp.New(openairesp.Options{}))
	answer(`{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"See.","annotations":[` + annotation + `],"Annotations":[` + annotation + `]}]}],"usage":{"input_tokens":1,"output_tokens":1}}`)
	resp, err := srv.Client().Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"m","input":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	if !strings.Contains(resp.Header.Get(httpx.DiagnosticsHeader), llm.DropExtraField) {
		t.Fatalf("diagnostics = %q: one spelling went without a word", resp.Header.Get(httpx.DiagnosticsHeader))
	}
}

// A loss a backend repeats on every chunk is said once, not once for every
// token, in memory or on the row the call books.
func TestALossRepeatedOnEveryChunkIsSaidOnce(t *testing.T) {
	backend, emit := sseBackend(t, "text/event-stream")
	events := []string{
		"event: message_start\ndata: " + `{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":1,"output_tokens":1}}}` + "\n\n",
		"event: content_block_start\ndata: " + `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n",
	}
	for range 2000 {
		events = append(events, "event: content_block_delta\ndata: "+`{"type":"content_block_delta","index":0,"delta":{"type":"x_delta","x":1}}`+"\n\n")
	}
	events = append(events,
		"event: content_block_stop\ndata: "+`{"type":"content_block_stop","index":0}`+"\n\n",
		"event: message_delta\ndata: "+`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`+"\n\n",
		"event: message_stop\ndata: "+`{"type":"message_stop"}`+"\n\n")
	emit(events)
	p, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: backend.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, _ := goose.New(goose.WithProvider(p), goose.WithUsage(mem))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(`{"model":"m","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)))
	if rows := mem.Records(); len(rows) != 1 || len(rows[0].Diags) > 5 {
		n := 0
		if len(rows) > 0 {
			n = len(rows[0].Diags)
		}
		t.Fatalf("rows = %d, diagnostics on the row = %d: a loss repeated on every chunk was kept for every token", len(rows), n)
	}
}

// Annotations a Responses client replays go back to a Responses backend with
// the answer they came on, and what a chat client's history carries beside
// what goose reads is named.
func TestReplayedAnnotationsGoBackOrAreNamed(t *testing.T) {
	up, sent := recorder(t, respAnswer)
	p, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
	rec := proxyTo(t, p, openairesp.New(openairesp.Options{}), "/v1/responses",
		`{"model":"m","input":[{"role":"user","content":"hi"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"See.","annotations":[`+annotation+`]}]},{"role":"user","content":"more"}]}`)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"url_citation"`) {
		t.Fatalf("status = %d, sent %s: the replayed annotations did not go back", rec.Code, *sent)
	}

	cup, _ := recorder(t, gptAnswer)
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: cup.URL, APIKey: "k"})
	rec = proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"See.","annotations":[`+annotation+`]},{"role":"user","content":"more"}]}`)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("status = %d, diagnostics %q: the replayed annotations went without a word", rec.Code, d)
	}
}

// A field that takes a text as its words alone leaves behind what was written
// beside it, and says so; a field that keeps the text whole says nothing.
func TestWhatBesideATextFlattenedIsNamed(t *testing.T) {
	text := `{"type":"input_text","text":"See.","annotations":[` + annotation + `]}`
	for name, body := range map[string]string{
		"instructions": `{"model":"m","input":[{"role":"developer","content":[` + text + `]},{"role":"user","content":"hi"}]}`,
		"tool output": `{"model":"m","input":[{"type":"function_call","call_id":"1","name":"f","arguments":"{}"},` +
			`{"type":"function_call_output","call_id":"1","output":[` + text + `]}]}`,
	} {
		up, sent := recorder(t, respAnswer)
		p, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
		rec := proxyTo(t, p, openairesp.New(openairesp.Options{}), "/v1/responses", body)
		if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Contains(*sent, "url_citation") || !strings.Contains(d, llm.DropExtraField) {
			t.Fatalf("%s: status = %d, diagnostics %q, sent %s: the annotations went without a word", name, rec.Code, d, *sent)
		}
	}

	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages",
		`{"model":"m","max_tokens":16,"system":[{"type":"text","text":"be brief","citations":[`+citation+`]}],"messages":[{"role":"user","content":"hi"}]}`)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || !strings.Contains(*sent, "char_location") || strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("status = %d, diagnostics %q, sent %s: a system text kept whole was said to lose what it kept", rec.Code, d, *sent)
	}
}

// What a chat client's text part says beside its text, a breakpoint a gateway
// reads or annotations replayed on history, goes to no backend, and is said.
func TestWhatAChatTextPartSaysBesideItsTextIsNamed(t *testing.T) {
	up, sent := recorder(t, gptAnswer)
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	for _, part := range []string{
		`{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}`,
		`{"type":"output_text","text":"See.","annotations":[` + annotation + `]}`,
	} {
		rec := proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
			`{"model":"m","messages":[{"role":"user","content":[`+part+`]},{"role":"user","content":"more"}]}`)
		if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || !strings.Contains(d, llm.DropExtraField) {
			t.Fatalf("%s: status = %d, diagnostics %q, sent %s: what the part said beside its text went without a word", part, rec.Code, d, *sent)
		}
	}
	rec := proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("diagnostics %q: a part with nothing beside its text was said to lose something", d)
	}
}

// What an embedder replays beside a text goes to an OpenAI endpoint only where
// that endpoint writes it back, the Responses API its own wire's and chat
// completions none; the rest is named, and a strict caller is refused.
func TestWhatAnEndpointDoesNotWriteBesideATextIsNamed(t *testing.T) {
	for _, c := range []struct{ from, model, answer string }{
		{openairesp.Name, "gpt-4o", gptAnswer},
		{openaichat.Name, "gpt-4o", gptAnswer},
		{openaichat.Name, "gpt-image-1", respAnswer},
	} {
		up, sent := recorder(t, c.answer)
		p, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
		req := func() *llm.Request {
			return &llm.Request{Model: c.model, Messages: []llm.Message{
				{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
				{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Text{Text: "See.", Extra: map[string]json.RawMessage{"annotations": json.RawMessage(`[` + annotation + `]`)}, ExtraFrom: c.from}}},
				{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "more"}}},
			}}
		}
		gc, _ := goose.New(goose.WithProvider(p))
		resp, err := gc.Chat(t.Context(), req())
		if err != nil || strings.Contains(*sent, "url_citation") || !resp.Diagnostics.Has(llm.DropExtraField) {
			t.Fatalf("%s to %s: err = %v, sent %s: the annotations went without a word", c.from, c.model, err, *sent)
		}
		strict, _ := goose.New(goose.WithProvider(p), goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
		if _, err := strict.Chat(t.Context(), req()); llm.AsError(err) == nil || llm.AsError(err).Kind != llm.KindUnsupported && llm.AsError(err).Kind != llm.KindLoss {
			t.Fatalf("%s to %s: err = %v: a strict caller was served the loss", c.from, c.model, err)
		}
	}
}

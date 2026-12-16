// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

// Package roundtrip checks a request and its answer across the whole stack.
package roundtrip

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/provider/openai"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/openaichat"
)

func proxy(t testing.TB) (*httptest.Server, *[]byte) {
	t.Helper()
	var seen []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c","object":"chat.completion","created":1,"model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	t.Cleanup(upstream.Close)

	p, err := openai.New(openai.Options{
		ID: "up", BaseURL: upstream.URL + "/v1", APIKey: "k",
		Dialect: openai.OpenAIDialect(),
	})
	if err != nil {
		t.Fatal(err)
	}
	c, err := goose.New(goose.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openaichat.New(openaichat.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(s.Handler())
	t.Cleanup(front.Close)
	return front, &seen
}

func FuzzOpenAIRequestSurvivesTheProxy(f *testing.F) {
	for _, seed := range []string{
		`{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
		`{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}]}`,
		`{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"system","content":"x"},{"role":"user","content":"hi"}]}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0.5,"top_p":0.9,"max_tokens":64}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"stop":["a","b"],"seed":7,"frequency_penalty":0.25,"presence_penalty":-0.5}`,
		`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`,
		`{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]},{"role":"tool","tool_call_id":"1","content":"42"}],"tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"a":{"type":"number"}},"required":["a"]}}}]}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"tool_choice":"required"}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"s","strict":true,"schema":{"type":"object"}}}}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}`,
	} {
		f.Add(seed)
	}
	front, seen := proxy(f)
	f.Fuzz(func(t *testing.T, body string) {
		if !json.Valid([]byte(body)) {
			return
		}
		resp, err := front.Client().Post(front.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return
		}
		compare(t, body, *seen, resp.Header.Get(httpx.DiagnosticsHeader))
	})
}

func compare(t testing.TB, sent string, got []byte, reported string) {
	t.Helper()
	if spelledTwice([]byte(sent)) {
		return
	}
	in, okIn := foldRead([]byte(sent))
	out, okOut := foldRead(got)
	if !okIn || !okOut {
		return
	}
	normalise(in)
	normalise(out)

	fail := func(what string, want, have any) {
		t.Helper()
		if reported == "" {
			t.Fatalf("%s changed and nothing said so\n sent: %v\n  got: %v\n from: %s", what, want, have, sent)
		}
	}

	for _, field := range []string{
		"temperature", "top_p", "max_tokens", "seed", "stop",
		"frequency_penalty", "presence_penalty", "reasoning_effort",
	} {
		want, had := in[field]
		if !had || empty(want) {
			continue
		}
		if have, kept := out[field]; !kept || !reflect.DeepEqual(want, have) {
			fail(field, want, have)
		}
	}

	if names := toolNames(in["tools"]); len(names) > 0 {
		if have := toolNames(out["tools"]); !reflect.DeepEqual(names, have) {
			fail("tools", names, have)
		}
	}

	for _, field := range []string{"response_format", "tool_choice"} {
		want := in[field]
		if !asks(want) && !isString(want) {
			continue
		}
		if _, kept := out[field]; !kept {
			fail(field, want, nil)
		}
	}

	// The system turns a conversation leads with are its system prompt, which
	// goes as one, and an assistant turn that follows one whose calls are not
	// yet answered goes as part of it.
	want, have := leadingSystemAsOne(joinedRoles(in["messages"])), leadingSystemAsOne(roles(out["messages"]))
	if !reflect.DeepEqual(want, have) {
		fail("messages", want, have)
	}
}

func roles(v any) []string {
	list, ok := v.([]any)
	if !ok {
		return nil
	}
	var out []string
	for _, entry := range list {
		m, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		out = append(out, role)
	}
	return out
}

// joinedRoles is roles with each assistant turn that follows an assistant turn
// holding calls, or the one call the older wire wrote, left out, as joined to
// it.
func joinedRoles(v any) []string {
	list, _ := v.([]any)
	var out []string
	calling := false
	for _, entry := range list {
		m, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		if role == "assistant" && calling {
			continue
		}
		calls, _ := m["tool_calls"].([]any)
		legacy, _ := m["function_call"].(map[string]any)
		named, _ := legacy["name"].(string)
		calling = role == "assistant" && (len(calls) > 0 || named != "")
		out = append(out, role)
	}
	return out
}

// foldRead reads a request the way the decoder under test reads one: a field
// is matched without regard to the case it was written in, and where an object
// spells one field twice the last spelling is the one that lands. A map cannot
// say which of two spellings came last, so the object is read in the order it
// was written rather than folded afterwards.
func foldRead(raw []byte) (map[string]any, bool) {
	v, err := foldValue(json.NewDecoder(bytes.NewReader(raw)))
	if err != nil {
		return nil, false
	}
	body, ok := v.(map[string]any)
	return body, ok
}

// lower folds an object's keys after the fact, for a body already decoded and
// read only for shapes no wire spells twice. Where a field could be spelled
// twice in the one object, read the body with foldRead instead: which spelling
// landed is not something this can say.
func lower(m map[string]any) {
	for k, v := range m {
		if folded := foldKey(k); folded != k {
			if _, taken := m[folded]; !taken {
				m[folded] = v
			}
			delete(m, k)
		}
	}
}

// foldKey spells a key as the decoders match it: encoding/json folds case by
// Unicode's simple folding, under which "ſ" is an "s" and the Kelvin sign a "k",
// and by nothing else, so "İ", whose lower case is an "i", folds to itself.
func foldKey(s string) string {
	var b strings.Builder
	for _, r := range s {
		low := r
		for f := unicode.SimpleFold(r); f != r; f = unicode.SimpleFold(f) {
			low = min(low, f)
		}
		if low < utf8.RuneSelf {
			low = unicode.ToLower(low)
		}
		b.WriteRune(low)
	}
	return b.String()
}

// spelledTwice says an object in raw spells an object or a list twice, in
// one case or two. A decoder reads the second into what the first left, or in
// place of it, as the type it reads it into has it, which the body does not
// say, so there is nothing known to compare it with.
func spelledTwice(raw []byte) bool {
	dec := json.NewDecoder(bytes.NewReader(raw))
	// value reads one value and says whether it was an object or a list, and
	// whether one inside it spells such a field twice.
	var value func() (composite, twice bool)
	value = func() (bool, bool) {
		tok, err := dec.Token()
		if err != nil {
			return false, false
		}
		delim, ok := tok.(json.Delim)
		if !ok {
			return false, false
		}
		seen, found := map[string]bool{}, false
		for dec.More() {
			name := ""
			if delim == '{' {
				key, err := dec.Token()
				if err != nil {
					return true, found
				}
				s, _ := key.(string)
				name = foldKey(s)
			}
			composite, twice := value()
			found = found || twice
			if delim == '{' && composite {
				found = found || seen[name]
				seen[name] = true
			}
		}
		_, _ = dec.Token()
		return true, found
	}
	_, twice := value()
	return twice
}

func foldValue(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	delim, ok := tok.(json.Delim)
	if !ok {
		return tok, nil
	}
	switch delim {
	case '{':
		body := map[string]any{}
		for dec.More() {
			key, err := dec.Token()
			if err != nil {
				return nil, err
			}
			name, _ := key.(string)
			v, err := foldValue(dec)
			if err != nil {
				return nil, err
			}
			// A null leaves a decoded field as it was or empties it, as its
			// type has it; either way nothing is known of it to compare.
			if v == nil {
				delete(body, foldKey(name))
				continue
			}
			body[foldKey(name)] = v
		}
		_, err := dec.Token()
		return body, err
	case '[':
		list := []any{}
		for dec.More() {
			v, err := foldValue(dec)
			if err != nil {
				return nil, err
			}
			list = append(list, v)
		}
		_, err := dec.Token()
		return list, err
	}
	return nil, fmt.Errorf("unexpected %v", delim)
}

func toolNames(v any) []string {
	list, ok := v.([]any)
	if !ok {
		return nil
	}
	var out []string
	for _, entry := range list {
		tool, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		fn, ok := tool["function"].(map[string]any)
		if !ok {
			continue
		}
		if name, ok := fn["name"].(string); ok {
			out = append(out, name)
		}
	}
	return out
}

func asks(v any) bool {
	m, ok := v.(map[string]any)
	if !ok || len(m) == 0 {
		return false
	}
	kind, _ := m["type"].(string)
	// A response format of "text" is plain prose, which asks for nothing.
	return kind != "" && kind != "disabled" && kind != "none" && kind != "text"
}

func isString(v any) bool {
	s, ok := v.(string)
	return ok && s != "" && s != "none"
}

func empty(v any) bool {
	switch c := v.(type) {
	case nil:
		return true
	case string:
		return c == ""
	case []any:
		return len(c) == 0
	}
	return false
}

func normalise(body map[string]any) {
	// This wire takes a stop sequence as a string or as a list of them, and a
	// list holding the one string is that string. Reading it as the list it
	// also means is not the request changing under the caller. An empty one is
	// no stop sequence at all, and stays the empty thing it was so that the
	// check below still passes over it.
	if only, ok := body["stop"].(string); ok && only != "" {
		body["stop"] = []any{only}
	}
	msgs, ok := body["messages"].([]any)
	if !ok {
		return
	}
	for len(msgs) > 0 {
		m, ok := msgs[0].(map[string]any)
		if !ok || (m["role"] != "system" && m["role"] != "developer") || !empty(m["content"]) {
			break
		}
		msgs = msgs[1:]
	}
	body["messages"] = msgs
	known := map[string]bool{
		"role": true, "content": true, "name": true,
		"tool_calls": true, "tool_call_id": true, "refusal": true, "function_call": true,
	}
	for _, entry := range msgs {
		m, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		for k := range m {
			if !known[k] {
				delete(m, k)
			}
		}
		if parts, ok := m["content"].([]any); ok && len(parts) == 1 {
			if part, ok := parts[0].(map[string]any); ok && part["type"] == "text" {
				m["content"] = part["text"]
			}
		}
		if empty(m["content"]) {
			delete(m, "content")
		}
	}
}

func TestAParticipantNameReachesTheBackend(t *testing.T) {
	front, seen := proxy(t)
	post(t, front, `{"model":"m","messages":[{"role":"user","name":"alice","content":"hi"}]}`)
	if !strings.Contains(string(*seen), `"name":"alice"`) {
		t.Fatalf("the name on a message went missing: %s", *seen)
	}
}

func TestAConversationThatRendersToNothingIsRefused(t *testing.T) {
	front, seen := proxy(t)
	for _, body := range []string{
		`{"model":"m","messages":[{"role":"system"}]}`,
		`{"model":"m","messages":[{"role":"system","content":""}]}`,
		`{"model":"m","messages":[]}`,
		`{"model":"m"}`,
	} {
		status, _ := post(t, front, body)
		if status == http.StatusOK {
			t.Errorf("%s served 200 having sent the backend %s", body, *seen)
		}
	}
}

func TestANamelessToolIsRefusedBeforeAnythingIsSpent(t *testing.T) {
	front, seen := proxy(t)
	*seen = nil
	status, body := post(t, front, `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"parameters":{}}}]}`)
	if status == http.StatusOK {
		t.Fatalf("served 200: %s", body)
	}
	if len(*seen) > 0 {
		t.Fatalf("the request reached the backend: %s", *seen)
	}
}

func post(t *testing.T, front *httptest.Server, body string) (int, string) {
	t.Helper()
	resp, err := front.Client().Post(front.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(out)
}

// The check is only worth what it reads the request as. Two spellings of one
// field are read the way the decoder under test reads them, and a stop
// sequence that is not one is not a change.
func TestTheCheckReadsARequestTheWayTheDecoderDoes(t *testing.T) {
	for _, tc := range []struct{ what, body string }{
		{"two spellings of a field", `{"messages":[{"role":"000000","Role":"user"}]}`},
		{"a stop sequence that is not one", `{"messages":[{"role":"user","content":"hi"}],"stop":""}`},
	} {
		t.Run(tc.what, func(t *testing.T) {
			front, seen := proxy(t)
			post(t, front, tc.body)
			compare(t, tc.body, *seen, "")
		})
	}
}

// An ordinary streamed call through the commonest provider and wire pair says
// nothing was lost, because nothing was.
func TestAnOrdinaryStreamReportsNoLoss(t *testing.T) {
	chunk := func(body string) string { return "data: " + body + "\n\n" }
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		// This wire models eight fields of a chunk, so anything else a backend
		// sends travels as a field goose has no place for. Here one of them
		// does not change between chunks and one does, on every chunk including
		// the contentless last one — the shape that decides whether the end of
		// a stream can be read as a loss.
		for _, b := range []string{
			`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","system_fingerprint":"fp_9","x_backend_nonce":"aaa","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
			`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","system_fingerprint":"fp_9","x_backend_nonce":"bbb","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","system_fingerprint":"fp_9","x_backend_nonce":"ccc","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
		} {
			_, _ = w.Write([]byte(chunk(b)))
			w.(http.Flusher).Flush()
		}
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer up.Close()

	p, err := openai.New(openai.Options{ID: "up", BaseURL: up.URL + "/v1", APIKey: "k", Dialect: openai.OpenAIDialect()})
	if err != nil {
		t.Fatal(err)
	}
	c, err := goose.New(goose.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openaichat.New(openaichat.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(s.Handler())
	defer front.Close()

	resp, err := front.Client().Post(front.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if got := resp.Trailer.Get(httpx.DiagnosticsHeader); got != "" {
		t.Errorf("an ordinary stream reported %q\n%s", got, body)
	}
	if got := resp.Header.Get(httpx.DiagnosticsHeader); got != "" {
		t.Errorf("an ordinary stream reported %q\n%s", got, body)
	}
	// The stream has to be the one this is about, or it holds nothing: the
	// answer arrived, the fields goose has no place for travelled, and the one
	// on the chunk with no content was in fact left behind.
	for _, want := range []string{`"content":"hi"`, `"x_backend_nonce":"bbb"`} {
		if !strings.Contains(string(body), want) {
			t.Errorf("%s did not reach the caller\n%s", want, body)
		}
	}
	if strings.Contains(string(body), `"ccc"`) {
		t.Error("nothing was stranded, so this says nothing about what is said when something is")
	}
}

// The system turns a chat client leads with go as one system prompt, set
// apart so one's words do not run into the next's.
func TestLeadingSystemTurnsAreSetApart(t *testing.T) {
	up, sent := recorder(t, gptAnswer)
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"system","content":"x"},{"role":"user","content":"hi"}]}`)
	if !strings.Contains(*sent, `{"content":"be brief\n\nx","role":"system"}`) {
		t.Fatalf("sent %s: the system turns ran together", *sent)
	}
}

// A system turn's name goes nowhere, since the turns a conversation leads with
// go as its system prompt, and that is said.
func TestASystemTurnsNameIsSaidNotToTravel(t *testing.T) {
	up, sent := recorder(t, gptAnswer)
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"system","name":"policy","content":"be brief"},{"role":"user","content":"hi"}]}`)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Contains(*sent, "policy") || !strings.Contains(d, "drop.extra_field") {
		t.Fatalf("status = %d, diagnostics %q, sent %s: the name went without a word", rec.Code, d, *sent)
	}
	rec = proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}]}`)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); strings.Contains(d, "drop.extra_field") {
		t.Fatalf("diagnostics %q: a system turn with no name was said to lose one", d)
	}
}

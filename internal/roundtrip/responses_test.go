// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package roundtrip

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/openai"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/openaichat"
	"github.com/leelsey/goose/wire/openairesp"
)

func responsesProxy(t testing.TB) (*httptest.Server, *[]byte) {
	t.Helper()
	var seen []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"resp_1","object":"response","created_at":1,"model":"m","status":"completed",
			"output":[{"type":"message","role":"assistant","status":"completed",
			"content":[{"type":"output_text","text":"ok"}]}],
			"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`))
	}))
	t.Cleanup(upstream.Close)

	p, err := openai.New(openai.Options{
		ID: "up", BaseURL: upstream.URL + "/v1", APIKey: "k", Dialect: openai.OpenAIDialect(),
	})
	if err != nil {
		t.Fatal(err)
	}
	c, err := goose.New(goose.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(s.Handler())
	t.Cleanup(front.Close)
	return front, &seen
}

func FuzzResponsesRequestSurvivesTheProxy(f *testing.F) {
	for _, seed := range []string{
		`{"model":"m","input":"hi"}`,
		`{"model":"m","input":[{"role":"user","content":"hi"}]}`,
		`{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}],"temperature":0.5,"top_p":0.9,"max_output_tokens":64}`,
		`{"model":"m","input":"hi","instructions":"be brief"}`,
		`{"model":"m","input":[{"role":"developer","content":"x"},{"role":"user","content":"hi"}]}`,
		`{"model":"m","instructions":"be brief","input":[{"role":"system","content":"x"},{"role":"user","content":"hi"}]}`,
		`{"model":"m","input":[{"Role":"developer","content":"x"},{"role":"user","content":"hi"}]}`,
		`{"model":"m","instruCtions":"0","input":[{"role":"system","content":"1"},{"role":"user","content":"hi"}]}`,
		`{"model":"m","input":"hi","tools":[{"type":"function","name":"f","description":"d","parameters":{"type":"object"}}]}`,
		`{"model":"m","input":"hi","tools":[{"type":"custom","name":"a"},{"type":"function","name":"f"}],"tool_choice":"required"}`,
		`{"model":"m","input":"hi","reasoning":{"effort":"high"}}`,
		`{"model":"m","input":[{"type":"function_call","call_id":"1","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"1","output":"42"}]}`,
		`{"model":"m","İnput":[{"type":"function_call","call_id":"1","name":"f","arguments":"{}"}],"input":"hi"}`,
		`{"model":"m","input":"hi","text":{"format":{"type":"json_schema","name":"s","schema":{"type":"object"}}}}`,
	} {
		f.Add(seed)
	}
	front, seen := responsesProxy(f)
	f.Fuzz(func(t *testing.T, body string) {
		if !json.Valid([]byte(body)) {
			return
		}
		resp, err := front.Client().Post(front.URL+"/v1/responses", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return
		}
		compareResponses(t, body, *seen, resp.Header.Get(httpx.DiagnosticsHeader))
	})
}

func compareResponses(t testing.TB, sent string, got []byte, reported string) {
	t.Helper()
	if spelledTwice([]byte(sent)) {
		return
	}
	// Read as the decoder reads it: the request's own fields, and an input
	// item's, by the names they were written with, the last of two landing,
	// and a tool in any case, as a struct is read.
	var in, out map[string]json.RawMessage
	if json.Unmarshal([]byte(sent), &in) != nil || json.Unmarshal(got, &out) != nil {
		return
	}
	value := func(raw json.RawMessage) any {
		var v any
		_ = json.Unmarshal(raw, &v)
		return v
	}
	folded := func(raw json.RawMessage) any {
		v, _ := foldValue(json.NewDecoder(bytes.NewReader(raw)))
		return v
	}
	fail := func(what string, want, have any) {
		t.Helper()
		if reported == "" {
			t.Fatalf("%s changed and nothing said so\n sent: %v\n  got: %v\n from: %s", what, want, have, sent)
		}
	}
	for _, field := range []string{"temperature", "top_p", "max_output_tokens"} {
		want := value(in[field])
		if empty(want) {
			continue
		}
		if have := value(out[field]); !reflect.DeepEqual(want, have) {
			fail(field, want, have)
		}
	}
	if names := responsesToolNames(folded(in["tools"])); len(names) > 0 {
		if have := responsesToolNames(folded(out["tools"])); !reflect.DeepEqual(names, have) {
			fail("tools", names, have)
		}
	}
	// The system turns the input leads with join the instructions, after
	// what the instructions already said.
	items, text := inputItems(in["input"])
	lead := leadingSystemItems(items)
	if want, _ := value(in["instructions"]).(string); want != "" {
		if have, _ := value(out["instructions"]).(string); have != want && (lead == 0 || !strings.HasPrefix(have, want)) {
			fail("instructions", want, have)
		}
	}
	// An empty message carries nothing a backend is sent: it sets no turn
	// apart, or stands as an empty turn a backend drops and names.
	want := itemKinds(slices.DeleteFunc(slices.Clone(items[lead:]), emptyMessage))
	if text {
		want = []string{"message"}
	}
	if sentItems, _ := inputItems(out["input"]); !slices.Equal(want, itemKinds(sentItems)) {
		fail("input", want, itemKinds(sentItems))
	}
}

// inputItems reads an input as the decoder reads it, each item's fields by
// the names they were written with. text says the input was a text alone.
func inputItems(input json.RawMessage) (items []map[string]json.RawMessage, text bool) {
	var s string
	if json.Unmarshal(input, &s) == nil {
		return nil, true
	}
	_ = json.Unmarshal(input, &items)
	return items, false
}

func itemField(item map[string]json.RawMessage, name string) string {
	var s string
	_ = json.Unmarshal(item[name], &s)
	return s
}

// emptyMessage says an item is a message that carries nothing: no content,
// or only refusals with no words, and texts with no words and nothing but
// empty fields beside them.
func emptyMessage(item map[string]json.RawMessage) bool {
	if kind := itemField(item, "type"); kind != "" && kind != "message" {
		return false
	}
	raw := bytes.TrimSpace(item["content"])
	var s string
	if len(raw) == 0 || string(raw) == "null" || json.Unmarshal(raw, &s) == nil && s == "" {
		return true
	}
	var parts []map[string]json.RawMessage
	if json.Unmarshal(raw, &parts) != nil {
		return false
	}
	for _, part := range parts {
		switch itemField(part, "type") {
		case "input_text", "output_text", "text":
		case "refusal":
			// A refusal that says nothing is read as nothing, whatever is
			// written beside it.
			if itemField(part, "refusal") != "" {
				return false
			}
			continue
		default:
			return false
		}
		if itemField(part, "text") != "" {
			return false
		}
		for k, v := range part {
			var nothing bytes.Buffer
			if k != "type" && k != "text" && (json.Compact(&nothing, v) != nil || !slices.Contains([]string{"null", "[]", "{}"}, nothing.String())) {
				return false
			}
		}
	}
	return true
}

func leadingSystemItems(items []map[string]json.RawMessage) int {
	lead := 0
	for _, item := range items {
		kind, role := itemField(item, "type"), itemField(item, "role")
		if kind != "" && kind != "message" || role != "system" && role != "developer" {
			break
		}
		lead++
	}
	return lead
}

func responsesToolNames(v any) []string {
	list, ok := v.([]any)
	if !ok {
		return nil
	}
	// The functions are built before the tools carried as written are put
	// beside them, so each kind keeps its own order but not its place among
	// the other.
	var functions, carried []string
	for _, entry := range list {
		tool, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		name, ok := tool["name"].(string)
		if !ok || name == "" {
			continue
		}
		if kind, _ := tool["type"].(string); kind == "" || kind == "function" {
			functions = append(functions, name)
		} else {
			carried = append(carried, name)
		}
	}
	return append(functions, carried...)
}

func itemKinds(items []map[string]json.RawMessage) []string {
	var out []string
	for _, item := range items {
		kind := itemField(item, "type")
		if kind == "" {
			kind = "message"
		}
		out = append(out, kind)
	}
	return out
}

func TestResponsesNativeObjectsReachTheBackend(t *testing.T) {
	var seen []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen, _ = io.ReadAll(r.Body)
		_, _ = w.Write([]byte(`{"id":"resp_1","model":"m","status":"completed",
			"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}`))
	}))
	defer upstream.Close()

	p, err := openai.New(openai.Options{ID: "up", BaseURL: upstream.URL, APIKey: "k",
		Dialect: openai.Dialect{Responses: true, Extensions: true}})
	if err != nil {
		t.Fatal(err)
	}
	c, err := goose.New(goose.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(s.Handler())
	defer front.Close()

	resp, err := front.Client().Post(front.URL+"/v1/responses", "application/json", strings.NewReader(
		`{"model":"m","input":"hi","reasoning":{"effort":"high","summary":"detailed"},"text":{"verbosity":"low"}}`))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()

	var out struct {
		Reasoning map[string]any `json:"reasoning"`
		Text      map[string]any `json:"text"`
	}
	if err := json.Unmarshal(seen, &out); err != nil {
		t.Fatalf("%v: %s", err, seen)
	}
	if out.Reasoning["summary"] != "detailed" {
		t.Fatalf("reasoning = %v: the client asked for a detailed summary", out.Reasoning)
	}
	if out.Reasoning["effort"] != "high" {
		t.Fatalf("reasoning = %v", out.Reasoning)
	}
	if out.Text["verbosity"] != "low" {
		t.Fatalf("text = %v: a knob this codec does not model still belongs to the vendor", out.Text)
	}
}

// Each message a Responses client sends is a turn of its own, and the system
// turns gathered into instructions are set apart, so no two run together.
func TestResponsesMessagesStayTurnsOfTheirOwn(t *testing.T) {
	body := `{"model":"m","instructions":"be brief","input":[{"role":"developer","content":"x"},{"role":"developer","content":"y"},` +
		`{"role":"user","content":"a"},{"role":"user","content":"b"}]}`
	front, seen := responsesProxy(t)
	resp, err := front.Client().Post(front.URL+"/v1/responses", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	var out struct {
		Instructions string           `json:"instructions"`
		Input        []map[string]any `json:"input"`
	}
	if err := json.Unmarshal(*seen, &out); err != nil || out.Instructions != "be brief\n\nx\n\ny" || len(out.Input) != 2 {
		t.Fatalf("sent %s (%v): the turns ran together", *seen, err)
	}

	up, sent := recorder(t, gptAnswer)
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	proxyTo(t, cp, openairesp.New(openairesp.Options{}), "/v1/responses", body)
	var chat struct {
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte(*sent), &chat); err != nil || len(chat.Messages) != 3 ||
		chat.Messages[0].Content != "be brief\n\nx\n\ny" || chat.Messages[1].Content != "a" || chat.Messages[2].Content != "b" {
		t.Fatalf("sent %s (%v): the turns ran together", *sent, err)
	}

	// An item between two messages joins the turn before it, and the second
	// message is still a turn of its own.
	for _, c := range []struct{ role, between string }{
		{"assistant", `{"type":"reasoning","id":"rs_1","summary":[]}`},
		{"user", `{"type":"item_reference","id":"msg_0"}`},
	} {
		proxyTo(t, cp, openairesp.New(openairesp.Options{}), "/v1/responses",
			`{"model":"m","input":[{"role":"user","content":"hi"},{"role":"`+c.role+`","content":"First."},`+c.between+`,{"role":"`+c.role+`","content":"Second."},{"role":"user","content":"go on"}]}`)
		if strings.Contains(*sent, "First.Second.") || !strings.Contains(*sent, `"content":"Second."`) {
			t.Fatalf("%s between: sent %s: the turns ran together", c.between, *sent)
		}
	}
	// A reasoning item and the message it led to are one turn.
	proxyTo(t, cp, openairesp.New(openairesp.Options{}), "/v1/responses",
		`{"model":"m","input":[{"role":"user","content":"hi"},{"type":"reasoning","id":"rs_1","summary":[]},{"role":"assistant","content":"Answer."},{"role":"user","content":"go on"}]}`)
	if err := json.Unmarshal([]byte(*sent), &chat); err != nil || len(chat.Messages) != 3 {
		t.Fatalf("sent %s (%v): the reasoning was a turn apart from what it led to", *sent, err)
	}
}

// A message between a turn's calls and their outputs stays a turn of its own,
// and a chat backend, which answers a turn's calls straight after it, is sent
// it as part of the turn whose calls it follows, its words set apart.
func TestResponsesMessageBetweenCallsStaysInTheirTurn(t *testing.T) {
	body := `{"model":"m","input":[{"role":"user","content":"weather?"},` +
		`{"role":"assistant","content":"Checking Paris."},{"type":"function_call","call_id":"c1","name":"w","arguments":"{}"},` +
		`{"role":"assistant","content":"Checking Rome."},{"type":"function_call","call_id":"c2","name":"w","arguments":"{}"},` +
		`{"role":"assistant","content":"Checking Oslo."},{"role":"assistant","content":"That is all."},` +
		`{"type":"function_call_output","call_id":"c1","output":"sun"},{"type":"function_call_output","call_id":"c2","output":"rain"}]}`
	up, sent := recorder(t, gptAnswer)
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	proxyTo(t, cp, openairesp.New(openairesp.Options{}), "/v1/responses", body)
	var chat struct {
		Messages []struct {
			Role      string `json:"role"`
			Content   string `json:"content"`
			ToolCalls []any  `json:"tool_calls"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte(*sent), &chat); err != nil || len(chat.Messages) != 4 ||
		chat.Messages[1].Role != "assistant" || len(chat.Messages[1].ToolCalls) != 2 ||
		chat.Messages[2].Role != "tool" || chat.Messages[3].Role != "tool" {
		t.Fatalf("sent %s (%v): a call was left without its output straight after", *sent, err)
	}
	if chat.Messages[1].Content != "Checking Paris.\n\nChecking Rome.\n\nChecking Oslo.\n\nThat is all." {
		t.Fatalf("content = %q: the turns ran together", chat.Messages[1].Content)
	}

	front, seen := responsesProxy(t)
	resp, err := front.Client().Post(front.URL+"/v1/responses", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	var out struct {
		Input []map[string]any `json:"input"`
	}
	if err := json.Unmarshal(*seen, &out); err != nil || len(out.Input) != 9 {
		t.Fatalf("sent %s (%v): a Responses backend was not sent each item", *seen, err)
	}
}

// An empty message after one of its role carries nothing, so it adds nothing
// to that turn rather than standing as an empty turn a backend would drop.
func TestAnEmptyResponsesMessageLosesNothing(t *testing.T) {
	for _, body := range []string{
		`{"model":"m","input":[{"role":"user","content":"hi"},{"role":"user","content":""}]}`,
		`{"model":"m","input":[{"role":"user","content":"hi"},{"role":"assistant","content":"a"},{"role":"assistant","content":[]},{"role":"user","content":"next"}]}`,
		// Nor does one that begins its role's run.
		`{"model":"m","input":[{"role":"user","content":""},{"role":"user","content":"hi"}]}`,
		`{"model":"m","input":[{"role":"user","content":"hi"},{"role":"assistant","content":[]},{"role":"assistant","content":"a"},{"role":"user","content":"next"}]}`,
		// Nor does it hold the turn's place against the message after it.
		`{"model":"m","input":[{"role":"user","content":"hi"},{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"thought"}]},` +
			`{"role":"assistant","content":[]},{"role":"assistant","content":"answer"},{"role":"user","content":"next"}]}`,
	} {
		up, _ := recorder(t, claudeAnswer)
		cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
		c, _ := goose.New(goose.WithProvider(cp), goose.WithLossPolicy(llm.LossPolicy{Strict: true, Allow: []string{llm.DropSignature}}))
		s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(body)))
		if rec.Code != http.StatusOK {
			t.Fatalf("%s: %d %s: an empty message was taken for a lost turn", body, rec.Code, rec.Body)
		}
	}
}

// A turn sent as part of the one whose calls it follows takes that turn's
// name, and its own, where it had another, is named as not sent.
func TestAJoinedChatTurnsNameIsNamed(t *testing.T) {
	up, sent := recorder(t, gptAnswer)
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"user","content":"hi"},`+
			`{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"w","arguments":"{}"}}]},`+
			`{"role":"assistant","name":"bob","content":"checking"},{"role":"tool","tool_call_id":"c1","content":"sun"}]}`)
	if !strings.Contains(*sent, `"bob"`) && !strings.Contains(rec.Header().Get(httpx.DiagnosticsHeader), llm.DropExtraField) {
		t.Fatalf("sent %s, diagnostics %q: the joined turn's name went without a word", *sent, rec.Header().Get(httpx.DiagnosticsHeader))
	}
}

// How closely an image is to be looked at goes with it to a backend that
// reads the same.
func TestAnImagesDetailReachesAResponsesBackend(t *testing.T) {
	front, seen := responsesProxy(t)
	resp, err := front.Client().Post(front.URL+"/v1/responses", "application/json", strings.NewReader(
		`{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://leelsey.com/a.png","detail":"high"}]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if !strings.Contains(string(*seen), `"detail":"high"`) {
		t.Fatalf("sent %s: the image went without how closely it was to be looked at", *seen)
	}
}

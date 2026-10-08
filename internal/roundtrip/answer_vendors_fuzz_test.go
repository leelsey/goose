// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package roundtrip

import (
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/ollama"
	"github.com/leelsey/goose/provider/openai"
	"github.com/leelsey/goose/wire/anthropicmsg"
	"github.com/leelsey/goose/wire/ollamaapi"
	"github.com/leelsey/goose/wire/openairesp"
)

// answered is what a client was handed for one backend answer, read the way
// the backend's own decoder reads it: keys in any case, the last spelling
// landing.
type answered struct {
	text  string
	calls []string
	usage map[string]any
}

// sameAnswer holds an answer that crossed the proxy on its own wire to what
// the backend said: the text, the calls and the counts arrive as sent, or the
// diagnostics header says why not.
func sameAnswer(t *testing.T, sent string, got []byte, reported string, read func([]byte, map[string]any) answered, counts ...string) {
	t.Helper()
	if spelledTwice([]byte(sent)) {
		return
	}
	in, ok := foldRead([]byte(sent))
	if !ok {
		return
	}
	out, ok := foldRead(got)
	if !ok {
		t.Fatalf("the client was handed something that is not JSON: %s\n from: %s", got, sent)
	}
	fail := func(what string, want, have any) {
		t.Helper()
		if reported == "" {
			t.Fatalf("%s changed and nothing said so\n backend: %v\n  client: %v\n    from: %s", what, want, have, sent)
		}
	}
	want, have := read([]byte(sent), in), read(got, out)
	if want.text != "" && have.text != want.text {
		fail("text", want.text, have.text)
	}
	// A call whose name was not written readably is not one to compare by it.
	if !slices.Contains(want.calls, "") && !reflect.DeepEqual(want.calls, have.calls) {
		fail("calls", want.calls, have.calls)
	}
	for _, field := range counts {
		// A count below nothing says nothing a client could be handed.
		w, had := want.usage[field].(float64)
		if !had || w <= 0 {
			continue
		}
		if h := have.usage[field]; h != w {
			fail("usage."+field, w, h)
		}
	}
}

// readAnthropic reads a content block by its keys as they are spelled, as
// Anthropic's decoder does, and the rest of the answer as folded.
func readAnthropic(raw []byte, body map[string]any) answered {
	var a answered
	// Each block is read whole and on its own, as the decoder reads it: a
	// list spelled twice replaces the first rather than merging into it.
	var msg struct {
		Content []json.RawMessage `json:"content"`
	}
	_ = json.Unmarshal(raw, &msg)
	for _, block := range msg.Content {
		var b map[string]json.RawMessage
		_ = json.Unmarshal(block, &b)
		var kind, s string
		_ = json.Unmarshal(b["type"], &kind)
		switch kind {
		case "text":
			_ = json.Unmarshal(b["text"], &s)
			a.text += s
		case "tool_use":
			_ = json.Unmarshal(b["name"], &s)
			a.calls = append(a.calls, s)
		}
	}
	a.usage, _ = body["usage"].(map[string]any)
	return a
}

func readOllama(_ []byte, body map[string]any) answered {
	var a answered
	msg, _ := body["message"].(map[string]any)
	a.text, _ = msg["content"].(string)
	list, _ := msg["tool_calls"].([]any)
	for _, entry := range list {
		call, _ := entry.(map[string]any)
		fn, _ := call["function"].(map[string]any)
		name, _ := fn["name"].(string)
		a.calls = append(a.calls, name)
	}
	a.usage = map[string]any{"prompt_eval_count": body["prompt_eval_count"], "eval_count": body["eval_count"]}
	return a
}

func readResponses(_ []byte, body map[string]any) answered {
	var a answered
	items, _ := body["output"].([]any)
	for _, entry := range items {
		item, _ := entry.(map[string]any)
		switch item["type"] {
		case "message":
			content, _ := item["content"].([]any)
			for _, c := range content {
				part, _ := c.(map[string]any)
				// The decoder reads a part typed text as it reads output_text.
				if part["type"] == "output_text" || part["type"] == "text" {
					s, _ := part["text"].(string)
					a.text += s
				}
			}
		case "function_call":
			name, _ := item["name"].(string)
			a.calls = append(a.calls, name)
		}
	}
	a.usage, _ = body["usage"].(map[string]any)
	return a
}

func FuzzAnthropicAnswerSurvivesTheProxy(f *testing.F) {
	for _, seed := range []string{
		`{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}`,
		`{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"thinking","thinking":"why","signature":"s"},{"type":"tool_use","id":"t1","name":"f","input":{"a":1}}],"stop_reason":"tool_use","usage":{"input_tokens":9,"output_tokens":4,"cache_read_input_tokens":7,"cache_creation_input_tokens":2}}`,
		`{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"server_tool_use","id":"s1","name":"web_search","input":{}},{"type":"text","text":"a"}],"stop_reason":"pause_turn"}`,
		`{"type":"error","error":{"type":"overloaded_error","message":"busy"}}`,
		// Read as the decoder reads them: a null is nothing, keys fold as
		// Unicode folds them, and a count below nothing is not compared.
		`{"id":"m","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"a"}],"usage":{"input_tokens":3,"output_tokens":1,"input_tokens":null}}`,
		`{"id":"m","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"a"}],"usage":{"input_tokens":3,"output_tokens":1},"uſage":{"input_tokens":5,"output_tokens":1}}`,
		`{"id":"m","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"a"}],"usage":{"input_tokens":-3,"output_tokens":1}}`,
		`{"id":"m","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"a"}],"usage":{"input_tokens":3,"output_tokens":1,"İnput_tokens":5}}`,
		// A block's keys are read as they are spelled.
		`{"id":"m","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"a","TEXT":"b"}],"usage":{"input_tokens":3,"output_tokens":1}}`,
		`{"id":"m","type":"message","role":"assistant","model":"m","content":[{"type":"tool_use","id":"t1","name":"f","nAme":"g","input":{}}],"stop_reason":"tool_use","usage":{"input_tokens":3,"output_tokens":1}}`,
		`{"id":"m","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"a"}],"uſage":{"input_tokens":5,"output_tokens":1},"usage":{"input_tokens":3,"output_tokens":1}}`,
		`{"id":"m","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"a"}],"content":[{"type":"text"}],"usage":{"input_tokens":3,"output_tokens":1}}`,
	} {
		f.Add(seed)
	}
	front, answer := vendorProxy(f, func(url string) (llm.Provider, error) {
		return anthropic.New(anthropic.Options{ID: "up", BaseURL: url, APIKey: "k"})
	}, anthropicmsg.New(anthropicmsg.Options{}))
	f.Fuzz(func(t *testing.T, reply string) {
		if !json.Valid([]byte(reply)) {
			return
		}
		answer(reply)
		status, got, diags := askRaw(t, front.Client(), front.URL+"/v1/messages",
			`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`)
		if status != http.StatusOK {
			return
		}
		sameAnswer(t, reply, got, diags, readAnthropic,
			"input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
	})
}

func FuzzOllamaAnswerSurvivesTheProxy(f *testing.F) {
	for _, seed := range []string{
		`{"model":"m","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"hello"},"done":true,"done_reason":"stop","prompt_eval_count":3,"eval_count":2}`,
		`{"model":"m","message":{"role":"assistant","content":"","thinking":"why","tool_calls":[{"function":{"name":"f","arguments":{"a":1}}}]},"done":true}`,
		`{"error":"model \"m\" not found, try pulling it first"}`,
		`{"model":"m","message":{"role":"assistant","content":"hi"},"done":true,"prompt_eval_count":3,"eval_count":2,"eval_count":null}`,
	} {
		f.Add(seed)
	}
	front, answer := vendorProxy(f, func(url string) (llm.Provider, error) {
		return ollama.New(ollama.Options{ID: "up", BaseURL: url})
	}, ollamaapi.NewChat(ollamaapi.Options{}))
	f.Fuzz(func(t *testing.T, reply string) {
		if !json.Valid([]byte(reply)) {
			return
		}
		answer(reply)
		status, got, diags := askRaw(t, front.Client(), front.URL+"/api/chat",
			`{"model":"m","stream":false,"messages":[{"role":"user","content":"hi"}]}`)
		if status != http.StatusOK {
			return
		}
		sameAnswer(t, reply, got, diags, readOllama, "prompt_eval_count", "eval_count")
	})
}

func FuzzResponsesAnswerSurvivesTheProxy(f *testing.F) {
	for _, seed := range []string{
		`{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hello"}]}],"usage":{"input_tokens":3,"output_tokens":2}}`,
		`{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"why"}]},{"type":"function_call","id":"fc_1","call_id":"c1","name":"f","arguments":"{\"a\":1}"}],"usage":{"input_tokens":9,"output_tokens":4,"input_tokens_details":{"cached_tokens":7}}}`,
		`{"id":"resp_1","object":"response","model":"m","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}`,
		`{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"function_call","id":"fc_1","call_id":"c1","name":"f","name":null,"arguments":"{}"}],"usage":{"input_tokens":3,"output_tokens":2,"input_tokens":null}}`,
		`{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a","tExt":"b"}]}],"uſage":{"input_tokens":5,"output_tokens":1},"usage":{"input_tokens":3,"output_tokens":1}}`,
		`{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a"},{"type":"text","text":"b"}]}],"usage":{"input_tokens":3,"output_tokens":1}}`,
	} {
		f.Add(seed)
	}
	front, answer := vendorProxy(f, func(url string) (llm.Provider, error) {
		return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
	}, openairesp.New(openairesp.Options{}))
	f.Fuzz(func(t *testing.T, reply string) {
		if !json.Valid([]byte(reply)) {
			return
		}
		answer(reply)
		status, got, diags := askRaw(t, front.Client(), front.URL+"/v1/responses", `{"model":"m","input":"hi"}`)
		if status != http.StatusOK {
			return
		}
		sameAnswer(t, reply, got, diags, readResponses, "input_tokens", "output_tokens")
	})
}

func askRaw(t *testing.T, client *http.Client, url, body string) (int, []byte, string) {
	t.Helper()
	resp, err := client.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, out, resp.Header.Get(httpx.DiagnosticsHeader)
}

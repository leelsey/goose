// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package geminiapi

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/leelsey/goose/internal/race"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire"
)

// A request written with the proto names Gemini's own documentation uses is
// read as the same request written with the JSON ones, and what a client wrote
// inside its own values keeps the names it gave them.
func TestARequestSpelledWithProtoNamesIsReadAsItsJSONSpelling(t *testing.T) {
	snake := `{"system_instruction":{"parts":[{"text":"be brief"}]},
		"contents":[{"role":"user","parts":[{"inline_data":{"mime_type":"image/png","data":"iVBORw0KGgo="}},{"file_data":{"mime_type":"application/pdf","file_uri":"https://example.com/a.pdf"}},{"text":"hi"}]},
			{"role":"model","parts":[{"function_call":{"name":"f","args":{"user_id":1}}}]},
			{"role":"user","parts":[{"function_response":{"name":"f","response":{"some_key":"v"}}}]}],
		"tools":[{"function_declarations":[{"name":"f","parameters":{"type":"OBJECT","properties":{"user_id":{"type":"STRING","max_length":5}}}}]}],
		"tool_config":{"function_calling_config":{"mode":"ANY","allowed_function_names":["f"]}},
		"generation_config":{"max_output_tokens":7,"stop_sequences":["x"],"top_p":0.5}}`
	r, _, diags, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(snake)})
	if err != nil {
		t.Fatal(err)
	}
	if diags.Has(llm.DropUnknownBlock) || diags.Has(llm.DropExtraField) || diags.Has(llm.DropToolDefinition) {
		t.Fatalf("diagnostics = %v: a field spelled as Gemini reads it was not read", diags.Codes())
	}
	if llm.TextOf(r.System) != "be brief" || r.MaxOutputTokens == nil || *r.MaxOutputTokens != 7 || len(r.Stop) != 1 || r.TopP == nil {
		t.Fatalf("request = %+v: the system instruction or the generation config was not read", r)
	}
	if r.ToolChoice == nil || r.ToolChoice.Mode != llm.ToolSpecific || r.ToolChoice.Name != "f" {
		t.Fatalf("tool choice = %+v", r.ToolChoice)
	}
	if len(r.Tools) != 1 || !strings.Contains(string(r.Tools[0].Schema), `"user_id"`) || !strings.Contains(string(r.Tools[0].Schema), `"maxLength"`) {
		t.Fatalf("tools = %+v: a property's name was respelt, or a schema's field was not", r.Tools)
	}
	parts := r.Messages[0].Content
	if _, ok := parts[0].(*llm.Image); !ok {
		t.Fatalf("part = %T: the inline image was not read", parts[0])
	}
	if f, ok := parts[1].(*llm.File); !ok || f.URL != "https://example.com/a.pdf" {
		t.Fatalf("part = %#v: the file was not read", parts[1])
	}
	call, ok := r.Messages[1].Content[0].(*llm.ToolUse)
	if !ok || !json.Valid(call.Args) || !strings.Contains(string(call.Args), `"user_id"`) {
		t.Fatalf("call = %#v: the arguments a client wrote were respelt", r.Messages[1].Content[0])
	}
	result, ok := r.Messages[2].Content[0].(*llm.ToolResult)
	if !ok || !strings.Contains(llm.TextOf(result.Content), "some_key") {
		t.Fatalf("result = %#v: the response a client wrote was respelt", r.Messages[2].Content[0])
	}
}

// A field written both ways is read by the later spelling, as one written
// twice is; a body with nothing to respell is left as it came.
func TestAFieldSpelledBothWaysIsReadByTheLater(t *testing.T) {
	body := `{"generationConfig":{"maxOutputTokens":3},"generation_config":{"max_output_tokens":9},"contents":[{"parts":[{"text":"a_b"}]}]}`
	r, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)})
	if err != nil || r.MaxOutputTokens == nil || *r.MaxOutputTokens != 9 {
		t.Fatalf("request = %+v (%v): the later spelling was not the one read", r, err)
	}
	plain := []byte(`{"contents":[{"parts":[{"text":"no underscore"}]}]}`)
	if out, changed := jsonNames(plain); changed || &out[0] != &plain[0] {
		t.Fatalf("respelt %s: a body with nothing to respell was copied", out)
	}
}

// A name spelled with an escaped underscore is a proto name as well, and what
// is respelt keeps everything else as it was written, spacing and escapes.
func TestARespeltBodyKeepsWhatItDoesNotRespell(t *testing.T) {
	body := []byte(`{"contents":[{"parts":[{"inline\u005fdata":{"mime_type":"image/png","data":"iVBORw0KGgo="}},` +
		`{"function_call":{"name":"f","args":{ "user_id" : "a\u00e9b" }}}]}]}`)
	out, changed := jsonNames(body)
	want := `{"contents":[{"parts":[{"inlineData":{"mimeType":"image/png","data":"iVBORw0KGgo="}},` +
		`{"functionCall":{"name":"f","args":{ "user_id" : "a\u00e9b" }}}]}]}`
	if !changed || string(out) != want {
		t.Fatalf("respelt %s", out)
	}
	escaped := []byte(`{"contents":[{"parts":[{"inline\u005fdata":{"mime\u005ftype":"image/png","data":"x"}}]}]}`)
	if out, _ := jsonNames(escaped); string(out) != `{"contents":[{"parts":[{"inlineData":{"mimeType":"image/png","data":"x"}}]}]}` {
		t.Fatalf("respelt %s: names spelled only with escaped underscores were left", out)
	}
	for _, body := range []string{
		`{"contents":[{"parts":[{"text":"hi"}]}],"generation_config":{}} trailing`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"generation_config":{}}{}`,
	} {
		if _, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)}); err == nil {
			t.Fatalf("%s: a body with more than one value was read as a request", body)
		}
	}
	if out, changed := jsonNames([]byte(`{"contents":[{"parts":[{"text":"a_b"}]}`)); changed || string(out) != `{"contents":[{"parts":[{"text":"a_b"}]}` {
		t.Fatalf("respelt %s: a body that is not JSON was changed", out)
	}
}

// A body nested as deep as the decoder reads one is respelt in time its size
// takes, not its size again for every level.
func TestADeepBodyIsRespeltInTimeItsSizeTakes(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	const depth = 9000
	schema := strings.Repeat(`{"items":`, depth) + `{"type":"STRING"}` + strings.Repeat(`}`, depth)
	body := []byte(`{"contents":[{"parts":[{"text":"snake_case"}]}],"tools":[{"function_declarations":[{"name":"f","parameters":` + schema + `}]}]}`)
	start := time.Now()
	out, changed := jsonNames(body)
	if took := time.Since(start); took > time.Second || !changed || !json.Valid(out) {
		t.Fatalf("took %v: each level read the levels below it again", took)
	}
	var keys strings.Builder
	keys.WriteString(`{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{`)
	for i := range 40000 {
		fmt.Fprintf(&keys, `"a_%d":0,`, i)
	}
	keys.WriteString(`"top_k":1}}`)
	start = time.Now()
	if out, changed := jsonNames([]byte(keys.String())); time.Since(start) > time.Second || !changed || !json.Valid(out) {
		t.Fatalf("took %v: each name read every other name in its object", time.Since(start))
	}
}

// A name far longer than any field goose knows is left as written, and the
// request a count carries whole is written back unescaped: neither grows a
// body of angle brackets six times over.
func TestABodyOfAngleBracketsIsNotGrown(t *testing.T) {
	brackets := strings.Repeat("<", 1<<20)
	body := []byte(`{"contents":[{"parts":[{"text":"hi"}],"a_` + brackets + `":1}],"generation_config":{}}`)
	if out, _ := jsonNames(body); len(out) > len(body) {
		t.Fatalf("respelt %d bytes into %d", len(body), len(out))
	}
	counted := []byte(`{"generateContentRequest":{"model":"models/m","contents":[{"parts":[{"text":"` + brackets + `"}]}]}}`)
	out, ok := wrappedRequest(counted)
	if !ok || len(out) > len(counted) || strings.Contains(string(out), `\u003c`) || strings.Contains(string(out), `"model"`) {
		t.Fatalf("unwrapped %d bytes into %d (ok = %v)", len(counted), len(out), ok)
	}
}

// Names and tools carried as written are not escaped for HTML on the way: a
// body of many short names of angle brackets does not grow six times over.
func TestRespeltNamesAndCarriedToolsAreNotEscaped(t *testing.T) {
	var keys strings.Builder
	keys.WriteString(`{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{`)
	for i := range 2000 {
		fmt.Fprintf(&keys, `"a_%d%s":0,`, i, strings.Repeat("<", 100))
	}
	keys.WriteString(`"top_k":1}}`)
	body := []byte(keys.String())
	if out, _ := jsonNames(body); len(out) > len(body) {
		t.Fatalf("respelt %d bytes into %d", len(body), len(out))
	}
	r, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(
		`{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"googleSearch":{"q":"` + strings.Repeat("<", 1000) + `"}}]}`)})
	if err != nil || strings.Contains(string(r.Extra["tools"]), `\u003c`) {
		t.Fatalf("carried %s (%v)", r.Extra["tools"], err)
	}
}

// An empty text, as a stream's last chunk may carry beside its finish, says
// nothing, and is not carried as a part goose does not know.
func TestAnEmptyTextSaysNothing(t *testing.T) {
	parts, diags, err := DecodeParts([]json.RawMessage{json.RawMessage(`{"text":""}`)})
	if err != nil || len(parts) != 0 || len(diags) != 0 {
		t.Fatalf("parts = %+v, diagnostics = %v (%v)", parts, diags.Codes(), err)
	}
}

// A call narrowed to the functions a request declares is read in time the
// functions take, not their number again for each.
func TestANarrowingOfManyFunctionsIsReadInTimeTheyTake(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	var decls, names strings.Builder
	for i := range 100000 {
		if i > 0 {
			decls.WriteString(",")
			names.WriteString(",")
		}
		fmt.Fprintf(&decls, `{"name":"f%d"}`, i)
		fmt.Fprintf(&names, `"f%d"`, i)
	}
	body := `{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[` + decls.String() + `]}],` +
		`"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":[` + names.String() + `]}}}`
	start := time.Now()
	if _, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)}); err != nil || time.Since(start) > time.Second {
		t.Fatalf("took %v (%v): each function was looked for among every name", time.Since(start), err)
	}
}

// Many calls of one name, and their results, are paired in time they take,
// not their number again for each, whether a result names its call or not:
// twice as many take about twice as long.
func TestManyCallsOfOneNameArePairedInTimeTheyTake(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	decode := func(n int, result string) time.Duration {
		var calls, results strings.Builder
		for i := range n {
			if i > 0 {
				calls.WriteString(",")
				results.WriteString(",")
			}
			calls.WriteString(`{"functionCall":{"name":"f"}}`)
			results.WriteString(result)
		}
		body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]},{"role":"model","parts":[` + calls.String() +
			`]},{"role":"user","parts":[` + results.String() + `]}]}`
		start := time.Now()
		if _, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)}); err != nil {
			t.Fatal(err)
		}
		return time.Since(start)
	}
	for _, result := range []string{`{"functionResponse":{"name":"f"}}`, `{"functionResponse":{"name":"f","id":"x"}}`} {
		decode(1000, result)
		if once, twice := decode(40000, result), decode(80000, result); twice > 3*once+time.Second {
			t.Fatalf("%s: twice the calls took %v against %v: each result read every call", result, twice, once)
		}
	}
}

// A result past every call of its name answers none of them, rather than one
// already answered.
func TestAResultPastEveryCallOfItsNameAnswersNone(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]},{"role":"model","parts":[{"functionCall":{"name":"a"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"a"}},{"functionResponse":{"name":"a"}}]}]}`
	req, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)})
	if err != nil {
		t.Fatal(err)
	}
	call := req.Messages[1].Content[0].(*llm.ToolUse)
	first := req.Messages[2].Content[0].(*llm.ToolResult)
	second := req.Messages[2].Content[1].(*llm.ToolResult)
	if first.ID != call.ID || second.ID == call.ID {
		t.Fatalf("call %q, results %q and %q: a result past every call answered one already answered", call.ID, first.ID, second.ID)
	}
}

// A result naming no call answers the call of its name in the turn it
// follows, not one an earlier turn left unanswered.
func TestAResultNamingNoCallAnswersTheTurnItFollows(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]},{"role":"model","parts":[{"functionCall":{"id":"abc","name":"f"}}]},` +
		`{"role":"user","parts":[{"text":"never mind"}]},{"role":"model","parts":[{"functionCall":{"id":"def","name":"f"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"f"}}]}]}`
	req, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)})
	if err != nil {
		t.Fatal(err)
	}
	if id := req.Messages[4].Content[0].(*llm.ToolResult).ID; id != "def" {
		t.Fatalf("answered %q, not the call it follows", id)
	}
}

// A model turn written as several contents in a row is one turn: its calls
// are answered in the order they were made.
func TestAModelTurnSpreadOverContentsIsOneTurn(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]},{"role":"model","parts":[{"functionCall":{"name":"w"}}]},` +
		`{"role":"model","parts":[{"functionCall":{"name":"w"}}]},{"role":"model","parts":[{"functionCall":{"name":"w"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"w"}},{"functionResponse":{"name":"w"}},{"functionResponse":{"name":"w"}}]}]}`
	req, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 3 {
		call := req.Messages[1+i].Content[0].(*llm.ToolUse)
		if result := req.Messages[4].Content[i].(*llm.ToolResult); result.ID != call.ID {
			t.Fatalf("result %d answered %q, not the call %q made in its place", i, result.ID, call.ID)
		}
	}
}

// A result past every call of its name is given an id no call has, even
// where an earlier turn left a call unanswered.
func TestAResultPastEveryCallHasAnIDNoCallHas(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]},{"role":"model","parts":[{"functionCall":{"name":"f"}},{"functionCall":{"name":"f"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"f"}}]},{"role":"model","parts":[{"functionCall":{"name":"f"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"f"}},{"functionResponse":{"name":"f"}}]}]}`
	req, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)})
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, m := range req.Messages {
		for _, p := range m.Content {
			if r, ok := p.(*llm.ToolResult); ok {
				if seen[r.ID] {
					t.Fatalf("two results answer %q", r.ID)
				}
				seen[r.ID] = true
			}
		}
	}
	if last := req.Messages[4].Content[1].(*llm.ToolResult).ID; last == req.Messages[3].Content[0].(*llm.ToolUse).ID {
		t.Fatal("a result past every call answered the call already answered")
	}
}

// A result naming no call answers none where the latest turn made no call of
// its name, rather than one an earlier turn left unanswered.
func TestAResultAnswersNoCallOfAnEarlierTurn(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]},` +
		`{"role":"model","parts":[{"functionCall":{"id":"a1","name":"f"}},{"functionCall":{"id":"a2","name":"f"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"f"}}]},` +
		`{"role":"model","parts":[{"functionCall":{"id":"g1","name":"g"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"g"}},{"functionResponse":{"name":"f"}}]}]}`
	req, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)})
	if err != nil {
		t.Fatal(err)
	}
	if id := req.Messages[4].Content[1].(*llm.ToolResult).ID; id == "a2" {
		t.Fatal("a result answered a call an earlier turn left unanswered")
	}
}

// A result naming no call answers none where the latest turn made no call of
// its name, even where an earlier turn's calls of that name were all answered.
func TestAResultAfterAnEarlierTurnsCallsWereAllAnsweredAnswersNone(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]},` +
		`{"role":"model","parts":[{"functionCall":{"name":"f"}},{"functionCall":{"name":"f"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"f"}},{"functionResponse":{"name":"f"}}]},` +
		`{"role":"model","parts":[{"functionCall":{"name":"g"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"g"}},{"functionResponse":{"name":"f"}}]}]}`
	req, _, _, err := New(Options{}).Decode(&wire.Inbound{Path: "/v1beta/models/g:generateContent", Body: []byte(body)})
	if err != nil {
		t.Fatal(err)
	}
	late := req.Messages[4].Content[1].(*llm.ToolResult).ID
	for _, p := range req.Messages[1].Content {
		if p.(*llm.ToolUse).ID == late {
			t.Fatalf("a result answered %q, a call an earlier turn had answered already", late)
		}
	}
}

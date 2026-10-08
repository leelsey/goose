// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package geminiapi

import (
	"encoding/json"
	"strings"
	"testing"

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

// A field written both ways is read by its JSON spelling, and the other is not
// respelt onto it; a body with nothing to respell is left as it came.
func TestAFieldSpelledBothWaysIsNotRespeltOntoTheOther(t *testing.T) {
	body := []byte(`{"generationConfig":{"maxOutputTokens":3},"generation_config":{"max_output_tokens":9},"contents":[{"parts":[{"text":"a_b"}]}]}`)
	if out, changed := jsonNames(body); changed || string(out) != string(body) {
		t.Fatalf("respelt %s: the second spelling was put in place of the first", out)
	}
	plain := []byte(`{"contents":[{"parts":[{"text":"no underscore"}]}]}`)
	if out, changed := jsonNames(plain); changed || &out[0] != &plain[0] {
		t.Fatalf("respelt %s: a body with nothing to respell was copied", out)
	}
}

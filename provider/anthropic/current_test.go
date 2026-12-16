// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package anthropic

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/anthropicmsg"
)

type sentBody struct {
	Thinking     map[string]any  `json:"thinking"`
	MaxTokens    int             `json:"max_tokens"`
	OutputConfig map[string]any  `json:"output_config"`
	ToolChoice   map[string]any  `json:"tool_choice"`
	Temperature  *float64        `json:"temperature"`
	TopP         *float64        `json:"top_p"`
	TopK         *int            `json:"top_k"`
	Raw          json.RawMessage `json:"-"`
}

// send serves req to model and returns what reached the backend and what the
// answer said of the way.
func send(t *testing.T, model string, req *llm.Request) (sentBody, llm.Diagnostics) {
	t.Helper()
	p, bodies := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"m","model":"c","content":[],"stop_reason":"end_turn","usage":{}}`))
	})
	a := attempt(req)
	a.Model = model
	resp, err := p.Complete(context.Background(), a)
	if err != nil {
		t.Fatalf("%s: %v", model, err)
	}
	var sent sentBody
	raw := (*bodies)[len(*bodies)-1]
	if err := json.Unmarshal([]byte(raw), &sent); err != nil {
		t.Fatal(err)
	}
	sent.Raw = json.RawMessage(raw)
	return sent, resp.Diagnostics
}

func noted(diags llm.Diagnostics, field string) *llm.Diagnostic {
	for i := range diags {
		if diags[i].Field == field {
			return &diags[i]
		}
	}
	return nil
}

// An effort asked for on another wire reaches a Claude as the level it takes:
// the same where it takes it, and otherwise the nearest below, with the change
// named. A model with no effort setting, and one whose name does not say which
// Claude it is, are sent none.
func TestEffortReachesClaudeAsALevelItTakes(t *testing.T) {
	cases := []struct {
		model string
		asked llm.Effort
		want  string
		note  bool
	}{
		{"claude-opus-4-8", "xhigh", "xhigh", false},
		{"claude-opus-4-8", "minimal", "low", true},
		{"claude-opus-4-6", "xhigh", "high", true},
		{"claude-opus-4-5-20251101", "medium", "medium", false},
		{"claude-haiku-4-5", "high", "", true},
		{"my-deployment", "high", "", true},
		{"claude-opus-4-8", "none", "", false},
		{"claude-opus-5-5", "none", "low", true},
	}
	for _, c := range cases {
		req := hello()
		req.Effort = c.asked
		sent, diags := send(t, c.model, req)
		got, _ := sent.OutputConfig["effort"].(string)
		if got != c.want {
			t.Errorf("%s asked %q: output_config = %v, want effort %q", c.model, c.asked, sent.OutputConfig, c.want)
		}
		if (noted(diags, "reasoning_effort") != nil) != c.note {
			t.Errorf("%s asked %q: diagnostics = %+v: a changed effort is named, and only then", c.model, c.asked, diags)
		}
	}

	// What a caller on this wire put beside it travels with it, and an effort
	// it named itself goes first.
	for _, own := range []string{`{"format":{"type":"json_schema","schema":{}}}`, `{"effort":"low"}`} {
		req := hello()
		req.Effort = "high"
		req.Extra = map[string]json.RawMessage{"output_config": json.RawMessage(own)}
		req.ExtraFrom = anthropicmsg.Name
		sent, _ := send(t, "claude-opus-4-8", req)
		want := map[string]bool{`{"format":{"type":"json_schema","schema":{}}}`: true, `{"effort":"low"}`: false}[own]
		if _, kept := sent.OutputConfig["format"]; kept != want || (want && sent.OutputConfig["effort"] != "high") || (!want && sent.OutputConfig["effort"] != "low") {
			t.Errorf("own %s: output_config = %v", own, sent.OutputConfig)
		}
	}
	req := hello()
	req.Effort = "high"
	req.Extra = map[string]json.RawMessage{"output_config": json.RawMessage(`null`)}
	req.ExtraFrom = anthropicmsg.Name
	if sent, _ := send(t, "claude-opus-4-8", req); sent.OutputConfig["effort"] != "high" {
		t.Errorf("own null: output_config = %v", sent.OutputConfig)
	}
}

// A Claude from 4.7 on refuses any sampling control whole, so none is sent to
// one, and each set aside is named. One before keeps them.
func TestSamplingIsNotSentToAClaudeThatRefusesIt(t *testing.T) {
	req := hello()
	req.Temperature, req.TopP, req.TopK = llm.Ptr(0.2), llm.Ptr(0.9), llm.Ptr(5)
	sent, diags := send(t, "claude-sonnet-5-5", req)
	if sent.Temperature != nil || sent.TopP != nil || sent.TopK != nil {
		t.Fatalf("body = %s: this model refuses a request with any of them", sent.Raw)
	}
	for _, field := range []string{llm.FieldTemperature, llm.FieldTopP, llm.FieldTopK} {
		if noted(diags, field) == nil {
			t.Errorf("diagnostics = %+v: %s went without a word", diags, field)
		}
	}
	sent, _ = send(t, "claude-sonnet-4-6", req)
	if sent.Temperature == nil || *sent.Temperature != 0.2 {
		t.Fatalf("body = %s: a model that takes it is sent it", sent.Raw)
	}
}

// A model that cannot be made to call a tool is sent a choice of auto, and the
// loss is named; it may think beside it. One that can, and thinks unasked,
// keeps the choice and its thinking; one that thinks only when asked keeps the
// choice and gives up the thinking, as before.
func TestAForcedToolChoiceIsSentAsTheModelTakesIt(t *testing.T) {
	cases := []struct {
		model    string
		choice   string
		thinking string
		loss     bool
	}{
		{"claude-opus-5-5", "auto", "adaptive", true},
		{"claude-fable-5-2", "auto", "adaptive", true},
		{"claude-fable-5", "any", "adaptive", false},
		{"claude-opus-4-8", "any", "", false},
	}
	for _, c := range cases {
		req := hello()
		req.Tools = []llm.Tool{{Name: "f"}}
		req.ToolChoice = &llm.ToolChoice{Mode: llm.ToolRequired}
		req.Thinking = &llm.ThinkingConfig{Enabled: true}
		sent, diags := send(t, c.model, req)
		got, _ := sent.Thinking["type"].(string)
		if sent.ToolChoice["type"] != c.choice || got != c.thinking {
			t.Errorf("%s: tool_choice = %v, thinking = %v", c.model, sent.ToolChoice, sent.Thinking)
		}
		d := noted(diags, "tool_choice")
		if (d != nil && d.Severity == llm.SeverityLoss) != c.loss {
			t.Errorf("%s: diagnostics = %+v: a choice not held is named as a loss, and only then", c.model, diags)
		}
	}
}

// A model that hands back no thoughts unless told to is told to where a caller
// on another wire asked for thinking, and left to its default where a caller
// on this wire named the mode, or where the thoughts are to be kept hidden. How
// a caller on this wire asked for them travels as it was named.
func TestThinkingIsHandedBackAsTheCallerAskedForIt(t *testing.T) {
	decode := func(body string) *llm.Request {
		req, _, _, err := anthropicmsg.New(anthropicmsg.Options{}).Decode(&wire.Inbound{Method: "POST", Body: []byte(body)})
		if err != nil {
			t.Fatal(err)
		}
		return req
	}
	foreign := hello()
	foreign.Thinking = &llm.ThinkingConfig{Enabled: true}
	hidden := hello()
	hidden.Thinking = &llm.ThinkingConfig{Enabled: true, Hidden: true}
	cases := []struct {
		name  string
		model string
		req   *llm.Request
		want  string
	}{
		{"another wire", "claude-opus-4-8", foreign, "summarized"},
		{"another wire, to a model that hands them back", "claude-opus-4-6", foreign, ""},
		{"kept hidden", "claude-opus-4-8", hidden, ""},
		{"this wire's mode", "claude-opus-4-8", decode(`{"model":"m","max_tokens":2048,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"}}`), ""},
		{"this wire, named", "claude-opus-4-8", decode(`{"model":"m","max_tokens":2048,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive","display":"summarized"}}`), "summarized"},
		{"this wire, named none", "claude-sonnet-4-6", decode(`{"model":"m","max_tokens":2048,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive","display":"omitted"}}`), "omitted"},
		{"this wire, to a budget", "claude-sonnet-4-6", decode(`{"model":"m","max_tokens":4096,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":2048,"display":"omitted"}}`), "omitted"},
	}
	for _, c := range cases {
		sent, _ := send(t, c.model, c.req)
		got, _ := sent.Thinking["display"].(string)
		if got != c.want {
			t.Errorf("%s: thinking = %v, want display %q", c.name, sent.Thinking, c.want)
		}
	}
}

// A model that thinks unasked is told not to where the caller said so and it
// takes being told, with an effort it then takes; where it does not, its
// thinking goes on and the caller is told. Its thinking is written under the
// output ceiling, so one goose supplied is raised for it.
func TestAModelThatThinksUnaskedIsToldWhatTheCallerSaid(t *testing.T) {
	req := hello()
	req.Thinking = &llm.ThinkingConfig{}
	req.Effort = "xhigh"
	sent, diags := send(t, "claude-opus-5", req)
	if sent.Thinking["type"] != "disabled" || sent.OutputConfig["effort"] != "high" || noted(diags, "reasoning_effort") == nil {
		t.Fatalf("body = %s, diagnostics = %+v: told not to think, this model takes no effort above high", sent.Raw, diags)
	}
	if sent.MaxTokens != defaultMaxTokens {
		t.Fatalf("max_tokens = %d: a model told not to think needs no room for it", sent.MaxTokens)
	}

	sent, diags = send(t, "claude-opus-5-5", req)
	if sent.Thinking != nil || noted(diags, "thinking") == nil || sent.OutputConfig["effort"] != "xhigh" {
		t.Fatalf("body = %s, diagnostics = %+v: this model refuses to be told not to think", sent.Raw, diags)
	}

	sent, _ = send(t, "claude-opus-4-8", req)
	if sent.Thinking != nil {
		t.Fatalf("body = %s: a model that thinks only when asked is not told", sent.Raw)
	}

	sent, _ = send(t, "claude-haiku-5-5", hello())
	if sent.Thinking != nil || sent.MaxTokens != thinkingCeiling {
		t.Fatalf("body = %s: a model that thinks unasked is given room for it", sent.Raw)
	}
	capped := hello()
	capped.MaxOutputTokens = llm.Ptr(1000)
	if sent, _ = send(t, "claude-haiku-5-5", capped); sent.MaxTokens != 1000 {
		t.Fatalf("max_tokens = %d: the caller's own ceiling is kept", sent.MaxTokens)
	}
}

// Reasoning read from an effort alone is asked of a Claude known to think,
// and not of one that cannot, which would refuse the whole request, nor of
// one whose name does not say which Claude it is. Asked for itself, it is sent
// to any of them.
func TestReasoningAnEffortImpliesIsAskedOnlyOfAClaudeThatThinks(t *testing.T) {
	cases := []struct {
		model   string
		implied bool
		on      bool
	}{
		{"claude-opus-4-8", true, true},
		{"claude-3-7-sonnet-20250219", true, true},
		{"claude-3-5-haiku-20241022", true, false},
		{"my-deployment", true, false},
		{"claude-3-5-haiku-20241022", false, true},
	}
	for _, c := range cases {
		req := hello()
		req.Effort = "medium"
		req.Thinking = &llm.ThinkingConfig{Enabled: true, Implied: c.implied}
		sent, diags := send(t, c.model, req)
		if on := sent.Thinking != nil; on != c.on {
			t.Errorf("%s, implied %v: thinking = %v, want on %v", c.model, c.implied, sent.Thinking, c.on)
		}
		if !c.on && noted(diags, "thinking") == nil {
			t.Errorf("%s: diagnostics = %+v: reasoning left unasked goes without a word", c.model, diags)
		}
	}
}

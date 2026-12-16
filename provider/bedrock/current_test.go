// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package bedrock

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/leelsey/goose/llm"
)

type converseBody struct {
	Fields struct {
		Thinking     map[string]any `json:"thinking"`
		OutputConfig map[string]any `json:"output_config"`
	} `json:"additionalModelRequestFields"`
	Inference  map[string]any `json:"inferenceConfig"`
	ToolConfig struct {
		ToolChoice map[string]any `json:"toolChoice"`
	} `json:"toolConfig"`
}

func converse(t *testing.T, model string, req *llm.Request) (converseBody, llm.Diagnostics, string) {
	t.Helper()
	p, bodies, _ := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"output":{"message":{"role":"assistant","content":[{"text":"ok"}]}},"stopReason":"end_turn","usage":{}}`))
	})
	a := attempt(req)
	a.Model = model
	resp, err := p.Complete(context.Background(), a)
	if err != nil {
		t.Fatalf("%s: %v", model, err)
	}
	raw := (*bodies)[len(*bodies)-1]
	var sent converseBody
	if err := json.Unmarshal([]byte(raw), &sent); err != nil {
		t.Fatal(err)
	}
	return sent, resp.Diagnostics, raw
}

func field(diags llm.Diagnostics, name string) *llm.Diagnostic {
	for i := range diags {
		if diags[i].Field == name {
			return &diags[i]
		}
	}
	return nil
}

// Here a Claude made to call a tool must have its thinking off, which one that
// thinks unasked is told, at an effort it takes so; one that cannot be told,
// or cannot be made to call a tool at all, is sent a choice of auto instead,
// and the loss is named.
func TestAForcedChoiceTurnsOffTheThinkingOfAClaudeThatThinksUnasked(t *testing.T) {
	cases := []struct {
		model    string
		choice   string
		thinking string
		effort   string
		loss     bool
	}{
		{"anthropic.claude-sonnet-5", "any", "disabled", "max", false},
		{"anthropic.claude-opus-5", "any", "disabled", "high", false},
		{"anthropic.claude-fable-5", "auto", "adaptive", "max", true},
		{"anthropic.claude-opus-5-5", "auto", "adaptive", "max", true},
		{"anthropic.claude-opus-4-8", "any", "", "max", false},
	}
	for _, c := range cases {
		req := hello()
		req.Tools = []llm.Tool{{Name: "f"}}
		req.ToolChoice = &llm.ToolChoice{Mode: llm.ToolRequired}
		req.Thinking = &llm.ThinkingConfig{Enabled: true}
		req.Effort = "max"
		sent, diags, raw := converse(t, c.model, req)
		choice := firstKey(sent.ToolConfig.ToolChoice)
		thinking, _ := sent.Fields.Thinking["type"].(string)
		if choice != c.choice || thinking != c.thinking || sent.Fields.OutputConfig["effort"] != c.effort {
			t.Errorf("%s: body = %s", c.model, raw)
		}
		d := field(diags, "tool_choice")
		if (d != nil && d.Severity == llm.SeverityLoss) != c.loss {
			t.Errorf("%s: diagnostics = %+v: a choice not held is named as a loss, and only then", c.model, diags)
		}
	}
}

// firstKey is the one key a Converse tool choice is spelt by.
func firstKey(m map[string]any) string {
	for k := range m {
		return k
	}
	return ""
}

// An effort reaches a Claude that takes one beside its thinking; a Claude
// before 4.6 is sent none, and sampling is not sent to one that refuses it.
func TestEffortAndSamplingReachAClaudeAsItTakesThem(t *testing.T) {
	req := hello()
	req.Effort = "xhigh"
	req.Temperature, req.TopP = llm.Ptr(0.3), llm.Ptr(0.8)
	sent, diags, raw := converse(t, "us.anthropic.claude-opus-4-8", req)
	if sent.Fields.OutputConfig["effort"] != "xhigh" || sent.Fields.Thinking != nil {
		t.Fatalf("body = %s", raw)
	}
	if _, ok := sent.Inference["temperature"]; ok || sent.Inference["topP"] != nil {
		t.Fatalf("body = %s: this model refuses any sampling control", raw)
	}
	if field(diags, llm.FieldTemperature) == nil || field(diags, llm.FieldTopP) == nil {
		t.Fatalf("diagnostics = %+v", diags)
	}

	sent, diags, raw = converse(t, "anthropic.claude-opus-4-5-20251101-v1:0", req)
	if sent.Fields.OutputConfig != nil || field(diags, "reasoning_effort") == nil {
		t.Fatalf("body = %s, diagnostics = %+v", raw, diags)
	}
	if sent.Inference["temperature"] != 0.3 {
		t.Fatalf("body = %s: a model that takes it is sent it", raw)
	}
}

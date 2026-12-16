// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"slices"
	"testing"

	"github.com/leelsey/goose/llm"
)

func TestAClaudeIsToldByItsNameWhatItRefuses(t *testing.T) {
	all := efforts
	cases := []struct {
		model string
		want  Claude
	}{
		{"claude-opus-4-7", Claude{Known: true, NoBudget: true, Efforts: all}},
		{"claude-opus-4-8", Claude{Known: true, NoBudget: true, Efforts: all}},
		{"anthropic.claude-opus-4-7", Claude{Known: true, NoBudget: true, Efforts: all}},
		{"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-4-8", Claude{Known: true, NoBudget: true, Efforts: all}},
		{"anthropic/claude-opus-4.7", Claude{Known: true, NoBudget: true, Efforts: all}},
		{"claude-opus-5", Claude{Known: true, NoBudget: true, ThinksUnasked: true, OffCapsEffort: true, Efforts: all}},
		{"claude-opus-5-5-fast", Claude{Known: true, NoBudget: true, ThinksUnasked: true, NoOff: true, NoForcedTool: true, Efforts: all}},
		{"claude-sonnet-5", Claude{Known: true, NoBudget: true, ThinksUnasked: true, Efforts: all}},
		{"anthropic.claude-sonnet-5-5", Claude{Known: true, NoBudget: true, ThinksUnasked: true, NoOff: true, NoForcedTool: true, Efforts: all}},
		{"claude-haiku-5-5", Claude{Known: true, NoBudget: true, ThinksUnasked: true, OffCapsEffort: true, Efforts: all}},
		{"claude-fable-5", Claude{Known: true, NoBudget: true, ThinksUnasked: true, NoOff: true, Efforts: all}},
		{"claude-fable-5-2", Claude{Known: true, NoBudget: true, ThinksUnasked: true, NoOff: true, NoForcedTool: true, Efforts: all}},
		{"claude-mythos-5-1", Claude{Known: true, NoBudget: true, ThinksUnasked: true, NoOff: true, NoForcedTool: true, Efforts: all}},
		{"claude-mythos-preview", Claude{Known: true, NoBudget: true, ThinksUnasked: true, NoOff: true, Efforts: all}},

		{"claude-opus-4-6", Claude{Known: true, Efforts: []string{"low", "medium", "high", "max"}}},
		{"anthropic.claude-opus-4-6-v1", Claude{Known: true, Efforts: []string{"low", "medium", "high", "max"}}},
		{"claude-sonnet-4-6", Claude{Known: true, Efforts: []string{"low", "medium", "high", "max"}}},

		{"claude-opus-4-5-20251101", Claude{Known: true, NoAdaptive: true, Efforts: all[:3]}},
		{"claude-opus-4-5@20251101", Claude{Known: true, NoAdaptive: true, Efforts: all[:3]}},
		{"claude-haiku-4-5", Claude{Known: true, NoAdaptive: true}},
		{"us.anthropic.claude-sonnet-4-5-20250929-v1:0", Claude{Known: true, NoAdaptive: true}},
		{"claude-opus-4-1-20250805", Claude{Known: true, NoAdaptive: true}},
		{"claude-sonnet-4-20250514", Claude{Known: true, NoAdaptive: true}},
		{"claude-3-7-sonnet-20250219", Claude{Known: true, NoAdaptive: true}},

		{"claude-test", Claude{}},
		{"claude-instant-1", Claude{}},
		{"gpt-5", Claude{}},
		{"glm-4.6", Claude{}},
		{"arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123", Claude{}},
		{"", Claude{}},
	}
	for _, c := range cases {
		got := ClaudeOf(c.model)
		if got.Known != c.want.Known || got.NoBudget != c.want.NoBudget || got.NoAdaptive != c.want.NoAdaptive ||
			got.ThinksUnasked != c.want.ThinksUnasked || got.NoOff != c.want.NoOff ||
			got.OffCapsEffort != c.want.OffCapsEffort || got.NoForcedTool != c.want.NoForcedTool ||
			!slices.Equal(got.Efforts, c.want.Efforts) {
			t.Errorf("%q = %+v, want %+v", c.model, got, c.want)
		}
	}
}

func TestAClaudeIsAskedForTheNearestEffortItTakes(t *testing.T) {
	cases := []struct {
		model string
		asked llm.Effort
		off   bool
		want  string
	}{
		{"claude-opus-4-8", "high", false, "high"},
		{"claude-opus-4-8", "xhigh", false, "xhigh"},
		{"claude-opus-4-8", "minimal", false, "low"},
		{"claude-opus-4-8", "none", false, ""},
		{"claude-opus-5-5", "none", false, "low"},
		{"claude-opus-4-6", "xhigh", false, "high"},
		{"claude-opus-4-6", "max", false, "max"},
		{"claude-opus-4-5", "max", false, "high"},
		{"claude-opus-4-5", "medium", false, "medium"},
		{"claude-haiku-4-5", "high", false, ""},
		{"claude-opus-5", "max", true, "high"},
		{"claude-haiku-5-5", "xhigh", true, "high"},
		{"claude-sonnet-5", "max", true, "max"},
		{"claude-opus-4-8", "turbo", false, ""},
		{"claude-opus-4-8", "", false, ""},
		{"my-deployment", "high", false, ""},
	}
	for _, c := range cases {
		if got := ClaudeOf(c.model).Effort(c.asked, c.off); got != c.want {
			t.Errorf("%s asked %q (off %v) = %q, want %q", c.model, c.asked, c.off, got, c.want)
		}
	}
}

// A Claude can be asked to think from 3.7 on, and one whose name does not say
// which it is cannot be told to.
func TestAClaudeIsToldByItsNameWhetherItThinks(t *testing.T) {
	for model, want := range map[string]bool{
		"claude-3-7-sonnet-20250219":              true,
		"claude-sonnet-4-20250514":                true,
		"us.anthropic.claude-opus-4-8":            true,
		"claude-fable-5-2":                        true,
		"claude-3-5-haiku-20241022":               false,
		"anthropic.claude-3-5-sonnet-20241022-v2": false,
		"claude-3-opus-20240229":                  false,
		"my-deployment":                           false,
	} {
		if got := ClaudeOf(model).Thinks; got != want {
			t.Errorf("%q thinks = %v, want %v", model, got, want)
		}
	}
}

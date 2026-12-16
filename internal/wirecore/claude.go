// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"slices"
	"strconv"
	"strings"

	"github.com/leelsey/goose/llm"
)

// Claude is what a Claude refuses of a request, read from its name. A name
// that does not say which Claude it is, as a deployment's or an application
// inference profile's own does not, is not Known and refuses nothing.
type Claude struct {
	Known bool
	// Thinks: it can be asked to think at all, from 3.7 on.
	Thinks bool
	// NoBudget: thinking to a budget is refused whole, from 4.7 on, and so is
	// any sampling control.
	NoBudget bool
	// NoAdaptive: a model left to size its own thinking is refused whole,
	// before 4.6.
	NoAdaptive bool
	// ThinksUnasked: it thinks where it is not told whether to, from Claude 5
	// on. NoOff: it refuses to be told not to. OffCapsEffort: told not to, it
	// refuses an effort above high.
	ThinksUnasked bool
	NoOff         bool
	OffCapsEffort bool
	// NoForcedTool: a choice that makes it call a tool is refused whole.
	NoForcedTool bool
	// Efforts are the effort levels it takes, lowest first; none, it refuses
	// one.
	Efforts []string
}

var efforts = []string{"low", "medium", "high", "xhigh", "max"}

func ClaudeOf(model string) Claude {
	_, name, found := strings.Cut(strings.ToLower(model), "claude-")
	if !found {
		return Claude{}
	}
	parts := strings.FieldsFunc(name, func(r rune) bool { return strings.ContainsRune("-.@:/", r) })
	// The tier leads the name from Claude 4 on, and followed the version before.
	tier := ""
	if len(parts) > 0 && !claudeVersion(parts[0]) {
		tier, parts = parts[0], parts[1:]
	}
	var v [2]int
	n := 0
	for ; n < len(v) && n < len(parts) && claudeVersion(parts[n]); n++ {
		v[n], _ = strconv.Atoi(parts[n])
	}
	at := v[0]*100 + v[1]
	switch tier {
	case "fable", "mythos":
		return Claude{
			Known: true, Thinks: true, NoBudget: true, ThinksUnasked: true, NoOff: true,
			NoForcedTool: at >= 501, Efforts: efforts,
		}
	case "", "opus", "sonnet", "haiku":
		if n == 0 {
			return Claude{}
		}
	default:
		return Claude{}
	}
	c := Claude{Known: true, Thinks: at >= 307, NoBudget: at >= 407, NoAdaptive: at < 406}
	switch {
	case at >= 407:
		c.Efforts = efforts
	case at == 406:
		c.Efforts = []string{"low", "medium", "high", "max"}
	case at == 405 && tier == "opus":
		c.Efforts = efforts[:3]
	}
	if at >= 500 {
		c.ThinksUnasked = true
		switch tier {
		case "opus":
			c.NoOff, c.NoForcedTool = at >= 505, at >= 505
			c.OffCapsEffort = !c.NoOff
		case "sonnet":
			// Claude Sonnet 5.5 turns off only the thinking before it answers,
			// under a mode of its own.
			c.NoOff, c.NoForcedTool = at >= 505, at >= 505
		case "haiku":
			c.OffCapsEffort = true
		}
	}
	return c
}

// A version is a digit or two, where the date after it is eight.
func claudeVersion(s string) bool {
	return s != "" && len(s) <= 2 && strings.Trim(s, "0123456789") == ""
}

// Effort is the level this Claude is asked to take for the one asked: the
// same where it takes it, and otherwise the nearest below that it does, or its
// lowest. Told not to think, a model that then refuses more than high is asked
// for no more. A request not to reason at all asks a model that thinks
// unasked for its least, and any other model for nothing. Empty, none is sent.
func (c Claude) Effort(asked llm.Effort, off bool) string {
	if len(c.Efforts) == 0 || asked == "" {
		return ""
	}
	want := string(asked)
	switch want {
	case "none":
		if !c.ThinksUnasked {
			return ""
		}
		want = "low"
	case "minimal":
		want = "low"
	}
	rank := slices.Index(efforts, want)
	if rank < 0 {
		return ""
	}
	if off && c.OffCapsEffort {
		rank = min(rank, slices.Index(efforts, "high"))
	}
	best := c.Efforts[0]
	for _, l := range c.Efforts {
		if slices.Index(efforts, l) <= rank {
			best = l
		}
	}
	return best
}

// Unforced is the choice a Claude that cannot be made to call a tool is sent
// in place of one that would make it, and the note that says so. thinkingOff
// says the backend makes a model it forces turn its thinking off, which one
// that thinks whatever it is told cannot.
func (c Claude) Unforced(choice *llm.ToolChoice, provider string, thinkingOff bool) (*llm.ToolChoice, llm.Diagnostics) {
	if choice == nil || choice.Mode != llm.ToolRequired && choice.Mode != llm.ToolSpecific {
		return choice, nil
	}
	if !c.NoForcedTool && !(thinkingOff && c.ThinksUnasked && c.NoOff) {
		return choice, nil
	}
	return &llm.ToolChoice{Mode: llm.ToolAuto}, llm.Diagnostics{{
		Code: llm.DropToolDefinition, Class: llm.ClassCapability, Stage: llm.StageRequest,
		Severity: llm.SeverityLoss, Provider: provider, Field: "tool_choice",
		Detail: "this model cannot be made to call a tool here, so the choice was sent as auto and the model may answer without one",
	}}
}

// Asked is the thinking to act on: none where it was read from an effort alone
// and this is not a Claude known to think, since one that cannot refuses to be
// asked, with the note that says so.
func (c Claude) Asked(provider string, th *llm.ThinkingConfig) (*llm.ThinkingConfig, llm.Diagnostics) {
	if th == nil || !th.Enabled || !th.Implied || c.Thinks {
		return th, nil
	}
	return nil, llm.Diagnostics{{
		Code: llm.DropThinking, Class: llm.ClassCapability, Stage: llm.StageRequest,
		Severity: llm.SeverityInfo, Provider: provider, Field: "thinking",
		Detail: "the effort asked for reasoning, and this model is not known to think, so thinking was not switched on",
	}}
}

// Sampling sets aside the sampling controls a Claude refuses whole.
func (c Claude) Sampling(provider string, temperature, topP *float64, topK *int) (*float64, *float64, *int, llm.Diagnostics) {
	if !c.NoBudget {
		return temperature, topP, topK, nil
	}
	var diags llm.Diagnostics
	for _, f := range []struct {
		name string
		set  bool
	}{{llm.FieldTemperature, temperature != nil}, {llm.FieldTopP, topP != nil}, {llm.FieldTopK, topK != nil}} {
		if f.set {
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StageRequest,
				Severity: llm.SeverityInfo, Provider: provider, Field: f.name,
				Detail: "this model refuses any sampling control, so it was not sent",
			})
		}
	}
	return nil, nil, nil, diags
}

// EffortFor is the effort to send for the one asked, and the note on any
// change made to it.
func (c Claude) EffortFor(provider string, asked llm.Effort, off bool) (string, llm.Diagnostics) {
	sent := c.Effort(asked, off)
	detail := ""
	switch {
	case sent == string(asked) || asked == "none" && sent == "":
		return sent, nil
	case !c.Known:
		detail = "which model this is cannot be told from its name, so no effort was sent"
	case len(c.Efforts) == 0:
		detail = "this model has no effort setting, so the one asked for was not sent"
	case sent == "":
		detail = "this model takes no effort of that name, so none was sent"
	default:
		detail = "this model takes no effort of that level here, so the nearest it does was sent"
	}
	return sent, llm.Diagnostics{{
		Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StageRequest,
		Severity: llm.SeverityInfo, Provider: provider, Field: "reasoning_effort",
		Detail: detail,
	}}
}

// Display is how a Claude sizing its own thinking is asked to hand its
// thoughts back: as a caller on Anthropic's wire named it, and otherwise,
// where the model hands back none unless told to and the caller asked for
// thinking without naming that wire's mode, summarised unless they are to be
// kept hidden. Empty, it is left to the model.
func (c Claude) Display(th *llm.ThinkingConfig) string {
	switch {
	case th.Display != "":
		return th.Display
	case c.NoBudget && !th.Adaptive && !th.Hidden:
		return "summarized"
	}
	return ""
}

// Unthought is what a Claude is sent where it was not asked to think: nothing
// where it does not think unasked, or was not told whether to, and where it was
// told not to, the mode that turns its thinking off, which a model that thinks
// whatever it is told is not sent and the caller is told so.
func (c Claude) Unthought(provider string, told bool) (map[string]any, llm.Diagnostics) {
	switch {
	case !told || !c.ThinksUnasked:
		return nil, nil
	case c.NoOff:
		return nil, llm.Diagnostics{{
			Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StageRequest,
			Severity: llm.SeverityInfo, Provider: provider, Field: "thinking",
			Detail: "this model thinks whatever it is told, so its thinking could not be turned off",
		}}
	}
	return map[string]any{"type": "disabled"}, nil
}

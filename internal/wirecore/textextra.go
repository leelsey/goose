// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"

	"github.com/leelsey/goose/llm"
)

// ExtraLost says what an encoder for wire drops of what a vendor wrote beside
// a text: every field of every text that another wire's vendor wrote, since an
// encoder writes back only its own. One diagnostic covers them all.
func ExtraLost(parts []llm.Part, wire string) (llm.Diagnostic, bool) {
	lost := map[string]json.RawMessage{}
	var from []string
	for _, p := range parts {
		t, ok := p.(*llm.Text)
		if !ok || len(t.Extra) == 0 || t.ExtraFrom == wire {
			continue
		}
		for k, raw := range t.Extra {
			lost[k] = raw
		}
		if !slices.Contains(from, t.ExtraFrom) {
			from = append(from, t.ExtraFrom)
		}
	}
	if len(lost) == 0 {
		return llm.Diagnostic{}, false
	}
	return llm.Diagnostic{
		Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageEncode,
		Severity: llm.SeverityLoss, Format: wire, Field: llm.ExtraFields(lost),
		Detail: "what " + strings.Join(from, " and ") + " wrote beside the text, such as its citations, has no field on this wire",
	}, true
}

// RequestExtraLost is ExtraLost said of a request a provider builds, which
// writes back only what wire's vendor wrote beside a text, or nothing where
// wire is empty.
func RequestExtraLost(parts []llm.Part, wire, provider string) (llm.Diagnostic, bool) {
	d, lost := ExtraLost(parts, wire)
	d.Stage, d.Format, d.Provider = llm.StageRequest, "", provider
	return d, lost
}

// GatherExtra adds a delta's fields to what came before: a list grows by the
// list the delta carries, and anything else is replaced by its newer value.
// A field whose value that replaced with a different one is named in replaced,
// since what it held is gone. A list grows in place, without either side being
// read again, so one that grows a delta at a time costs what the deltas do:
// into is an accumulator whose values only GatherExtra put there, compacted,
// so a newer value is weighed against one in what the newer costs, and add is
// left as it was.
func GatherExtra(into, add map[string]json.RawMessage) (gathered map[string]json.RawMessage, replaced []string) {
	if into == nil {
		into = make(map[string]json.RawMessage, len(add))
	}
	for k, raw := range add {
		if prior, ok := into[k]; ok {
			if joined, ok := joinLists(prior, raw); ok {
				into[k] = joined
				continue
			}
			if !sameJSON(prior, raw) {
				replaced = append(replaced, k)
			}
		}
		into[k] = compacted(raw)
	}
	return into, replaced
}

// Replaces names the fields of add whose value GatherExtra would put in place
// of a different one into holds, without gathering anything: a loss an
// encoder weighs before it writes what it lost.
func Replaces(into, add map[string]json.RawMessage) []string {
	var out []string
	for k, raw := range add {
		if prior, ok := into[k]; ok && !lists(prior, raw) && !sameJSON(prior, raw) {
			out = append(out, k)
		}
	}
	return out
}

// Replaced names the fields GatherExtra replaced: texts written as one keep
// one value of a field each wrote beside it.
func Replaced(fields []string, stage llm.Stage) llm.Diagnostic {
	named := make(map[string]json.RawMessage, len(fields))
	for _, f := range fields {
		named[f] = nil
	}
	return llm.Diagnostic{
		Code: llm.DropExtraField, Class: llm.ClassContent, Stage: stage,
		Severity: llm.SeverityLoss, Field: llm.ExtraFields(named),
		Detail: "texts written as one keep one value of a field each wrote beside it, so the others did not travel",
	}
}

// lists says both values are lists, so the one grows by the other.
func lists(prior, more json.RawMessage) bool {
	p, m := bytes.TrimSpace(prior), bytes.TrimSpace(more)
	return len(p) >= 2 && p[0] == '[' && p[len(p)-1] == ']' && len(m) >= 2 && m[0] == '[' && m[len(m)-1] == ']' && json.Valid(m)
}

// sameJSON says more holds the value held does. held is one GatherExtra holds,
// compacted, so more is compacted to be weighed against it, and one shorter
// cannot hold it: held is not read again however often it is weighed.
func sameJSON(held, more json.RawMessage) bool {
	if bytes.Equal(held, more) {
		return true
	}
	return len(more) >= len(held) && bytes.Equal(held, compacted(more))
}

// compacted is a copy of raw without the space between its tokens, or as it
// was where it is not JSON.
func compacted(raw json.RawMessage) json.RawMessage {
	var b bytes.Buffer
	if json.Compact(&b, raw) != nil {
		return append(json.RawMessage(nil), raw...)
	}
	return b.Bytes()
}

// joinLists appends the items of one JSON list to another. prior is one
// GatherExtra holds, so it is valid, compacted and its own to grow.
func joinLists(prior, more json.RawMessage) (json.RawMessage, bool) {
	if !lists(prior, more) {
		return nil, false
	}
	p, m := bytes.TrimSpace(prior), compacted(more)
	items := m[1 : len(m)-1]
	if len(items) == 0 {
		return prior, true
	}
	out := bytes.TrimSpace(p[:len(p)-1])
	if len(out) > 1 {
		out = append(out, ',')
	}
	out = append(out, items...)
	return append(out, ']'), true
}

// carriesNothing says a value is null, or an empty list or object, read
// without copying it: a field a client fills with whitespace costs nothing.
func carriesNothing(raw json.RawMessage) bool {
	t := bytes.TrimSpace(raw)
	switch {
	case len(t) == 0, string(t) == "null":
		return true
	case len(t) >= 2 && (t[0] == '[' && t[len(t)-1] == ']' || t[0] == '{' && t[len(t)-1] == '}'):
		return len(bytes.TrimSpace(t[1:len(t)-1])) == 0
	}
	return false
}

// CarriedFolded is Carried for an object decoded as encoding/json decodes a
// struct, which reads a field in any case as the modelled field it spells: such
// a spelling was read, and carried beside it as well it would be written back
// beside the value it was read as.
func CarriedFolded(obj map[string]json.RawMessage, modelled ...string) map[string]json.RawMessage {
	out := Carried(obj, modelled...)
	for k := range out {
		if slices.ContainsFunc(modelled, func(m string) bool { return foldKey(m) == foldKey(k) }) {
			delete(out, k)
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// Carried is what an object carries beside the fields named as modelled, kept
// as written. A field written as null, or as an empty list or object, carries
// nothing and is left out, so a vendor that always writes one is not said to
// have lost something on every answer.
func Carried(obj map[string]json.RawMessage, modelled ...string) map[string]json.RawMessage {
	var out map[string]json.RawMessage
	for k, raw := range obj {
		if slices.Contains(modelled, k) || carriesNothing(raw) {
			continue
		}
		if out == nil {
			out = map[string]json.RawMessage{}
		}
		out[k] = append(json.RawMessage(nil), raw...)
	}
	return out
}

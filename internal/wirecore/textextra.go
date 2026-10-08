// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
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

// GatherExtra adds a delta's fields to what came before: a list grows by the
// list the delta carries, and anything else is replaced by its newer value.
func GatherExtra(into, add map[string]json.RawMessage) map[string]json.RawMessage {
	if into == nil {
		into = make(map[string]json.RawMessage, len(add))
	}
	for k, raw := range add {
		var was, more []json.RawMessage
		if prior, ok := into[k]; ok && json.Unmarshal(prior, &was) == nil && json.Unmarshal(raw, &more) == nil {
			if joined, err := json.Marshal(append(was, more...)); err == nil {
				into[k] = joined
				continue
			}
		}
		into[k] = append(json.RawMessage(nil), raw...)
	}
	return into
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
		if slices.Contains(modelled, k) {
			continue
		}
		switch strings.Join(strings.Fields(string(raw)), "") {
		case "", "null", "[]", "{}":
			continue
		}
		if out == nil {
			out = map[string]json.RawMessage{}
		}
		out[k] = append(json.RawMessage(nil), raw...)
	}
	return out
}

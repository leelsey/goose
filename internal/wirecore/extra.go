// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"encoding/json"
	"slices"
	"sort"
	"strings"

	"github.com/leelsey/goose/llm"
)

func Extras(body []byte, known map[string]bool, a *llm.Attempt, wires ...string) map[string]json.RawMessage {
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil {
		return nil
	}
	var out map[string]json.RawMessage
	var names []string
	for k, v := range top {
		if knows(known, k) {
			continue
		}
		names = append(names, k)
		if out == nil {
			out = map[string]json.RawMessage{}
		}
		out[k] = v
	}
	if out == nil {
		return nil
	}
	if a == nil || a.Format == "" || slices.Contains(wires, a.Format) {
		return out
	}
	sort.Strings(names)
	a.Note(llm.Diagnostic{
		Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StageResponse,
		Severity: llm.SeverityLoss, Count: len(names), Field: strings.Join(names, ","),
		Detail: "the backend answered with fields this wire does not model, and the client speaks another, so they were not passed on",
	})
	return nil
}

// knows says a key is one of the known fields, in any case: the body is
// decoded as encoding/json decodes a struct, which reads such a spelling as
// the field it spells.
func knows(known map[string]bool, k string) bool {
	if known[k] {
		return true
	}
	for name := range known {
		if foldKey(name) == foldKey(k) {
			return true
		}
	}
	return false
}

func Unmodelled(body []byte, known map[string]bool, field string, a *llm.Attempt) llm.Diagnostics {
	var obj map[string]json.RawMessage
	if json.Unmarshal(body, &obj) != nil {
		return nil
	}
	var names []string
	for k, v := range obj {
		// A field that is null carries nothing, so leaving it behind loses
		// nothing — and OpenAI puts a null logprobs on every choice of every
		// answer that did not ask for them.
		if !knows(known, k) && string(v) != "null" {
			names = append(names, k)
		}
	}
	if len(names) == 0 {
		return nil
	}
	sort.Strings(names)
	d := llm.Diagnostic{
		Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageResponse,
		Severity: llm.SeverityInfo, Count: len(names), Field: field + ":" + strings.Join(names, ","),
		Detail: "the backend answered with fields beside the answer that this model has nowhere to carry",
	}
	if a != nil {
		d.Provider, d.Model = a.Provider, a.Model
	}
	return llm.Diagnostics{d}
}

// Beside says, once a stream, which fields a backend puts beside its answer.
// They are a fact about the backend rather than about any one chunk, and said on
// every chunk they are a copy in the ledger row for every token of the answer.
type Beside struct{ said bool }

func (b *Beside) Note(body []byte, known map[string]bool, field string, a *llm.Attempt) llm.Diagnostics {
	if b.said {
		return nil
	}
	d := Unmodelled(body, known, field, a)
	if len(d) > 0 {
		b.said = true
	}
	return d
}

// Uncounted says which of the caller's own fields a counting endpoint was not
// sent, so that a count of a smaller request is not taken for the whole, and
// refuses the count before it is sent where the policy will not take that.
func Uncounted(a *llm.Attempt, provider string, gone []string) error {
	if len(gone) == 0 {
		return nil
	}
	sort.Strings(gone)
	a.Note(llm.Diagnostic{
		Code: llm.DropExtraField, Class: llm.ClassCapability, Stage: llm.StageRequest,
		Severity: llm.SeverityLoss, Provider: provider, Count: len(gone), Field: strings.Join(gone, ","),
		Detail: "the counting endpoint takes none of these fields, so the count is of the request without them",
	})
	return a.Check()
}

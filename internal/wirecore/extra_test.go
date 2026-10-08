// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"encoding/json"
	"runtime"
	"strings"
	"testing"
)

// A field spelled in another case is read as the field it spells, so it is
// neither carried beside it nor said to be left behind.
func TestASpellingTheDecoderReadsIsNotCarriedOrNamed(t *testing.T) {
	body := []byte(`{"Usage":{"input_tokens":1},"uſage":{"input_tokens":2},"other":1}`)
	known := map[string]bool{"usage": true}
	if extra := Extras(body, known, nil); len(extra) != 1 || extra["other"] == nil {
		t.Errorf("extras = %v: only the field nothing reads is carried", extra)
	}
	if d := Unmodelled(body, known, "top", nil); len(d) != 1 || d[0].Field != "top:other" {
		t.Errorf("unmodelled = %+v: only the field nothing reads is named", d)
	}
	obj := map[string]json.RawMessage{"Tool_Calls": json.RawMessage(`[1]`), "tool_callſ": json.RawMessage(`[2]`), "x": json.RawMessage(`1`)}
	if extra := CarriedFolded(obj, "tool_calls"); len(extra) != 1 || extra["x"] == nil {
		t.Errorf("carried = %v: only the field nothing reads is carried", extra)
	}
	if extra := Carried(obj, "tool_calls"); len(extra) != 3 {
		t.Errorf("carried = %v: an object read by its exact keys carries every other spelling", extra)
	}
}

// A field a client fills with whitespace is read without copying it.
func TestAnEmptyValueIsToldWithoutCopyingIt(t *testing.T) {
	filler := json.RawMessage(`"` + strings.Repeat("a ", 1<<20) + `"`)
	obj := map[string]json.RawMessage{"x": filler, "e": json.RawMessage(" [ \n ] "), "n": json.RawMessage("null")}
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	extra := Carried(obj)
	runtime.ReadMemStats(&after)
	// The one value carried is copied once; nothing else need be.
	if grew := after.TotalAlloc - before.TotalAlloc; len(extra) != 1 || grew > 2*uint64(len(filler)) {
		t.Fatalf("carried %d, allocating %d bytes for %d: telling an empty value copied the others", len(extra), grew, len(filler))
	}
}

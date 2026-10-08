// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"encoding/json"
	"slices"
	"testing"
	"time"

	"github.com/leelsey/goose/internal/race"
)

func TestGatheredListsGrowAndOtherFieldsAreReplaced(t *testing.T) {
	delta := map[string]json.RawMessage{"annotations": json.RawMessage(` [ {"a":2} ] `), "id": json.RawMessage(`"b"`)}
	into, _ := GatherExtra(nil, map[string]json.RawMessage{"annotations": json.RawMessage(`[{"a":1}]`), "id": json.RawMessage(`"a"`)})
	into, replaced := GatherExtra(into, delta)
	if !slices.Equal(replaced, []string{"id"}) {
		t.Fatalf("replaced = %q: the id's first value went without a word", replaced)
	}
	into, _ = GatherExtra(into, map[string]json.RawMessage{"annotations": json.RawMessage(`[]`)})
	into, _ = GatherExtra(into, map[string]json.RawMessage{"annotations": json.RawMessage(`[{"a":3}]`)})
	var got []map[string]int
	if err := json.Unmarshal(into["annotations"], &got); err != nil || len(got) != 3 || got[2]["a"] != 3 || string(into["id"]) != `"b"` {
		t.Fatalf("gathered = %s, %s (%v)", into["annotations"], into["id"], err)
	}
	if string(delta["annotations"]) != ` [ {"a":2} ] ` {
		t.Fatalf("delta = %s: what was added was changed", delta["annotations"])
	}
	if _, replaced := GatherExtra(into, map[string]json.RawMessage{"id": json.RawMessage(` "b" `)}); len(replaced) > 0 {
		t.Fatalf("replaced = %q: a value restated as it was was said to be lost", replaced)
	}
	once, _ := GatherExtra(nil, map[string]json.RawMessage{"l": json.RawMessage(`[]`)})
	empty, _ := GatherExtra(once, map[string]json.RawMessage{"l": json.RawMessage(`[1]`)})
	if string(empty["l"]) != `[1]` {
		t.Fatalf("gathered = %s", empty["l"])
	}
}

// A list a backend grows one item at a time, however long, costs what its
// items do rather than what each of them makes the list so far cost again.
func TestAListGrownAnItemAtATimeCostsWhatItsItemsDo(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	item := map[string]json.RawMessage{"logprobs": json.RawMessage(`[{"token":"a","logprob":-0.1}]`)}
	start := time.Now()
	var into map[string]json.RawMessage
	for range 50000 {
		into, _ = GatherExtra(into, item)
	}
	if took := time.Since(start); took > 2*time.Second {
		t.Fatalf("took %v: each item read the list again", took)
	}
	var got []json.RawMessage
	if err := json.Unmarshal(into["logprobs"], &got); err != nil || len(got) != 50000 {
		t.Fatalf("gathered %d items (%v)", len(got), err)
	}
}

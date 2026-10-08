// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package usage

import (
	"math"
	"testing"

	"github.com/leelsey/goose/llm"
)

func TestAPriceChargesEachTokenOnceAtItsOwnRate(t *testing.T) {
	u := llm.Usage{Prompt: 1000, CacheRead: 200, CacheWrite: 100, CacheWrite5m: 60, CacheWrite1h: 40, Completion: 500, Reported: true}
	got := Price{Input: 3, Output: 15, CacheRead: 0.3, CacheWrite5m: 3.75, CacheWrite1h: 6}.Of(u)
	// 700 fresh at 3, 200 read at 0.3, 60 five-minute writes at 3.75, 40
	// one-hour writes at 6 and 500 out at 15, per million.
	if want := (700*3 + 200*0.3 + 60*3.75 + 40*6 + 500*15) / 1e6; math.Abs(got.Amount-want) > 1e-12 || got.Currency != "USD" {
		t.Fatalf("cost = %+v, want %v USD", got, want)
	}
	guessed := Price{Input: 3, Output: 15, Currency: "EUR"}.Of(u)
	if want := (700*3 + 200*3 + 60*6 + 40*6 + 500*15) / 1e6; math.Abs(guessed.Amount-want) > 1e-12 || guessed.Currency != "EUR" {
		t.Fatalf("cost = %+v, want %v EUR: a read left out is charged as input and a write at twice it", guessed, want)
	}
	if real := (Price{Input: 3, Output: 15, CacheRead: 0.3, CacheWrite5m: 3.75, CacheWrite1h: 6}).Of(u); guessed.Amount < real.Amount {
		t.Fatalf("guessed %v under the real %v: a guess comes in high, never low", guessed.Amount, real.Amount)
	}
	unsplit := Price{Input: 1, CacheWrite5m: 2, CacheWrite1h: 4}.Of(llm.Usage{Prompt: 10, CacheWrite: 10, CacheWrite1h: 3})
	if want := (7*4 + 3*4) / 1e6; math.Abs(unsplit.Amount-want) > 1e-12 {
		t.Fatalf("cost = %+v, want %v: a write whose lifetime was not said is charged at the dearer one", unsplit, want)
	}
	cheaper := Price{Input: 1, CacheWrite5m: 10, CacheWrite1h: 6}.Of(llm.Usage{Prompt: 10, CacheWrite: 10, CacheWrite1h: 10})
	if want := 10 * 6 / 1e6; math.Abs(cheaper.Amount-want) > 1e-12 {
		t.Fatalf("cost = %+v, want %v: a one-hour write is charged at the one-hour price, whichever is dearer", cheaper, want)
	}
	dearFive := Price{Input: 1, CacheWrite5m: 5}.Of(llm.Usage{Prompt: 10, CacheWrite: 10, CacheWrite1h: 10})
	if want := 10 * 5 / 1e6; math.Abs(dearFive.Amount-want) > 1e-12 {
		t.Fatalf("cost = %+v, want %v: a one-hour write with no price of its own is charged at the five-minute price where that is dearer than twice the input", dearFive, want)
	}
	dearerUnsplit := Price{Input: 1, CacheWrite5m: 10, CacheWrite1h: 6}.Of(llm.Usage{Prompt: 10, CacheWrite: 10})
	if want := 10 * 10 / 1e6; math.Abs(dearerUnsplit.Amount-want) > 1e-12 {
		t.Fatalf("cost = %+v, want %v: a write whose lifetime was not said is charged at the dearer price, whichever lifetime that is", dearerUnsplit, want)
	}
	fiveOnly := Price{Input: 3, CacheWrite5m: 3.75}.Of(llm.Usage{Prompt: 10, CacheWrite: 10, CacheWrite1h: 10})
	if want := 10 * 6 / 1e6; math.Abs(fiveOnly.Amount-want) > 1e-12 {
		t.Fatalf("cost = %+v, want %v: a one-hour write with no price of its own is charged at the dearer of the five-minute price and twice the input", fiveOnly, want)
	}
}

func TestThePriceListIsReadTopToBottom(t *testing.T) {
	prices := Prices{
		{Provider: "claude", Models: []string{"claude-sonnet-*"}, Price: Price{Input: 3}},
		{Models: []string{"claude-*"}, Price: Price{Input: 1}},
	}
	u := llm.Usage{Prompt: 1_000_000, Reported: true}
	for _, c := range []struct {
		provider, model string
		want            float64
		priced          bool
	}{
		{"claude", "claude-sonnet-5", 3, true},
		{"bedrock", "claude-sonnet-5", 1, true},
		{"bedrock", "us.anthropic.claude-sonnet-5-v1:0", 1, true},
		{"claude", "gpt-5", 0, false},
	} {
		got := prices.Price(c.provider, c.model, u)
		if (got != nil) != c.priced || got != nil && got.Amount != c.want {
			t.Errorf("%s %s: cost = %+v, want %v", c.provider, c.model, got, c.want)
		}
	}
}

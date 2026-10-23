// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package usage

import (
	"github.com/leelsey/goose/internal/glob"
	"github.com/leelsey/goose/llm"
)

// Price is what a model costs per million tokens of each kind. A cache price
// left at zero is guessed high rather than low, since a price that guesses low
// is a bill that comes in higher than it said: a read at the input price, a
// write at twice it, and a one-hour write at the dearer of the five-minute
// write and twice the input price.
type Price struct {
	Input        float64
	Output       float64
	CacheRead    float64
	CacheWrite5m float64
	CacheWrite1h float64
	Currency     string
}

// Of is what a call measured as u costs. Prompt includes both cache figures
// and Completion includes reasoning, so each token is charged once.
func (p Price) Of(u llm.Usage) llm.Cost {
	or := func(v, fallback float64) float64 {
		if v == 0 {
			return fallback
		}
		return v
	}
	read := or(p.CacheRead, p.Input)
	write5m := or(p.CacheWrite5m, 2*p.Input)
	write1h := or(p.CacheWrite1h, max(write5m, 2*p.Input))

	// A write the backend did not say the lifetime of is charged at the
	// dearer lifetime, for the same reason.
	unsplit := max(u.CacheWrite-u.CacheWrite5m-u.CacheWrite1h, 0)
	fresh := max(u.Prompt-u.CacheRead-u.CacheWrite, 0)
	amount := float64(fresh)*p.Input +
		float64(u.CacheRead)*read +
		float64(u.CacheWrite5m)*write5m +
		float64(u.CacheWrite1h)*write1h +
		float64(unsplit)*max(write5m, write1h) +
		float64(u.Completion)*p.Output
	currency := p.Currency
	if currency == "" {
		currency = "USD"
	}
	return llm.Cost{Amount: amount / 1e6, Currency: currency}
}

// PriceRule prices the models whose names match one of Models, served by the
// provider named, or by any where Provider is empty.
type PriceRule struct {
	Provider string
	Models   []string
	Price    Price
}

// Prices is a price list, read top to bottom: the first rule that matches a
// call prices it.
type Prices []PriceRule

// Price is what a call cost, or nil where no rule names it. Its signature is
// the one goose.WithPricing takes.
func (ps Prices) Price(provider, model string, u llm.Usage) *llm.Cost {
	for _, r := range ps {
		if r.Provider != "" && r.Provider != provider {
			continue
		}
		for _, pattern := range r.Models {
			if glob.Match(pattern, model) {
				c := r.Price.Of(u)
				return &c
			}
		}
	}
	return nil
}

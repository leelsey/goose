// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpx

import (
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestRequestLatencyIsAHistogram(t *testing.T) {
	m := NewMetrics()
	for _, took := range []float64{0.05, 0.3, 4, 700} {
		m.request("openai", 200, secondsOf(took))
	}
	rec := httptest.NewRecorder()
	m.Handler().ServeHTTP(rec, httptest.NewRequest("GET", "/metrics", nil))
	body := rec.Body.String()
	for _, want := range []string{
		"# TYPE goose_request_duration_seconds histogram",
		`goose_request_duration_seconds_bucket{format="openai",le="0.1"} 1`,
		`goose_request_duration_seconds_bucket{format="openai",le="0.5"} 2`,
		`goose_request_duration_seconds_bucket{format="openai",le="5"} 3`,
		`goose_request_duration_seconds_bucket{format="openai",le="600"} 3`,
		`goose_request_duration_seconds_bucket{format="openai",le="+Inf"} 4`,
		`goose_request_duration_seconds_count{format="openai"} 4`,
		`goose_request_duration_seconds_sum{format="openai"} 704.350000`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("metrics do not say %s:\n%s", want, body)
		}
	}
}

func secondsOf(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

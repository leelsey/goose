// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpx

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/usage"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/openaichat"
)

const ask = `{"model":"m","messages":[{"role":"user","content":"hi"}]}`

func bearer(key string) http.Header { return http.Header{"Authorization": []string{"Bearer " + key}} }

func keyed(t *testing.T, o Options) (*httptest.Server, *usage.Memory, *Metrics) {
	t.Helper()
	mem := usage.NewMemory()
	c, err := goose.New(goose.WithProvider(&stub{}), goose.WithUsage(mem))
	if err != nil {
		t.Fatal(err)
	}
	o.Codecs = []wire.Codec{openaichat.New(openaichat.Options{})}
	o.Metrics = NewMetrics()
	s, err := New(c, o)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return srv, mem, o.Metrics
}

func TestEachNamedKeyIsItsOwnCaller(t *testing.T) {
	srv, mem, metrics := keyed(t, Options{APIKey: "shared", Keys: []Key{
		{Name: "ci", Secret: "ci-secret"}, {Name: "alice", Secret: "alice-secret"},
	}})
	for key, want := range map[string]int{"shared": 200, "ci-secret": 200, "alice-secret": 200, "nobody's": 401, "ci-secre": 401} {
		resp := post(t, srv, "/v1/chat/completions", ask, bearer(key))
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Fatalf("%q: status = %d, want %d", key, resp.StatusCode, want)
		}
	}
	callers := map[string]bool{}
	for _, r := range mem.Records() {
		callers[r.Caller] = true
	}
	if !callers["ci"] || !callers["alice"] || !callers[""] || len(callers) != 3 {
		t.Fatalf("callers on the ledger = %v: each named key's calls say whose they were", callers)
	}
	rec := httptest.NewRecorder()
	metrics.Handler().ServeHTTP(rec, httptest.NewRequest("GET", "/metrics", nil))
	for _, want := range []string{`goose_caller_requests_total{caller="ci"} 1`, `goose_caller_requests_total{caller="alice"} 1`} {
		if !strings.Contains(rec.Body.String(), want) {
			t.Errorf("metrics do not say %s:\n%s", want, rec.Body)
		}
	}
}

func TestAKeyIsHeldToItsOwnAllowance(t *testing.T) {
	srv, _, _ := keyed(t, Options{MaxPerMinute: 100, Keys: []Key{
		{Name: "tight", Secret: "tight-secret", MaxPerMinute: 1}, {Name: "loose", Secret: "loose-secret"},
	}})
	statuses := func(key string, n int) []int {
		var out []int
		for range n {
			resp := post(t, srv, "/v1/chat/completions", ask, bearer(key))
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			out = append(out, resp.StatusCode)
		}
		return out
	}
	if got := statuses("tight-secret", 2); got[0] != 200 || got[1] != http.StatusTooManyRequests {
		t.Fatalf("tight = %v: a key's own allowance is the one it is held to", got)
	}
	if got := statuses("loose-secret", 3); got[2] != 200 {
		t.Fatalf("loose = %v: one key spending its allowance spends nobody else's", got)
	}
}

func TestNamedKeysEachHaveTheProxysAllowanceToThemselves(t *testing.T) {
	srv, _, _ := keyed(t, Options{MaxPerMinute: 1, Keys: []Key{
		{Name: "a", Secret: "a-secret"}, {Name: "b", Secret: "b-secret"},
	}})
	for key, want := range map[string]int{"a-secret": 200, "b-secret": 200} {
		resp := post(t, srv, "/v1/chat/completions", ask, bearer(key))
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Fatalf("%s: status = %d: a named key is a principal of its own", key, resp.StatusCode)
		}
	}
	resp := post(t, srv, "/v1/chat/completions", ask, bearer("a-secret"))
	resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("status = %d: a's allowance was spent", resp.StatusCode)
	}
}

func TestAClientMayHoldANamedKeyAndItsOwn(t *testing.T) {
	p := &stub{}
	srv := server(t, p, Options{Keys: []Key{{Name: "ci", Secret: "ci-secret"}}})
	resp := post(t, srv, "/v1/messages", `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
		http.Header{"X-Api-Key": []string{"callers-own"}, "Authorization": []string{"Bearer ci-secret"}})
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || p.seen == nil || p.seen.Credential.Key != "callers-own" {
		t.Fatalf("status = %d: the caller's own key is the one that is not the proxy's", resp.StatusCode)
	}
}

func TestKeysThatCannotBeToldApartAreRefused(t *testing.T) {
	c, err := goose.New(goose.WithProvider(&stub{}))
	if err != nil {
		t.Fatal(err)
	}
	codecs := []wire.Codec{openaichat.New(openaichat.Options{})}
	for name, keys := range map[string]struct {
		api  string
		keys []Key
	}{
		"no name":            {"", []Key{{Secret: "x"}}},
		"a name with spaces": {"", []Key{{Name: "a b", Secret: "x"}}},
		"one name twice":     {"", []Key{{Name: "a", Secret: "x"}, {Name: "a", Secret: "y"}}},
		"an empty key":       {"", []Key{{Name: "a"}}},
		"one key twice":      {"", []Key{{Name: "a", Secret: "x"}, {Name: "b", Secret: "x"}}},
		"the shared key":     {"x", []Key{{Name: "a", Secret: "x"}}},
		"a negative limit":   {"", []Key{{Name: "a", Secret: "x", MaxPerMinute: -1}}},
	} {
		if _, err := New(c, Options{Codecs: codecs, APIKey: keys.api, Keys: keys.keys}); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// One tenant of a shared proxy is not told the others' names or spend.
func TestTheMetricsAreTheOperatorsAlone(t *testing.T) {
	srv, _, _ := keyed(t, Options{APIKey: "operator", Keys: []Key{{Name: "alice", Secret: "alice-secret"}}})
	for key, want := range map[string]int{"operator": 200, "alice-secret": 403} {
		req, _ := http.NewRequest("GET", srv.URL+"/metrics", nil)
		req.Header.Set("Authorization", "Bearer "+key)
		resp, err := srv.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Fatalf("%s: status = %d, want %d", key, resp.StatusCode, want)
		}
	}
}

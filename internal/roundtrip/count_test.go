// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package roundtrip

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/google"
	"github.com/leelsey/goose/provider/ollama"
	"github.com/leelsey/goose/route"
	"github.com/leelsey/goose/usage"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/anthropicmsg"
	"github.com/leelsey/goose/wire/geminiapi"
)

// counting is a backend that answers a count and keeps what it was asked.
func counting(t *testing.T, answer string) (*httptest.Server, *string, *string) {
	t.Helper()
	var path, body string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		path, body = r.URL.Path, string(b)
		_, _ = w.Write([]byte(answer))
	}))
	t.Cleanup(srv.Close)
	return srv, &path, &body
}

func TestATokenCountIsAskedOfTheBackendThatWouldAnswer(t *testing.T) {
	claudeUp, claudePath, claudeBody := counting(t, `{"input_tokens":42}`)
	geminiUp, geminiPath, geminiBody := counting(t, `{"totalTokens":17}`)
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: claudeUp.URL, APIKey: "k"})
	gp, _ := google.New(google.Options{ID: "gemini", BaseURL: geminiUp.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, err := goose.New(goose.WithProvider(cp), goose.WithProvider(gp), goose.WithUsage(mem), goose.WithRoutes(
		route.Rule{Name: "claude", Match: route.Model("claude-*"), Chain: []route.Target{{Provider: "claude"}, {Provider: "gemini", Model: "gemini-x"}}},
		route.Rule{Name: "gemini", Match: route.Model("gemini-*"), Chain: []route.Target{{Provider: "gemini"}}},
	))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{}), geminiapi.New(geminiapi.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	count := func(path, body string) (int, string) {
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", path, strings.NewReader(body)))
		return rec.Code, rec.Body.String()
	}

	code, got := count("/v1/messages/count_tokens",
		`{"model":"claude-x","system":"be brief","messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","input_schema":{"type":"object"}}]}`)
	if code != http.StatusOK || strings.TrimSpace(got) != `{"input_tokens":42}` {
		t.Fatalf("anthropic count = %d %s", code, got)
	}
	var sent map[string]json.RawMessage
	_ = json.Unmarshal([]byte(*claudeBody), &sent)
	if *claudePath != "/v1/messages/count_tokens" || sent["system"] == nil || sent["tools"] == nil || sent["max_tokens"] != nil {
		t.Fatalf("claude was asked %s %s: the system and the tools count, and nothing the endpoint refuses goes", *claudePath, *claudeBody)
	}

	// A Gemini client counting a Claude model's request is answered by Claude,
	// in its own wire's shape.
	code, got = count("/v1beta/models/claude-x:countTokens", `{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`)
	if code != http.StatusOK || strings.TrimSpace(got) != `{"totalTokens":42}` {
		t.Fatalf("gemini-wire count of a claude model = %d %s", code, got)
	}

	code, got = count("/v1beta/models/gemini-x:countTokens",
		`{"generateContentRequest":{"model":"models/gemini-x","systemInstruction":{"parts":[{"text":"be brief"}]},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}}`)
	if code != http.StatusOK || strings.TrimSpace(got) != `{"totalTokens":17}` {
		t.Fatalf("gemini count = %d %s", code, got)
	}
	if !strings.HasSuffix(*geminiPath, "/models/gemini-x:countTokens") || !strings.Contains(*geminiBody, `"generateContentRequest"`) ||
		!strings.Contains(*geminiBody, "be brief") {
		t.Fatalf("gemini was asked %s %s: the system instruction counts only inside a whole request", *geminiPath, *geminiBody)
	}
	if rows := mem.Records(); len(rows) != 0 {
		t.Fatalf("rows = %+v: a count is neither billed nor booked", rows)
	}
}

func TestATokenCountNoBackendCanGiveIsRefused(t *testing.T) {
	up, _, _ := counting(t, `{}`)
	op, _ := ollama.New(ollama.Options{ID: "local", BaseURL: up.URL})
	c, _ := goose.New(goose.WithProvider(op))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`)))
	if rec.Code == http.StatusOK || !strings.Contains(rec.Body.String(), "count") {
		t.Fatalf("status = %d %s: a backend that cannot count is not made to look as if it had", rec.Code, rec.Body)
	}
	if _, _, err := c.CountTokens(t.Context(), &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}}); llm.AsError(err).Kind != llm.KindUnsupported {
		t.Fatalf("err = %v", err)
	}
}

// A count is of what reached the backend, so what did not is named beside it,
// as it is beside an answer.
func TestATokenCountSaysWhatDidNotArrive(t *testing.T) {
	up, _, sent := counting(t, `{"input_tokens":42}`)
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(cp))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:countTokens", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"safetySettings":[{"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_NONE"}]}`)))
	if rec.Code != http.StatusOK || strings.Contains(*sent, "safetySettings") {
		t.Fatalf("count = %d %s, sent %s", rec.Code, rec.Body, *sent)
	}
	if d := rec.Header().Get(httpx.DiagnosticsHeader); !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("diagnostics %q: the count was of a smaller request, and nothing said so", d)
	}
}

// countingOrAnswering is a backend that answers a count and a call alike, and
// keeps every path it was asked.
func countingOrAnswering(t *testing.T, count, answer string) (*httptest.Server, *[]string) {
	t.Helper()
	var paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "count_tokens") || strings.HasSuffix(r.URL.Path, ":countTokens") {
			_, _ = w.Write([]byte(count))
			return
		}
		_, _ = w.Write([]byte(answer))
	}))
	t.Cleanup(srv.Close)
	return srv, &paths
}

// A count passes a link over wherever a call would: one a strict caller's
// loss turns away, and one behind an open breaker.
func TestATokenCountPassesOverWhatACallPassesOver(t *testing.T) {
	failed := 0
	failing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		failed++
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"overloaded_error","message":"down"}}`))
	}))
	t.Cleanup(failing.Close)
	claudeUp, _ := countingOrAnswering(t, `{"input_tokens":42}`, claudeAnswer)
	geminiUp, geminiPaths := countingOrAnswering(t, `{"totalTokens":17}`, geminiAnswer)
	chain := func(claude string, opts ...goose.Option) *httpx.Server {
		cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: claude, APIKey: "k"})
		gp, _ := google.New(google.Options{ID: "gemini", BaseURL: geminiUp.URL, APIKey: "k"})
		c, err := goose.New(append(opts, goose.WithProvider(cp), goose.WithProvider(gp), goose.WithRoutes(
			route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "claude"}, {Provider: "gemini"}}},
		))...)
		if err != nil {
			t.Fatal(err)
		}
		s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
		return s
	}
	serve := func(s *httpx.Server, path, body string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", path, strings.NewReader(body)))
		return rec
	}

	// Claude reads plain text only as its text, so one given by address is
	// lost on the way, which a strict caller does not take.
	strict := chain(claudeUp.URL, goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
	addressed := `{"contents":[{"role":"user","parts":[{"fileData":{"mimeType":"text/plain","fileUri":"https://leelsey.com/a.txt"}},{"text":"summarise"}]}]}`
	if rec := serve(strict, "/v1beta/models/m:countTokens", addressed); rec.Code != http.StatusOK || strings.TrimSpace(rec.Body.String()) != `{"totalTokens":17}` {
		t.Fatalf("strict count = %d %s: a call is answered by gemini, so gemini counts", rec.Code, rec.Body)
	}

	broken := chain(failing.URL, goose.WithBreaker(goose.Breaker{Failures: 1}))
	plain := `{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`
	_ = serve(broken, "/v1beta/models/m:generateContent", plain)
	*geminiPaths, failed = nil, 0
	rec := serve(broken, "/v1beta/models/m:countTokens", plain)
	if rec.Code != http.StatusOK || len(*geminiPaths) != 1 || failed != 0 {
		t.Fatalf("count behind an open breaker = %d %s, gemini asked %v, the broken link asked %d times", rec.Code, rec.Body, *geminiPaths, failed)
	}
	if d := rec.Header().Get(httpx.DiagnosticsHeader); !strings.Contains(d, llm.PolicyBreakerOpen) {
		t.Fatalf("diagnostics %q: another backend counted in the first one's place, and nothing said so", d)
	}
}

// A count generates nothing, so it supplies no ceiling for an answer, and the
// caller's thinking is counted as it was asked for rather than fitted under
// one.
func TestATokenCountIsNotFittedToAnAnswer(t *testing.T) {
	up, _, sent := counting(t, `{"input_tokens":42}`)
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(cp))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	for _, body := range []string{
		`{"model":"claude-x","messages":[{"role":"user","content":"hi"}]}`,
		`{"model":"claude-x","thinking":{"type":"enabled","budget_tokens":64000},"messages":[{"role":"user","content":"hi"}]}`,
	} {
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(body)))
		if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || d != "" {
			t.Errorf("count = %d, diagnostics %q: nothing was lost", rec.Code, d)
		}
		if strings.Contains(body, "budget_tokens") && !strings.Contains(*sent, `"budget_tokens":64000`) {
			t.Errorf("sent %s: the budget asked for is the one counted", *sent)
		}
	}
	// A budget as large as a number goes is no ceiling goose supplied either.
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(
		`{"model":"claude-x","thinking":{"type":"enabled","budget_tokens":9223372036854775807},"messages":[{"role":"user","content":"hi"}]}`)))
	if d := rec.Header().Get(httpx.DiagnosticsHeader); strings.Contains(d, llm.CapCeilingSupplied) {
		t.Errorf("diagnostics %q: the ceiling went round past the largest number", d)
	}
}

// A backend that can count some requests and not this one, as Claude reached
// on Vertex cannot, is still the one a call would be answered by, so another
// vendor's tokeniser does not answer for it.
func TestATokenCountIsNotAnsweredForALinkThatCannotCountIt(t *testing.T) {
	claudeUp, claudePath, _ := counting(t, `{"input_tokens":42}`)
	geminiUp, geminiPath, _ := counting(t, `{"totalTokens":17}`)
	cp, _ := anthropic.New(anthropic.Options{ID: "vclaude", BaseURL: claudeUp.URL, APIKey: "k",
		Path: func(*llm.Attempt, bool) string { return "/rawPredict" }})
	gp, _ := google.New(google.Options{ID: "gemini", BaseURL: geminiUp.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(cp), goose.WithProvider(gp), goose.WithRoutes(
		route.Rule{Name: "r", Match: route.Model("claude-*"), Chain: []route.Target{{Provider: "vclaude"}, {Provider: "gemini", Model: "gemini-x"}}},
	))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(`{"model":"claude-x","messages":[{"role":"user","content":"hi"}]}`)))
	if rec.Code == http.StatusOK || *claudePath != "" || *geminiPath != "" {
		t.Fatalf("count = %d %s, claude asked %q, gemini asked %q: no backend that would answer counts", rec.Code, rec.Body, *claudePath, *geminiPath)
	}
}

// A field of the caller's own that the counting endpoint does not take is
// named beside the count, which is of the request without it.
func TestATokenCountSaysWhichOfTheCallersFieldsItLeftOut(t *testing.T) {
	up, _, sent := counting(t, `{"input_tokens":42}`)
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(cp))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(
		`{"model":"claude-x","context_management":{"edits":[]},"messages":[{"role":"user","content":"hi"}]}`)))
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Contains(*sent, "context_management") || !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("count = %d, diagnostics %q, sent %s: the caller's field was left out without a word", rec.Code, d, *sent)
	}

	vup, _, vsent := counting(t, `{"totalTokens":17}`)
	vp, _ := google.New(google.Options{ID: "vertex", BaseURL: vup.URL, APIKey: "k", Prefix: "/v1/projects/p/locations/l/publishers/google"})
	vc, _ := goose.New(goose.WithProvider(vp))
	vs, _ := httpx.New(vc, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec = httptest.NewRecorder()
	vs.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:countTokens", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"cachedContent":"cachedContents/c1"}`)))
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Contains(*vsent, "cachedContent") || !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("vertex count = %d %s, diagnostics %q, sent %s: the caller's field was left out without a word", rec.Code, rec.Body, d, *vsent)
	}
}

// A field the counting endpoint leaves out is a loss known before the count is
// sent, so a caller who denies it has the next link count the request whole
// and the one that would have lost it is not asked.
func TestATokenCountPassesOverALinkThatWouldLeaveOutADeniedField(t *testing.T) {
	vup, vpath, _ := counting(t, `{"totalTokens":11}`)
	gup, _, gsent := counting(t, `{"totalTokens":22}`)
	vp, _ := google.New(google.Options{ID: "vertex", BaseURL: vup.URL, APIKey: "k", Prefix: "/v1/projects/p/locations/l/publishers/google"})
	gp, _ := google.New(google.Options{ID: "gemini", BaseURL: gup.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(vp), goose.WithProvider(gp),
		goose.WithLossPolicy(llm.LossPolicy{Deny: []string{llm.DropExtraField}}),
		goose.WithRoutes(route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "vertex"}, {Provider: "gemini"}}}))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:countTokens", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"cachedContent":"cachedContents/c1"}`)))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "22") || *vpath != "" || !strings.Contains(*gsent, "cachedContent") {
		t.Fatalf("count = %d %s, vertex asked %q: a loss known before sending was sent and refused after", rec.Code, rec.Body, *vpath)
	}

	// Anthropic's counting endpoint leaves out fields of its own the same way.
	cup, cpath, _ := counting(t, `{"input_tokens":42}`)
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: cup.URL, APIKey: "k"})
	cc, _ := goose.New(goose.WithProvider(cp), goose.WithLossPolicy(llm.LossPolicy{Deny: []string{llm.DropExtraField}}))
	cs, _ := httpx.New(cc, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec = httptest.NewRecorder()
	cs.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(
		`{"model":"claude-x","context_management":{"edits":[]},"messages":[{"role":"user","content":"hi"}]}`)))
	if rec.Code == http.StatusOK || *cpath != "" {
		t.Fatalf("count = %d %s, claude asked %q: a loss known before sending was sent and refused after", rec.Code, rec.Body, *cpath)
	}
}

// The link a count is sent to answers alone: its failure is the answer, not a
// reason to ask another vendor's tokeniser, and a request no link can read is
// refused rather than forwarded as one the backend cannot count.
func TestATokenCountIsAnsweredByTheLinkItWasSentTo(t *testing.T) {
	for _, status := range []int{http.StatusTooManyRequests, http.StatusServiceUnavailable, http.StatusRequestTimeout} {
		failing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = w.Write([]byte(`{"type":"error","error":{"type":"api_error","message":"no"}}`))
		}))
		geminiUp, geminiPath, _ := counting(t, `{"totalTokens":17}`)
		cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: failing.URL, APIKey: "k"})
		gp, _ := google.New(google.Options{ID: "gemini", BaseURL: geminiUp.URL, APIKey: "k"})
		c, _ := goose.New(goose.WithProvider(cp), goose.WithProvider(gp), goose.WithRoutes(
			route.Rule{Name: "r", Match: route.Model("claude-*"), Chain: []route.Target{{Provider: "claude"}, {Provider: "gemini", Model: "gemini-x"}}},
		))
		s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(`{"model":"claude-x","messages":[{"role":"user","content":"hi"}]}`)))
		failing.Close()
		if rec.Code == http.StatusOK || *geminiPath != "" {
			t.Errorf("%d: count = %d %s, gemini asked %q: another vendor's tokeniser answered for the one asked", status, rec.Code, rec.Body, *geminiPath)
		}
	}

	up, _, sent := counting(t, `{"input_tokens":99}`)
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(cp))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}, Passthrough: "claude"})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(
		`{"model":"claude-x","messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/heic","data":"AAAA"}}]}]}`)))
	if rec.Code == http.StatusOK || *sent != "" {
		t.Fatalf("count = %d %s, sent %s: a request no link reads was forwarded as one the backend cannot count", rec.Code, rec.Body, *sent)
	}
}

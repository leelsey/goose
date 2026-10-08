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

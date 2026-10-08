// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package google

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/leelsey/goose/llm"
)

func TestVertexCountsTheFieldsAsTheyAre(t *testing.T) {
	var path, body string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		path, body = r.URL.Path, string(b)
		_, _ = w.Write([]byte(`{"totalTokens":9}`))
	}))
	t.Cleanup(srv.Close)
	p, err := New(Options{ID: "v", BaseURL: srv.URL, Prefix: "/v1/projects/p/locations/global/publishers/google", APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	n, err := p.CountTokens(context.Background(), &llm.Attempt{Model: "gemini-x", Recorder: llm.NopRecorder{}, Request: &llm.Request{
		Model: "gemini-x", System: []llm.Part{&llm.Text{Text: "be brief"}},
		Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}},
	}})
	if err != nil || n != 9 {
		t.Fatalf("n = %d, err = %v", n, err)
	}
	if path != "/v1/projects/p/locations/global/publishers/google/models/gemini-x:countTokens" ||
		strings.Contains(body, "generateContentRequest") || !strings.Contains(body, `"systemInstruction"`) {
		t.Fatalf("asked %s %s", path, body)
	}
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package roundtrip

import (
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/google"
	"github.com/leelsey/goose/route"
	"github.com/leelsey/goose/usage"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/geminiapi"
)

// A recording a Gemini client sends inline, on a route whose first link is
// Claude, reaches the Gemini link behind it. Claude reads no recording, and
// sent one it refuses the request with a 400, which would have ended the chain
// where it stood.
func TestARecordingSentInlineReachesTheLinkThatReadsIt(t *testing.T) {
	var claude, gemini atomic.Int32
	claudeUp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		claude.Add(1)
		var body struct {
			Messages []struct {
				Content []struct {
					Type   string `json:"type"`
					Source struct {
						MediaType string `json:"media_type"`
					} `json:"source"`
				} `json:"content"`
			} `json:"messages"`
		}
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &body)
		for _, m := range body.Messages {
			for _, c := range m.Content {
				if c.Type != "text" {
					w.WriteHeader(http.StatusBadRequest)
					_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"media_type"}}`))
					return
				}
			}
		}
		_, _ = w.Write([]byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m",
			"content":[{"type":"text","text":"claude"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	t.Cleanup(claudeUp.Close)
	geminiUp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gemini.Add(1)
		b, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(b), `"audio/wav"`) {
			t.Errorf("gemini was sent %s: the recording went missing", b)
		}
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"gemini"}]},"finishReason":"STOP","index":0}],
			"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`))
	}))
	t.Cleanup(geminiUp.Close)

	cp, err := anthropic.New(anthropic.Options{ID: "claude", BaseURL: claudeUp.URL, APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	gp, err := google.New(google.Options{ID: "gemini", BaseURL: geminiUp.URL, APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	mem := usage.NewMemory()
	c, err := goose.New(goose.WithProvider(cp), goose.WithProvider(gp), goose.WithUsage(mem), goose.WithRoutes(route.Rule{
		Name: "docs", Match: route.Always(),
		Chain: []route.Target{{Provider: "claude", Model: "claude-x"}, {Provider: "gemini", Model: "gemini-x"}},
	}))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	wav := base64.StdEncoding.EncodeToString([]byte("RIFF\x24\x00\x00\x00WAVEfmt "))
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/claude-x:generateContent", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"audio/wav","data":"`+wav+`"}},{"text":"transcribe"}]}]}`)))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "gemini") {
		t.Fatalf("status = %d, body = %s: the link that reads the recording was not reached", rec.Code, rec.Body)
	}
	if claude.Load() != 0 || gemini.Load() != 1 {
		t.Fatalf("claude was sent %d, gemini %d: a link that cannot read it is skipped before anything is sent", claude.Load(), gemini.Load())
	}
	rows := mem.Records()
	if len(rows) != 2 || rows[0].Sent || !llm.Diagnostics(rows[0].Diags).Has(llm.DropFile) {
		t.Fatalf("rows = %+v: the first link's row says why it was passed over, and that it cost nothing", rows)
	}
}

// A PDF crosses from one vendor's wire to another's as the document it is.
func TestADocumentCrossesWiresAsADocument(t *testing.T) {
	var sent string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		_, _ = w.Write([]byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m",
			"content":[{"type":"text","text":"read it"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	t.Cleanup(up.Close)
	cp, err := anthropic.New(anthropic.Options{ID: "claude", BaseURL: up.URL, APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	c, err := goose.New(goose.WithProvider(cp))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	pdf := base64.StdEncoding.EncodeToString([]byte("%PDF-1.4\n1 0 obj<<>>endobj\n%%EOF\n"))
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/claude-x:generateContent", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/pdf","data":"`+pdf+`"}},{"text":"summarise"}]}]}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	if !strings.Contains(sent, `"type":"document"`) || !strings.Contains(sent, `"media_type":"application/pdf"`) || !strings.Contains(sent, pdf) {
		t.Fatalf("claude was sent %s: the PDF did not arrive as a document", sent)
	}
}

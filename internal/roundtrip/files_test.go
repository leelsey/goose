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
	"testing"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/google"
	"github.com/leelsey/goose/provider/ollama"
	"github.com/leelsey/goose/provider/openai"
	"github.com/leelsey/goose/route"
	"github.com/leelsey/goose/usage"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/anthropicmsg"
	"github.com/leelsey/goose/wire/geminiapi"
	"github.com/leelsey/goose/wire/openaichat"
	"github.com/leelsey/goose/wire/openairesp"
)

var pdfBytes = []byte("%PDF-1.4\n1 0 obj<<>>endobj\n%%EOF\n")

// recorder is a backend that keeps the last body it was sent and answers it.
func recorder(t *testing.T, answer string) (*httptest.Server, *string) {
	t.Helper()
	var sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(answer))
	}))
	t.Cleanup(srv.Close)
	return srv, &sent
}

const (
	claudeAnswer = `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"read it"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`
	geminiAnswer = `{"candidates":[{"content":{"role":"model","parts":[{"text":"read it"}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`
	gptAnswer    = `{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"read it"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`
	respAnswer   = `{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"read it"}]}],"usage":{"input_tokens":1,"output_tokens":1}}`
)

func proxyTo(t *testing.T, p llm.Provider, codec wire.Codec, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	c, err := goose.New(goose.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{codec}})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", path, strings.NewReader(body)))
	return rec
}

func TestADocumentCrossesEveryWireThatHasOne(t *testing.T) {
	b64 := base64.StdEncoding.EncodeToString(pdfBytes)
	clients := map[string]struct {
		codec      wire.Codec
		path, body string
	}{
		"anthropic": {anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages",
			`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","title":"Spec","source":{"type":"base64","media_type":"application/pdf","data":"` + b64 + `"}},{"type":"text","text":"summarise"}]}]}`},
		"openai": {openaichat.New(openaichat.Options{}), "/v1/chat/completions",
			`{"model":"m","messages":[{"role":"user","content":[{"type":"file","file":{"filename":"Spec","file_data":"data:application/pdf;base64,` + b64 + `"}},{"type":"text","text":"summarise"}]}]}`},
		"responses": {openairesp.New(openairesp.Options{}), "/v1/responses",
			`{"model":"m","input":[{"role":"user","content":[{"type":"input_file","filename":"Spec","file_data":"data:application/pdf;base64,` + b64 + `"},{"type":"input_text","text":"summarise"}]}]}`},
		"google": {geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent",
			`{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/pdf","data":"` + b64 + `"}},{"text":"summarise"}]}]}`},
	}
	backends := map[string]struct {
		build  func(url string) (llm.Provider, error)
		answer string
		want   []string
	}{
		"anthropic": {func(url string) (llm.Provider, error) {
			return anthropic.New(anthropic.Options{ID: "up", BaseURL: url, APIKey: "k"})
		}, claudeAnswer, []string{`"type":"document"`, `"media_type":"application/pdf"`}},
		"google": {func(url string) (llm.Provider, error) {
			return google.New(google.Options{ID: "up", BaseURL: url, APIKey: "k"})
		}, geminiAnswer, []string{`"inlineData"`, `"mimeType":"application/pdf"`}},
		"openai": {func(url string) (llm.Provider, error) {
			return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", FileTypes: []string{"application/pdf"}})
		}, gptAnswer, []string{`"type":"file"`, `"file_data":"data:application/pdf;base64,`}},
	}
	for cname, client := range clients {
		for bname, backend := range backends {
			up, sent := recorder(t, backend.answer)
			p, err := backend.build(up.URL)
			if err != nil {
				t.Fatal(err)
			}
			rec := proxyTo(t, p, client.codec, client.path, client.body)
			if rec.Code != http.StatusOK {
				t.Fatalf("%s to %s: status = %d: %s", cname, bname, rec.Code, rec.Body)
			}
			for _, want := range append(backend.want, b64) {
				if !strings.Contains(*sent, want) {
					t.Errorf("%s to %s: the backend was not sent %s:\n%s", cname, bname, want, *sent)
				}
			}
		}
	}
}

// What the client's own wire says about a document beyond its bytes reaches a
// backend on that wire: here, that it may be cited.
func TestADocumentKeepsWhatItsOwnWireSaysOfIt(t *testing.T) {
	up, sent := recorder(t, claudeAnswer)
	p, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, p, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages",
		`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","title":"Spec","context":"the 2026 draft","citations":{"enabled":true},"source":{"type":"text","media_type":"text/plain","data":"The grass is green."}},{"type":"text","text":"what colour?"}]}]}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	for _, want := range []string{`"citations":{"enabled":true}`, `"context":"the 2026 draft"`, `"title":"Spec"`, `"source":{"data":"The grass is green.","media_type":"text/plain","type":"text"}`} {
		if !strings.Contains(*sent, want) {
			t.Errorf("the backend was not sent %s:\n%s", want, *sent)
		}
	}
}

func TestAFileNoLinkReadsIsRefusedBeforeItIsSent(t *testing.T) {
	up, sent := recorder(t, gptAnswer)
	p, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, p, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent",
		`{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/pdf","data":"`+base64.StdEncoding.EncodeToString(pdfBytes)+`"}},{"text":"summarise"}]}]}`)
	if rec.Code == http.StatusOK || *sent != "" {
		t.Fatalf("status = %d, sent = %q: a backend that reads no file was handed one", rec.Code, *sent)
	}
	if !strings.Contains(rec.Body.String(), llm.DropFile) && !strings.Contains(rec.Header().Get(httpx.DiagnosticsHeader), llm.DropFile) {
		t.Fatalf("body = %s: the refusal does not say a file was why", rec.Body)
	}
}

// Gemini can answer with a recording. A client on its wire is handed it; one
// on a wire with no field for it is told it did not get it.
func TestAFileInAnAnswerReachesOnlyAWireThatCarriesIt(t *testing.T) {
	answer := `{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/L16;codec=pcm;rate=24000","data":"AAAA"}}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`
	for _, c := range []struct {
		codec      wire.Codec
		path, body string
		carried    bool
	}{
		{geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", `{"contents":[{"role":"user","parts":[{"text":"say hi"}]}]}`, true},
		{anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages", `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"say hi"}]}`, false},
		{openaichat.New(openaichat.Options{}), "/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"say hi"}]}`, false},
	} {
		up, _ := recorder(t, answer)
		p, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
		rec := proxyTo(t, p, c.codec, c.path, c.body)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s: status = %d: %s", c.codec.Name(), rec.Code, rec.Body)
		}
		got := strings.Contains(rec.Body.String(), `"audio/L16;codec=pcm;rate=24000"`)
		reported := strings.Contains(rec.Header().Get(httpx.DiagnosticsHeader), llm.DropFile)
		if got != c.carried || !c.carried && !reported {
			t.Fatalf("%s: carried = %v, reported = %v:\n%s", c.codec.Name(), got, reported, rec.Body)
		}
	}
}

func TestWhatAnotherWireSaysOfADocumentIsReportedWhereItCannotGo(t *testing.T) {
	up, sent := recorder(t, geminiAnswer)
	p, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, err := goose.New(goose.WithProvider(p), goose.WithUsage(mem))
	if err != nil {
		t.Fatal(err)
	}
	s, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(
		`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","citations":{"enabled":true},"source":{"type":"text","media_type":"text/plain","data":"The grass is green."}},{"type":"text","text":"what colour?"}]}]}`)))
	if rec.Code != http.StatusOK || !strings.Contains(*sent, "VGhlIGdyYXNzIGlzIGdyZWVuLg==") {
		t.Fatalf("status = %d, sent = %s", rec.Code, *sent)
	}
	rows := mem.Records()
	if len(rows) != 1 || !llm.Diagnostics(rows[0].Diags).Has(llm.DropExtraField) {
		t.Fatalf("rows = %+v: a document's own settings went unreported where they could not go", rows)
	}
}

// A type Gemini reads that no other vendor names, such as source code, goes
// to Gemini as it came; one it does not read is refused before it is sent,
// unless the operator says it reads it.
func TestGeminiReadsTheFilesItsDocumentationNames(t *testing.T) {
	up, sent := recorder(t, geminiAnswer)
	p, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, p, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent",
		`{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"text/x-python","data":"cHJpbnQoMSk="}},{"text":"explain"}]}]}`)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"mimeType":"text/x-python"`) {
		t.Fatalf("status = %d, sent = %s", rec.Code, *sent)
	}
	docx := `{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/vnd.openxmlformats-officedocument.wordprocessingml.document","data":"UEsDBA=="}},{"text":"summarise"}]}]}`
	*sent = ""
	if rec := proxyTo(t, p, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", docx); rec.Code == http.StatusOK || *sent != "" {
		t.Fatalf("status = %d, sent = %s: a type Gemini refuses with a 400 was sent to it", rec.Code, *sent)
	}
	told, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k", FileTypes: []string{"*/*"}})
	if rec := proxyTo(t, told, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", docx); rec.Code != http.StatusOK {
		t.Fatalf("status = %d: the operator said this backend reads it", rec.Code)
	}
}

// A document's breakpoint is where a large one is cached from, so it stays on
// the document on its own wire, and elsewhere is said to have gone without
// counting as content lost.
func TestADocumentKeepsItsBreakpoint(t *testing.T) {
	body := `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","cache_control":{"type":"ephemeral"},"source":{"type":"base64","media_type":"application/pdf","data":"` +
		base64.StdEncoding.EncodeToString(pdfBytes) + `"}},{"type":"text","text":"summarise"}]}]}`
	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	if rec := proxyTo(t, cp, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages", body); rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	var doc struct {
		Messages []struct {
			Content []map[string]json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte(*sent), &doc); err != nil || string(doc.Messages[0].Content[0]["cache_control"]) != `{"type":"ephemeral"}` {
		t.Fatalf("sent %s: the breakpoint left the document", *sent)
	}

	gup, _ := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: gup.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, _ := goose.New(goose.WithProvider(gp), goose.WithUsage(mem), goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s: a breakpoint is not content, and strict does not refuse its loss", rec.Code, rec.Body)
	}
	if rows := mem.Records(); len(rows) != 1 || !llm.Diagnostics(rows[0].Diags).Has(llm.DropCacheHint) {
		t.Fatalf("rows = %+v: the breakpoint that could not go was not named", rows)
	}
}

func TestAFilesTitleThatCannotTravelIsNamed(t *testing.T) {
	up, _ := recorder(t, geminiAnswer)
	p, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	mem := usage.NewMemory()
	c, _ := goose.New(goose.WithProvider(p), goose.WithUsage(mem))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(
		`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","title":"Contract B (superseded)","source":{"type":"text","media_type":"text/plain","data":"x"}},{"type":"text","text":"which?"}]}]}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
	if rows := mem.Records(); len(rows) != 1 || !llm.Diagnostics(rows[0].Diags).Has(llm.DropExtraField) {
		t.Fatalf("rows = %+v: the title went without a word", rows)
	}
}

func TestAnImageDeclaredAsBytesIsSentAsWhatItIs(t *testing.T) {
	jpeg := base64.StdEncoding.EncodeToString([]byte("\xff\xd8\xff\xe0\x00\x10JFIF\x00"))
	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:application/octet-stream;base64,`+jpeg+`"}},{"type":"text","text":"what?"}]}]}`)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"media_type":"image/jpeg"`) {
		t.Fatalf("status = %d, sent %s: the bytes said what they were", rec.Code, *sent)
	}
}

// Gemini names the type of every part it is sent and reads no part named only
// as bytes, so a part declared as bytes goes as the type it was let in as.
func TestAPartDeclaredAsBytesGoesToGeminiAsWhatItIs(t *testing.T) {
	jpeg := base64.StdEncoding.EncodeToString([]byte("\xff\xd8\xff\xe0\x00\x10JFIF\x00"))
	pdf := base64.StdEncoding.EncodeToString(pdfBytes)
	up, sent := recorder(t, geminiAnswer)
	p, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, p, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:application/octet-stream;base64,`+jpeg+`"}},{"type":"file","file":{"file_data":"data:application/octet-stream;base64,`+pdf+`"}},{"type":"text","text":"what?"}]}]}`)
	if rec.Code != http.StatusOK || strings.Contains(*sent, "octet-stream") ||
		!strings.Contains(*sent, `"mimeType":"image/jpeg"`) || !strings.Contains(*sent, `"mimeType":"application/pdf"`) {
		t.Fatalf("status = %d, sent %s: the bytes said what they were", rec.Code, *sent)
	}
}

// A file Google holds is a name only Google resolves: another vendor handed it
// as an address would fetch it, be refused, and end the chain on a 400.
func TestAFileGoogleHoldsGoesOnlyToGoogle(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"fileData":{"mimeType":"application/pdf","fileUri":"https://generativelanguage.googleapis.com/v1beta/files/abc"}},{"fileData":{"mimeType":"image/png","fileUri":"gs://bucket/a.png"}},{"text":"summarise"}]}]}`
	up, sent := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	if rec := proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", body); rec.Code != http.StatusOK ||
		!strings.Contains(*sent, `"fileUri":"https://generativelanguage.googleapis.com/v1beta/files/abc"`) || !strings.Contains(*sent, `"fileUri":"gs://bucket/a.png"`) {
		t.Fatalf("status = %d, sent %s: Google's own files go to Google as they came", rec.Code, *sent)
	}
	cup, csent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: cup.URL, APIKey: "k"})
	rec := proxyTo(t, cp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", body)
	if rec.Code != http.StatusOK || strings.Contains(*csent, "googleapis") || strings.Contains(*csent, "gs://") ||
		!strings.Contains(rec.Header().Get("X-Goose-Diagnostics"), string(llm.DropUnknownBlock)) {
		t.Fatalf("status = %d, diagnostics %q, sent %s: a name only Google resolves went elsewhere as an address", rec.Code, rec.Header().Get("X-Goose-Diagnostics"), *csent)
	}
}

// A breakpoint on a turn's last document is the turn's, which a backend that
// caches places itself, so nothing says it went; one on a tool result's last
// document stays on the document, so nothing says it was not kept.
func TestADocumentsBreakpointIsCountedOnce(t *testing.T) {
	doc := `{"type":"document","cache_control":{"type":"ephemeral","ttl":"1h"},"source":{"type":"base64","media_type":"application/pdf","data":"` + base64.StdEncoding.EncodeToString(pdfBytes) + `"}}`
	for name, body := range map[string]string{
		"last in a turn":          `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"summarise"},` + doc + `]}]}`,
		"last in a tool's result": `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"go"},{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[` + doc + `]},{"type":"text","text":"summarise"}]}]}`,
	} {
		up, sent := recorder(t, claudeAnswer)
		cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
		rec := proxyTo(t, cp, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages", body)
		if rec.Code != http.StatusOK || strings.Count(*sent, `"cache_control"`) != 1 || !strings.Contains(*sent, `"ttl":"1h"`) {
			t.Fatalf("%s: status = %d, sent %s: the breakpoint goes once, as it was asked for", name, rec.Code, *sent)
		}
		if d := rec.Header().Get(httpx.DiagnosticsHeader); strings.Contains(d, llm.DropCacheHint) {
			t.Errorf("%s: diagnostics %q: a breakpoint that went is said not to have", name, d)
		}
	}
	gup, _ := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: gup.URL, APIKey: "k"})
	rec := proxyTo(t, gp, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages",
		`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"summarise"},`+doc+`]}]}`)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Contains(d, llm.DropCacheHint) {
		t.Fatalf("status = %d, diagnostics %q: one breakpoint is one loss", rec.Code, d)
	}
}

// Bytes sent as a file whose type says only that they are bytes are what they
// show, so an image among them goes as an image to a backend that reads no
// other file.
func TestBytesThatAreAnImageGoAsOne(t *testing.T) {
	png := base64.StdEncoding.EncodeToString([]byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"))
	for name, c := range map[string]struct {
		codec      wire.Codec
		path, body string
	}{
		"gemini": {geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent",
			`{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/octet-stream","data":"` + png + `"}},{"text":"what?"}]}]}`},
		"chat": {openaichat.New(openaichat.Options{}), "/v1/chat/completions",
			`{"model":"m","messages":[{"role":"user","content":[{"type":"file","file":{"file_data":"data:application/octet-stream;base64,` + png + `"}},{"type":"text","text":"what?"}]}]}`},
		"responses": {openairesp.New(openairesp.Options{}), "/v1/responses",
			`{"model":"m","input":[{"role":"user","content":[{"type":"input_file","file_data":"data:application/octet-stream;base64,` + png + `"},{"type":"input_text","text":"what?"}]}]}`},
	} {
		up, sent := recorder(t, claudeAnswer)
		cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
		if rec := proxyTo(t, cp, c.codec, c.path, c.body); rec.Code != http.StatusOK || !strings.Contains(*sent, `"type":"image"`) || !strings.Contains(*sent, `"media_type":"image/png"`) {
			t.Errorf("%s: status = %d, sent %s: the bytes said what they were", name, rec.Code, *sent)
		}
	}
}

// What a Gemini part says of its file, such as the clip of a video to watch,
// goes back to Gemini with it, and is named where it cannot go.
func TestWhatAGeminiPartSaysOfItsFileTravels(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"fileData":{"mimeType":"video/mp4","fileUri":"https://leelsey.com/a.mp4"},"videoMetadata":{"startOffset":"10s","endOffset":"20s"}},{"text":"what happens?"}]}]}`
	up, sent := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", body)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"videoMetadata":{"startOffset":"10s","endOffset":"20s"}`) {
		t.Fatalf("status = %d, sent %s: the clip went without its bounds", rec.Code, *sent)
	}
	if d := rec.Header().Get(httpx.DiagnosticsHeader); strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("diagnostics %q: what travelled is said not to have", d)
	}

	image := `{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"},"mediaResolution":{"level":"MEDIA_RESOLUTION_HIGH"}},{"text":"what?"}]}]}`
	rec = proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", image)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("status = %d, diagnostics %q: what the part said of its image went without a word", rec.Code, d)
	}
}

// What a Gemini backend says of a file in its answer reaches a Gemini client
// with it, which a strict caller takes as nothing lost.
func TestWhatAGeminiAnswerSaysOfAFileReachesAGeminiClient(t *testing.T) {
	pdf := base64.StdEncoding.EncodeToString(pdfBytes)
	up, _ := recorder(t, `{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"application/pdf","data":"`+pdf+`"},"partMetadata":{"page":"1"}}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(gp), goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:generateContent", strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"a page"}]}]}`)))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"partMetadata":{"page":"1"}`) {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body)
	}
}

// An image a Gemini model drew while it thought is not one of its answer's:
// it reaches a Gemini client, and Gemini again on replay, still marked so.
func TestAnImageDrawnWhileThinkingStaysAThought(t *testing.T) {
	thought := `{"inlineData":{"mimeType":"image/png","data":"AAAA"},"thought":true}`
	up, sent := recorder(t, `{"candidates":[{"content":{"role":"model","parts":[`+thought+`,{"inlineData":{"mimeType":"image/png","data":"BBBB"}}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(gp), goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:generateContent", strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"draw"}]}]}`)))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"thought":true`) {
		t.Fatalf("status = %d: %s: the drawing it thought with is not the answer's", rec.Code, rec.Body)
	}
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:generateContent", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"text":"draw"}]},{"role":"model","parts":[`+thought+`]},{"role":"user","parts":[{"text":"again"}]}]}`)))
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"thought":true`) {
		t.Fatalf("status = %d, sent %s: a replayed thought went back as an answer", rec.Code, *sent)
	}
	captioned := `{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"},"text":"a caption"}]}]}`
	loose, _ := goose.New(goose.WithProvider(gp))
	ls, _ := httpx.New(loose, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec = httptest.NewRecorder()
	ls.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:generateContent", strings.NewReader(captioned)))
	if d := rec.Header().Get(httpx.DiagnosticsHeader); !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("diagnostics %q: the text beside an image went without a word", d)
	}
}

// What a streamed Gemini answer lost on decoding is said as it is on an
// unstreamed one, so a strict caller does not take it.
func TestAStreamedGeminiAnswerSaysWhatItLost(t *testing.T) {
	backend, emit := sseBackend(t, "text/event-stream")
	emit([]string{"data: " + `{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"},"mediaResolution":{"level":"MEDIA_RESOLUTION_HIGH"}}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}` + "\n\n"})
	gp, _ := google.New(google.Options{ID: "up", BaseURL: backend.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(gp), goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:streamGenerateContent?alt=sse", strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"draw"}]}]}`)))
	if strings.Contains(rec.Body.String(), `"inlineData"`) && !strings.Contains(rec.Body.String(), "error") {
		t.Fatalf("status = %d: %s: a strict caller was handed what lost a field without a word", rec.Code, rec.Body)
	}
}

// A file Gemini is given by address alone, as a video on YouTube is, is of a
// kind only Gemini can tell: it goes to Gemini as it came, and is not handed
// to another vendor as an image to fetch.
func TestAFileNamingNoTypeGoesOnlyToGemini(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"fileData":{"fileUri":"https://www.youtube.com/watch?v=abc"}},{"text":"summarise"}]}]}`
	up, sent := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	if rec := proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", body); rec.Code != http.StatusOK ||
		!strings.Contains(*sent, `"fileData":{"fileUri":"https://www.youtube.com/watch?v=abc"}`) {
		t.Fatalf("status = %d, sent %s", rec.Code, *sent)
	}
	cup, csent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: cup.URL, APIKey: "k"})
	if rec := proxyTo(t, cp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", body); rec.Code != http.StatusOK || strings.Contains(*csent, "youtube") {
		t.Fatalf("status = %d, sent %s: a page was handed over as an image to fetch", rec.Code, *csent)
	}
}

// A file that goes as the image its bytes show goes without its name, and
// that is said.
func TestAnImageFilesNameThatCannotTravelIsNamed(t *testing.T) {
	png := base64.StdEncoding.EncodeToString([]byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"))
	for name, c := range map[string]struct {
		codec      wire.Codec
		path, body string
	}{
		"chat": {openaichat.New(openaichat.Options{}), "/v1/chat/completions",
			`{"model":"m","messages":[{"role":"user","content":[{"type":"file","file":{"filename":"diagram.png","file_data":"data:application/octet-stream;base64,` + png + `"}},{"type":"text","text":"what?"}]}]}`},
		"responses": {openairesp.New(openairesp.Options{}), "/v1/responses",
			`{"model":"m","input":[{"role":"user","content":[{"type":"input_file","filename":"diagram.png","file_data":"data:application/octet-stream;base64,` + png + `"},{"type":"input_text","text":"what?"}]}]}`},
	} {
		up, _ := recorder(t, claudeAnswer)
		cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
		rec := proxyTo(t, cp, c.codec, c.path, c.body)
		if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || !strings.Contains(d, llm.DropExtraField) {
			t.Errorf("%s: status = %d, diagnostics %q: the name went without a word", name, rec.Code, d)
		}
	}
}

// What a Gemini part says beside a text goes back to Gemini with it; what one
// says beside a thought, a call or its result has no place in goose and is
// named, on a request as on an answer.
func TestWhatAGeminiPartSaysBesideATextTravels(t *testing.T) {
	up, sent := recorder(t, `{"candidates":[{"content":{"role":"model","parts":[{"text":"a","partMetadata":{"k":1}},{"functionCall":{"name":"f","args":{}},"partMetadata":{"k":2}}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent",
		`{"contents":[{"role":"user","parts":[{"text":"hi","partMetadata":{"k":0}}]}]}`)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"partMetadata":{"k":0}`) {
		t.Fatalf("status = %d, sent %s: what the client wrote beside its text did not reach Gemini", rec.Code, *sent)
	}
	if !strings.Contains(rec.Body.String(), `"partMetadata":{"k":1}`) {
		t.Fatalf("answer %s: what Gemini wrote beside its text did not reach a Gemini client", rec.Body)
	}
	if d := rec.Header().Get(httpx.DiagnosticsHeader); !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("diagnostics %q: what Gemini wrote beside its call went without a word", d)
	}
}

// A file part whose type says it is an image is an image, which a backend that
// reads no other file still reads.
func TestAFilePartTypedAsAnImageGoesAsOne(t *testing.T) {
	png := base64.StdEncoding.EncodeToString([]byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"))
	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, openaichat.New(openaichat.Options{}), "/v1/chat/completions",
		`{"model":"m","messages":[{"role":"user","content":[{"type":"file","file":{"file_data":"data:image/png;base64,`+png+`"}},{"type":"text","text":"what?"}]}]}`)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"type":"image"`) {
		t.Fatalf("status = %d, sent %s: an image sent as a file was refused by a backend that reads images", rec.Code, *sent)
	}
}

// A system prompt is text alone on Claude's API, so a file in it is said not
// to have travelled rather than sent where the backend refuses it with a 400.
func TestAFileInASystemPromptIsNotSentWhereOnlyTextGoes(t *testing.T) {
	pdf := base64.StdEncoding.EncodeToString(pdfBytes)
	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, openairesp.New(openairesp.Options{}), "/v1/responses",
		`{"model":"m","input":[{"role":"developer","content":[{"type":"input_text","text":"be brief"},{"type":"input_file","file_data":"data:application/pdf;base64,`+pdf+`"}]},{"role":"user","content":"hi"}]}`)
	var body struct {
		System []map[string]any `json:"system"`
	}
	_ = json.Unmarshal([]byte(*sent), &body)
	if rec.Code != http.StatusOK || len(body.System) != 1 || body.System[0]["type"] != "text" {
		t.Fatalf("status = %d, sent %s: the system prompt held more than text", rec.Code, *sent)
	}
	if d := rec.Header().Get(httpx.DiagnosticsHeader); !strings.Contains(d, llm.DropFile) {
		t.Fatalf("diagnostics %q: the file left out of the system prompt went without a word", d)
	}
}

// What a system prompt holds beside its text is left out and named whatever
// its type, a type the backend reads nowhere else among them.
func TestASystemPromptsMediaIsLeftOutWhateverItsType(t *testing.T) {
	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, openairesp.New(openairesp.Options{}), "/v1/responses",
		`{"model":"m","input":[{"role":"developer","content":[{"type":"input_text","text":"be brief"},{"type":"input_file","file_data":"data:audio/mpeg;base64,SUQz"}]},{"role":"user","content":"hi"}]}`)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || !strings.Contains(d, llm.DropFile) || strings.Contains(*sent, "audio") {
		t.Fatalf("status = %d, diagnostics %q, sent %s: a recording in the system prompt refused a backend that leaves it out", rec.Code, d, *sent)
	}
}

// A document's own breakpoint spends the backend's budget as a turn's does, so
// one past it is dropped and said rather than sent to be refused with a 400.
func TestADocumentsBreakpointSpendsTheBudget(t *testing.T) {
	for name, doc := range map[string]string{
		"by its bytes": `{"type":"document","cache_control":{"type":"ephemeral"},"source":{"type":"base64","media_type":"application/pdf","data":"` + base64.StdEncoding.EncodeToString(pdfBytes) + `"}}`,
		// Held by Anthropic's Files API, the document is carried as written,
		// breakpoint and all.
		"carried as written": `{"type":"document","cache_control":{"type":"ephemeral"},"source":{"type":"file","file_id":"file_1"}}`,
	} {
		cc := `"cache_control":{"type":"ephemeral"}`
		body := `{"model":"m","max_tokens":16,"system":[{"type":"text","text":"s",` + cc + `}],` +
			`"tools":[{"name":"f","input_schema":{"type":"object"},` + cc + `}],` +
			`"messages":[{"role":"user","content":[{"type":"text","text":"a",` + cc + `}]},{"role":"assistant","content":[{"type":"text","text":"b",` + cc + `}]},` +
			`{"role":"user","content":[` + doc + `,{"type":"text","text":"summarise"}]}]}`
		up, sent := recorder(t, claudeAnswer)
		cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
		rec := proxyTo(t, cp, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages", body)
		if n := strings.Count(*sent, `"cache_control"`); rec.Code != http.StatusOK || n > 4 {
			t.Fatalf("%s: status = %d, %d breakpoints sent: the backend takes four", name, rec.Code, n)
		}
		if d := rec.Header().Get(httpx.DiagnosticsHeader); !strings.Contains(d, llm.DropCacheHint) {
			t.Fatalf("%s: diagnostics %q: the breakpoint past the budget went without a word", name, d)
		}
	}
}

// What a Gemini part says of the data it holds, beyond its type and its bytes
// or address, goes back to Gemini inside it.
func TestWhatAGeminiPartSaysOfItsDataTravels(t *testing.T) {
	pdf := base64.StdEncoding.EncodeToString(pdfBytes)
	up, sent := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent",
		`{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/pdf","data":"`+pdf+`","displayName":"report.pdf"}},{"fileData":{"mimeType":"video/mp4","fileUri":"https://leelsey.com/a.mp4","displayName":"clip"}},{"text":"what?"}]}]}`)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"displayName":"report.pdf"`) || !strings.Contains(*sent, `"displayName":"clip"`) {
		t.Fatalf("status = %d, sent %s: what the part said of its data went without it", rec.Code, *sent)
	}
	if d := rec.Header().Get(httpx.DiagnosticsHeader); strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("diagnostics %q: what travelled is said not to have", d)
	}
}

// Gemini takes a system instruction as text alone, so what else a system
// prompt holds is left out and named rather than sent to be refused.
func TestGeminiIsSentASystemInstructionOfTextAlone(t *testing.T) {
	up, sent := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, gp, openairesp.New(openairesp.Options{}), "/v1/responses",
		`{"model":"m","input":[{"role":"developer","content":[{"type":"input_text","text":"be brief"},{"type":"input_file","file_data":"data:application/zip;base64,UEsDBA=="}]},{"role":"user","content":"hi"}]}`)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Contains(*sent, "application/zip") || !strings.Contains(d, llm.DropFile) {
		t.Fatalf("status = %d, diagnostics %q, sent %s: the system instruction held more than text", rec.Code, d, *sent)
	}
}

// An image of a type Gemini does not read is not sent there to be refused with
// a 400 that ends the chain: the next link, which reads it, is asked instead.
func TestAnImageGeminiCannotReadGoesToALinkThatCan(t *testing.T) {
	gif := base64.StdEncoding.EncodeToString([]byte("GIF89a\x01\x00\x01\x00\x00\x00\x00;"))
	gup, gsent := recorder(t, geminiAnswer)
	cup, csent := recorder(t, claudeAnswer)
	gp, _ := google.New(google.Options{ID: "gemini", BaseURL: gup.URL, APIKey: "k"})
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: cup.URL, APIKey: "k"})
	c, err := goose.New(goose.WithProvider(gp), goose.WithProvider(cp), goose.WithRoutes(
		route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "gemini"}, {Provider: "claude"}}},
	))
	if err != nil {
		t.Fatal(err)
	}
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(
		`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/gif","data":"`+gif+`"}},{"type":"text","text":"what is it"}]}]}`)))
	if rec.Code != http.StatusOK || *gsent != "" || !strings.Contains(*csent, `"media_type":"image/gif"`) {
		t.Fatalf("status = %d, gemini sent %q, claude sent %s: the image went where it is refused", rec.Code, *gsent, *csent)
	}
}

// A Gemini client's tools go to Gemini as it wrote them, a search beside its
// functions, a function's JSON Schema with it and a call narrowed to a few of
// the functions; anywhere else what has no place is named, the narrowing
// among it.
func TestAGeminiClientsToolsTravelOrAreNamed(t *testing.T) {
	body := `{"contents":[{"role":"user","parts":[{"text":"hi"}]}],` +
		`"tools":[{"googleSearch":{}},{"functionDeclarations":[{"name":"f","parametersJsonSchema":{"type":"object","properties":{"a":{"type":"string"}}}},{"name":"g"}]}],` +
		`"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["f","h"]}}}`
	up, sent := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", body)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"googleSearch"`) || !strings.Contains(*sent, `"properties":{"a"`) {
		t.Fatalf("status = %d, sent %s: the tools did not go as they were written", rec.Code, *sent)
	}
	if d := rec.Header().Get(httpx.DiagnosticsHeader); strings.Contains(d, llm.DropExtraField) || !strings.Contains(*sent, `"allowedFunctionNames":["f","h"]`) {
		t.Fatalf("diagnostics %q, sent %s: the narrowing did not go as it was written", d, *sent)
	}
	cup, csent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: cup.URL, APIKey: "k"})
	rec = proxyTo(t, cp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", body)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Contains(*csent, "googleSearch") ||
		!strings.Contains(*csent, `"properties":{"a"`) || !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("status = %d, diagnostics %q, sent %s", rec.Code, d, *csent)
	}
	// A kind of tool written as null, as a generated client writes one it
	// leaves unset, is no tool at all.
	unset := `{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f"}],"googleSearch":null}]}`
	rec = proxyTo(t, cp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", unset)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("status = %d, diagnostics %q: a tool left unset was named as lost", rec.Code, d)
	}
	rec = proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", unset)
	if rec.Code != http.StatusOK || strings.Contains(*sent, "googleSearch") {
		t.Fatalf("status = %d, sent %s: a tool left unset was sent as one", rec.Code, *sent)
	}

	// A call narrowed to every function the request declares is narrowed to
	// nothing, where nothing else is offered, and what the settings say
	// beyond what goose reads is named.
	functions := `{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f"},{"name":"g"}]}],`
	for _, c := range []struct {
		body  string
		named bool
	}{
		{functions + `"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["g","f"]}}}`, false},
		{functions + `"toolConfig":{"functionCallingConfig":{"mode":"VALIDATED"}}}`, true},
		{functions + `"toolConfig":{"retrievalConfig":{"languageCode":"en"}}}`, true},
		{`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f","behavior":"NON_BLOCKING"}]}]}`, true},
	} {
		rec := proxyTo(t, gp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent", c.body)
		if named := strings.Contains(rec.Header().Get(httpx.DiagnosticsHeader), llm.DropExtraField); rec.Code != http.StatusOK || named != c.named {
			t.Fatalf("%s: status = %d, diagnostics %q", c.body, rec.Code, rec.Header().Get(httpx.DiagnosticsHeader))
		}
	}
}

// A block carried as written that ends a turn gives the turn its breakpoint,
// which goes once and spends the budget once; one inside a tool's result keeps
// its own, and is not said to have been lost.
func TestACarriedBlocksBreakpointGoesOnce(t *testing.T) {
	doc := `{"type":"document","source":{"type":"file","file_id":"file_1"},"cache_control":{"type":"ephemeral"}}`
	body := `{"model":"m","max_tokens":16,"messages":[` +
		`{"role":"user","content":[` + doc + `]},{"role":"assistant","content":"a"},` +
		`{"role":"user","content":[` + doc + `]},{"role":"assistant","content":"b"},` +
		`{"role":"user","content":[{"type":"text","text":"compare","cache_control":{"type":"ephemeral"}}]}]}`
	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages", body)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || strings.Count(*sent, `"cache_control"`) != 3 || strings.Contains(d, llm.DropCacheHint) {
		t.Fatalf("status = %d, diagnostics %q, sent %s: three breakpoints were asked and fit", rec.Code, d, *sent)
	}
	inResult := `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"go"},{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{}}]},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[` + strings.Replace(doc, `"type":"document"`, `"type":"search_result"`, 1) + `]},{"type":"text","text":"go on"}]}]}`
	rec = proxyTo(t, cp, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages", inResult)
	if d := rec.Header().Get(httpx.DiagnosticsHeader); strings.Count(*sent, `"cache_control"`) != 1 || strings.Contains(d, llm.DropCacheHint) {
		t.Fatalf("diagnostics %q, sent %s: the breakpoint a carried block kept was said to be lost, or went twice", d, *sent)
	}
}

// A function whose schema was written as null goes to a backend with the
// empty one it takes, rather than null for it to refuse.
func TestANullSchemaGoesAsAnEmptyOne(t *testing.T) {
	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	for path, c := range map[string]struct {
		codec wire.Codec
		body  string
	}{
		"/v1/chat/completions":             {openaichat.New(openaichat.Options{}), `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":null}}]}`},
		"/v1beta/models/m:generateContent": {geminiapi.New(geminiapi.Options{}), `{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f","parametersJsonSchema":null}]}]}`},
	} {
		rec := proxyTo(t, cp, c.codec, path, c.body)
		if rec.Code != http.StatusOK || strings.Contains(*sent, `"input_schema":null`) || !strings.Contains(*sent, `"input_schema":{`) {
			t.Fatalf("%s: status = %d, sent %s", path, rec.Code, *sent)
		}
	}
}

// A mode Gemini's own enum leaves unspecified is the default, which loses
// nothing.
func TestTheUnspecifiedModeIsTheDefault(t *testing.T) {
	up, _ := recorder(t, geminiAnswer)
	gp, _ := google.New(google.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(gp), goose.WithLossPolicy(llm.LossPolicy{Strict: true}))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:generateContent", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f"}]}],"toolConfig":{"functionCallingConfig":{"mode":"MODE_UNSPECIFIED"}}}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body %s: a strict caller was refused for the default mode", rec.Code, rec.Body)
	}
}

// A breakpoint written as null on a block carried as written is none, and
// spends nothing of the budget.
func TestANullBreakpointSpendsNothing(t *testing.T) {
	cc := `"cache_control":{"type":"ephemeral"}`
	body := `{"model":"m","max_tokens":16,"system":[{"type":"text","text":"s",` + cc + `}],"tools":[{"name":"f","input_schema":{"type":"object"},` + cc + `}],` +
		`"messages":[{"role":"user","content":[{"type":"search_result","source":"s","title":"t","content":[],"cache_control":null},{"type":"text","text":"a",` + cc + `}]},` +
		`{"role":"assistant","content":"b"},{"role":"user","content":[{"type":"text","text":"c",` + cc + `}]}]}`
	cup, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: cup.URL, APIKey: "k"})
	crec := proxyTo(t, cp, anthropicmsg.New(anthropicmsg.Options{}), "/v1/messages", body)
	if d := crec.Header().Get(httpx.DiagnosticsHeader); strings.Count(*sent, `"cache_control":{`) != 4 || strings.Contains(d, llm.DropCacheHint) {
		t.Fatalf("diagnostics %q, sent %s: a null breakpoint spent the budget", d, *sent)
	}
}

// A call narrowed to every function a client declares leaves out a tool the
// route offers beside them, which a backend that cannot narrow a call may
// then call; that is said.
func TestANarrowingTheRouteWidensIsNamed(t *testing.T) {
	up, _ := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(cp), goose.WithTools("route", []llm.Tool{{Name: "search", Schema: json.RawMessage(`{"type":"object"}`)}}), goose.WithDefaultTools("route"))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:generateContent", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f"},{"name":"g"}]}],`+
			`"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["f","g"]}}}`)))
	if d := rec.Header().Get(httpx.DiagnosticsHeader); rec.Code != http.StatusOK || !strings.Contains(d, llm.DropExtraField) {
		t.Fatalf("status = %d, diagnostics %q: the route's tool joined the narrowed call without a word", rec.Code, d)
	}
}

// A function whose schema was written as null goes to every backend with the
// empty one it takes.
func TestANullSchemaGoesAsAnEmptyOneEverywhere(t *testing.T) {
	body := `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":null}}]}`
	ollamaAnswer := `{"model":"m","created_at":"2024-01-01T00:00:00Z","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop","prompt_eval_count":1,"eval_count":1}`
	for name, c := range map[string]struct {
		answer string
		make   func(url string) (llm.Provider, error)
		codec  wire.Codec
		path   string
	}{
		"gemini": {geminiAnswer, func(url string) (llm.Provider, error) {
			return google.New(google.Options{ID: "up", BaseURL: url, APIKey: "k"})
		}, openaichat.New(openaichat.Options{}), "/v1/chat/completions"},
		"chat": {gptAnswer, func(url string) (llm.Provider, error) {
			return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k"})
		}, openaichat.New(openaichat.Options{}), "/v1/chat/completions"},
		"responses": {respAnswer, func(url string) (llm.Provider, error) {
			return openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
		}, openairesp.New(openairesp.Options{}), "/v1/responses"},
		"ollama": {ollamaAnswer, func(url string) (llm.Provider, error) { return ollama.New(ollama.Options{ID: "up", BaseURL: url}) }, openaichat.New(openaichat.Options{}), "/v1/chat/completions"},
	} {
		up, sent := recorder(t, c.answer)
		p, err := c.make(up.URL)
		if err != nil {
			t.Fatal(err)
		}
		in := body
		if name == "responses" {
			in = `{"model":"m","input":"hi","tools":[{"type":"function","name":"f","parameters":null}]}`
		}
		rec := proxyTo(t, p, c.codec, c.path, in)
		if rec.Code != http.StatusOK || strings.Contains(*sent, "null") || !strings.Contains(*sent, `"f"`) {
			t.Fatalf("%s: status = %d, sent %s", name, rec.Code, *sent)
		}
	}
}

// A request that leaves a link nothing to send, as one holding only a file
// another vendor keeps does, is that link's to pass over, and the next, which
// reads it, answers.
func TestARequestOneLinkCanSendNothingOfGoesToTheNext(t *testing.T) {
	ollamaAnswer := `{"model":"m","created_at":"2024-01-01T00:00:00Z","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop","prompt_eval_count":1,"eval_count":1}`
	for name, first := range map[string]struct {
		answer string
		build  func(url string) (llm.Provider, error)
	}{
		"gemini": {geminiAnswer, func(url string) (llm.Provider, error) {
			return google.New(google.Options{ID: "first", BaseURL: url, APIKey: "k"})
		}},
		"chat": {gptAnswer, func(url string) (llm.Provider, error) {
			return openai.New(openai.Options{ID: "first", BaseURL: url, APIKey: "k"})
		}},
		"ollama": {ollamaAnswer, func(url string) (llm.Provider, error) { return ollama.New(ollama.Options{ID: "first", BaseURL: url}) }},
	} {
		// A system prompt is no conversation of its own to answer.
		for _, system := range []string{"", `"system":"be brief",`} {
			fup, fsent := recorder(t, first.answer)
			cup, csent := recorder(t, claudeAnswer)
			fp, _ := first.build(fup.URL)
			cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: cup.URL, APIKey: "k"})
			c, _ := goose.New(goose.WithProvider(fp), goose.WithProvider(cp), goose.WithRoutes(
				route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "first"}, {Provider: "claude"}}}))
			s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{anthropicmsg.New(anthropicmsg.Options{})}})
			rec := httptest.NewRecorder()
			s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/messages", strings.NewReader(
				`{"model":"m","max_tokens":16,`+system+`"messages":[{"role":"user","content":[{"type":"document","source":{"type":"file","file_id":"file_1"}}]}]}`)))
			if rec.Code != http.StatusOK || *fsent != "" || !strings.Contains(*csent, "file_1") {
				t.Fatalf("%s %s: status = %d %s, first sent %q: the link that read the file was never asked", name, system, rec.Code, rec.Body, *fsent)
			}
		}
	}

	// And the other way about: a file Google keeps leaves Claude nothing.
	cup, csent := recorder(t, claudeAnswer)
	gup, gsent := recorder(t, geminiAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "claude", BaseURL: cup.URL, APIKey: "k"})
	gp, _ := google.New(google.Options{ID: "gemini", BaseURL: gup.URL, APIKey: "k"})
	c, _ := goose.New(goose.WithProvider(cp), goose.WithProvider(gp), goose.WithRoutes(
		route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "claude"}, {Provider: "gemini"}}}))
	s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{geminiapi.New(geminiapi.Options{})}})
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1beta/models/m:generateContent", strings.NewReader(
		`{"contents":[{"role":"user","parts":[{"fileData":{"mimeType":"application/pdf","fileUri":"https://generativelanguage.googleapis.com/v1beta/files/abc"}}]}]}`)))
	if rec.Code != http.StatusOK || *csent != "" || !strings.Contains(*gsent, "files/abc") {
		t.Fatalf("status = %d %s, claude sent %q: the link that keeps the file was never asked", rec.Code, rec.Body, *csent)
	}
}

// A turn emptied on its way to a chat backend, as one holding only an item it
// cannot write is, does not stand between a call and its output.
func TestAnEmptiedTurnDoesNotPartACallFromItsOutput(t *testing.T) {
	up, sent := recorder(t, gptAnswer)
	cp, _ := openai.New(openai.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	proxyTo(t, cp, openairesp.New(openairesp.Options{}), "/v1/responses",
		`{"model":"m","input":[{"role":"user","content":"q"},{"type":"function_call","call_id":"c1","name":"w","arguments":"{}"},`+
			`{"type":"item_reference","id":"ws_9"},{"type":"function_call_output","call_id":"c1","output":"r"}]}`)
	var chat struct {
		Messages []struct {
			Role string `json:"role"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte(*sent), &chat); err != nil || len(chat.Messages) != 3 || chat.Messages[2].Role != "tool" {
		t.Fatalf("sent %s (%v): a call was kept from its output by a turn that said nothing", *sent, err)
	}
}

// A result whose call another backend holds, as one continuing a stored
// response sends, is that backend's to carry: a link that needs the call it
// answers passes it on rather than ending the chain.
func TestAResultWhoseCallAnotherBackendHoldsGoesToIt(t *testing.T) {
	for name, first := range map[string]struct {
		answer string
		build  func(url string) (llm.Provider, error)
	}{
		"gemini": {geminiAnswer, func(url string) (llm.Provider, error) {
			return google.New(google.Options{ID: "first", BaseURL: url, APIKey: "k"})
		}},
		"claude": {claudeAnswer, func(url string) (llm.Provider, error) {
			return anthropic.New(anthropic.Options{ID: "first", BaseURL: url, APIKey: "k"})
		}},
	} {
		fup, fsent := recorder(t, first.answer)
		rup, rsent := recorder(t, respAnswer)
		fp, _ := first.build(fup.URL)
		rp, _ := openai.New(openai.Options{ID: "resp", BaseURL: rup.URL, APIKey: "k", Dialect: openai.OpenAIDialect()})
		c, _ := goose.New(goose.WithProvider(fp), goose.WithProvider(rp), goose.WithRoutes(
			route.Rule{Name: "r", Match: route.Model("m"), Chain: []route.Target{{Provider: "first"}, {Provider: "resp"}}}))
		s, _ := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openairesp.New(openairesp.Options{})}})
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(
			`{"model":"m","previous_response_id":"resp_0","input":[{"type":"function_call_output","call_id":"c1","output":"r"}]}`)))
		if rec.Code != http.StatusOK || *fsent != "" || !strings.Contains(*rsent, "resp_0") {
			t.Fatalf("%s: status = %d %s, first sent %q: the backend holding the call was never asked", name, rec.Code, rec.Body, *fsent)
		}
	}
}

// A Gemini result that names no call, as the SDK writes one, answers the call
// of its name it follows, whatever id that call was given.
func TestAGeminiResultNamingNoCallAnswersTheOneItFollows(t *testing.T) {
	up, sent := recorder(t, claudeAnswer)
	cp, _ := anthropic.New(anthropic.Options{ID: "up", BaseURL: up.URL, APIKey: "k"})
	rec := proxyTo(t, cp, geminiapi.New(geminiapi.Options{}), "/v1beta/models/m:generateContent",
		`{"contents":[{"role":"user","parts":[{"text":"weather?"}]},`+
			`{"role":"model","parts":[{"functionCall":{"id":"abc","name":"f","args":{}}}]},`+
			`{"role":"user","parts":[{"functionResponse":{"name":"f","response":{"sky":"clear"}}}]}]}`)
	if rec.Code != http.StatusOK || !strings.Contains(*sent, `"tool_use_id":"abc"`) {
		t.Fatalf("status = %d %s, sent %s: the result did not answer the call it follows", rec.Code, rec.Body, *sent)
	}
}

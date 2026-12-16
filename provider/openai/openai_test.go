// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/leelsey/goose/internal/race"
	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
)

func serve(t *testing.T, o Options, handler http.HandlerFunc) (*Provider, *[]string, *[]string) {
	t.Helper()
	var bodies, paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(b))
		paths = append(paths, r.URL.Path)
		handler(w, r)
	}))
	t.Cleanup(srv.Close)
	o.BaseURL = srv.URL
	if o.APIKey == "" {
		o.APIKey = "k"
	}
	p, err := New(o)
	if err != nil {
		t.Fatal(err)
	}
	return p, &bodies, &paths
}

func attempt(model string, req *llm.Request) *llm.Attempt {
	return &llm.Attempt{Request: req, Model: model, Recorder: llm.NopRecorder{}}
}

func hello() *llm.Request {
	return &llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}}
}

func TestCeilingSpellingFollowsTheModelFamily(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	})
	req := hello()
	req.MaxOutputTokens = llm.Ptr(64)
	for model, want := range map[string]string{
		"gpt-4o":                      "max_tokens",
		"gpt-5":                       "max_completion_tokens",
		"o3-mini":                     "max_completion_tokens",
		"publishers/openai/models/o1": "max_completion_tokens",
	} {
		if _, err := p.Complete(context.Background(), attempt(model, req)); err != nil {
			t.Fatal(err)
		}
		body := (*bodies)[len(*bodies)-1]
		if !strings.Contains(body, `"`+want+`":64`) {
			t.Fatalf("model %q sent %s, want %s", model, body, want)
		}
	}
}

// OpenAI's own endpoint, a regional one included, speaks the OpenAI dialect
// whether the embedder named it or left it to the default; only a dialect it
// chose itself stands.
func TestTheOfficialEndpointSpeaksTheOpenAIDialect(t *testing.T) {
	dialect := func(base string, d Dialect) llm.Capabilities {
		p, err := New(Options{APIKey: "k", BaseURL: base, Dialect: d})
		if err != nil {
			t.Fatal(err)
		}
		return p.Capabilities()
	}
	for _, base := range []string{
		"https://api.openai.com", "https://api.openai.com/", "https://api.openai.com/v1",
		"https://api.openai.com/v1/", "HTTPS://API.OpenAI.com:443/v1", "https://eu.api.openai.com/v1",
	} {
		if caps := dialect(base, Dialect{}); caps.Ceiling != llm.CeilingPerModel || !caps.Usage.StreamUsage || !caps.Sessions {
			t.Errorf("%s: ceiling %q, stream usage %v: gpt-5 refuses max_tokens", base, caps.Ceiling, caps.Usage.StreamUsage)
		}
	}
	for _, base := range []string{
		"https://gateway.test/v1", "http://api.openai.com/v1", "https://api.openai.com.gateway.test/v1",
		"https://api.openai.com/proxy/v1", "https://api.openai.com:8443/v1", "https://eu-api.openai.com.gateway.test/v1",
	} {
		if caps := dialect(base, Dialect{}); caps.Ceiling != llm.CeilingMaxTokens {
			t.Errorf("%s: ceiling %q, want the compatible dialect", base, caps.Ceiling)
		}
	}
	if caps := dialect("https://api.openai.com/v1", Dialect{StreamUsage: true}); caps.Sessions {
		t.Error("a dialect the embedder chose was replaced")
	}
}

func TestStreamAsksForUsageOnlyWhereItExists(t *testing.T) {
	for _, tc := range []struct {
		dialect Dialect
		want    bool
	}{{OpenAIDialect(), true}, {CompatibleDialect(), false}} {
		p, bodies, _ := serve(t, Options{Dialect: tc.dialect}, func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
		})
		s, err := p.Stream(context.Background(), attempt("m", hello()))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = wirecore.Fold(s, wirecore.FoldOptions{})
		got := strings.Contains((*bodies)[0], "include_usage")
		if got != tc.want {
			t.Fatalf("include_usage = %v, want %v (a backend that does not know the field rejects the request)", got, tc.want)
		}
	}
}

// A surface that names the model in its path, and answers a stream at another,
// is given the path for each call and the body's last say; one that sets
// neither is asked as before.
func TestAPathForEachCallReplacesTheChatPath(t *testing.T) {
	reply := func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Accept") == "text/event-stream" {
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
			return
		}
		_, _ = w.Write([]byte(`{"id":"c","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}
	ask := func(p *Provider) {
		t.Helper()
		if _, err := p.Complete(context.Background(), attempt("m", hello())); err != nil {
			t.Fatal(err)
		}
		s, err := p.Stream(context.Background(), attempt("m", hello()))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = wirecore.Fold(s, wirecore.FoldOptions{})
	}

	p, bodies, paths := serve(t, Options{
		ChatPath: "/unused/chat/completions",
		Path: func(a *llm.Attempt, stream bool) string {
			if stream {
				return "/models/" + a.Model + ":stream"
			}
			return "/models/" + a.Model + ":answer"
		},
		RewriteBody: func(body map[string]any, stream bool) { body["rewritten"] = stream },
	}, reply)
	ask(p)
	if got := strings.Join(*paths, " "); got != "/models/m:answer /models/m:stream" {
		t.Fatalf("paths = %s", got)
	}
	if !strings.Contains((*bodies)[0], `"rewritten":false`) || !strings.Contains((*bodies)[1], `"rewritten":true`) {
		t.Fatalf("bodies = %q: the rewrite is told which it is", *bodies)
	}

	p, bodies, paths = serve(t, Options{ChatPath: "/deployments/d/chat/completions"}, reply)
	ask(p)
	if got := strings.Join(*paths, " "); got != "/deployments/d/chat/completions /deployments/d/chat/completions" {
		t.Fatalf("paths = %s", got)
	}
	if strings.Contains(strings.Join(*bodies, ""), "rewritten") {
		t.Fatalf("bodies = %q", *bodies)
	}
}

func TestUnmeasurableStreamIsReported(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: CompatibleDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	var diags llm.Diagnostics
	a := attempt("m", hello())
	a.Recorder = &diags
	if _, err := p.Stream(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, d := range diags {
		if d.Code == llm.CapNoStreamUsage {
			found = true
		}
	}
	if !found {
		t.Fatalf("diagnostics = %+v: an unmeasurable backend must say so rather than book zero", diags)
	}
}

func TestErrorBodyInA200IsNotASuccess(t *testing.T) {
	p, _, _ := serve(t, Options{}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"error":{"message":"upstream exploded","type":"server_error","code":"boom"}}`))
	})
	_, err := p.Complete(context.Background(), attempt("m", hello()))
	if err == nil {
		t.Fatal("a 200 carrying an error object must not decode as an empty success")
	}
	if !strings.Contains(llm.AsError(err).Message, "exploded") {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamMergesUsageAndToolCalls(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		for _, chunk := range []string{
			`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`,
			`{"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"t1","function":{"name":"f","arguments":"{\"a\":"}}]}}]}`,
			`{"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}`,
			`{"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
			`{"id":"c1","choices":[],"usage":{"prompt_tokens":30,"completion_tokens":8,"prompt_tokens_details":{"cached_tokens":20}}}`,
		} {
			_, _ = w.Write([]byte("data: " + chunk + "\n\n"))
		}
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	s, err := p.Stream(context.Background(), attempt("m", hello()))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := wirecore.Fold(s, wirecore.FoldOptions{})
	if err != nil {
		t.Fatal(err)
	}
	tu := llm.ToolUses(resp.Choices[0].Message.Content)
	if len(tu) != 1 || string(tu[0].Args) != `{"a":1}` {
		t.Fatalf("tool call = %+v", tu)
	}
	if resp.Usage.Prompt != 30 || resp.Usage.CacheRead != 20 || resp.Usage.Completion != 8 {
		t.Fatalf("usage = %+v: the trailing frame carries it after the finish", resp.Usage)
	}
	if resp.Choices[0].Stop != llm.StopToolUse {
		t.Fatalf("stop = %q", resp.Choices[0].Stop)
	}
}

func TestResponsesEndpointChosenByFormatAndModel(t *testing.T) {
	p, _, paths := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/responses") {
			_, _ = w.Write([]byte(`{"id":"resp_1","model":"m","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":3,"output_tokens":1}}`))
			return
		}
		_, _ = w.Write([]byte(`{"id":"c","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	})
	a := attempt("gpt-5", hello())
	a.Format = "openai-responses"
	if _, err := p.Complete(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix((*paths)[0], "/responses") {
		t.Fatalf("path = %s: the client called the Responses shape", (*paths)[0])
	}
	if _, err := p.Complete(context.Background(), attempt("gpt-image-1", hello())); err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix((*paths)[1], "/responses") {
		t.Fatalf("path = %s: an image-only model exists only there", (*paths)[1])
	}
	if _, err := p.Complete(context.Background(), attempt("gpt-4o", hello())); err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix((*paths)[2], "/chat/completions") {
		t.Fatalf("path = %s", (*paths)[2])
	}
}

func TestResponsesCarriesSessionAndReasoning(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"resp_9","model":"m","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},
			"output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"thought"}],"encrypted_content":"enc"},
			{"type":"message","role":"assistant","content":[{"type":"output_text","text":"half"}]}],
			"usage":{"input_tokens":10,"output_tokens":5,"output_tokens_details":{"reasoning_tokens":3}}}`))
	})
	a := attempt("gpt-5", hello())
	a.Format = "openai-responses"
	a.Session = "resp_prev"
	resp, err := p.Complete(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains((*bodies)[0], `"previous_response_id":"resp_prev"`) {
		t.Fatalf("body = %s", (*bodies)[0])
	}
	if resp.Session != "resp_9" {
		t.Fatalf("session = %q: the response id is the next turn's handle", resp.Session)
	}
	th, ok := resp.Choices[0].Message.Content[0].(*llm.Thinking)
	if !ok || th.Text != "thought" || th.Signature != "enc" {
		t.Fatalf("reasoning = %+v", resp.Choices[0].Message.Content[0])
	}
	if resp.Choices[0].Stop != llm.StopLength {
		t.Fatalf("stop = %q: an incomplete response is not a finished one", resp.Choices[0].Stop)
	}
	if resp.Usage.Reasoning != 3 || resp.Usage.Completion != 5 {
		t.Fatalf("usage = %+v", resp.Usage)
	}
}

func TestRequestKeepsRefusalAndImages(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c","model":"m","choices":[]}`))
	})
	req := &llm.Request{Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "look"}, &llm.Image{MIME: "image/png", Data: []byte("hi")}}},
		{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Refusal{Text: "no"}}},
	}}
	if _, err := p.Complete(context.Background(), attempt("m", req)); err != nil {
		t.Fatal(err)
	}
	var sent struct {
		Messages []map[string]any `json:"messages"`
	}
	if err := json.Unmarshal([]byte((*bodies)[0]), &sent); err != nil {
		t.Fatal(err)
	}
	parts := sent.Messages[0]["content"].([]any)
	if len(parts) != 2 {
		t.Fatalf("content = %v", parts)
	}
	if sent.Messages[1]["refusal"] != "no" {
		t.Fatalf("refusal lost: %v", sent.Messages[1])
	}
}

func TestModelsAndProbe(t *testing.T) {
	p, _, paths := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"gpt-5","created":1700000000,"owned_by":"openai"},{"id":"gpt-4o"}]}`))
	})
	models, err := p.Models(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 2 || models[0].ID != "gpt-5" || models[0].Owner != "openai" {
		t.Fatalf("models = %+v", models)
	}
	if models[1].Owner != "openai" {
		t.Fatalf("a model with no owner is still served by this provider: %+v", models[1])
	}
	if !strings.HasSuffix((*paths)[0], "/models") {
		t.Fatalf("path = %q", (*paths)[0])
	}
	if err := p.Probe(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestProbeReportsARefusedCredential(t *testing.T) {
	p, _, _ := serve(t, Options{}, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"message":"bad key"}}`))
	})
	err := p.Probe(context.Background())
	if err == nil {
		t.Fatal("a credential the backend refuses is not readiness")
	}
	if llm.AsError(err).Kind != llm.KindAuth {
		t.Fatalf("err = %v", err)
	}
}

func TestResponsesSendsTheToolChoice(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"r","model":"m","status":"completed","output":[]}`))
	})
	for _, tc := range []struct {
		choice *llm.ToolChoice
		want   string
	}{
		{&llm.ToolChoice{Mode: llm.ToolRequired}, `"tool_choice":"required"`},
		{&llm.ToolChoice{Mode: llm.ToolNone}, `"tool_choice":"none"`},
		{&llm.ToolChoice{Mode: llm.ToolSpecific, Name: "f"}, `"tool_choice":{"name":"f","type":"function"}`},
	} {
		a := attempt("m", &llm.Request{
			Model:      "m",
			Messages:   []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}},
			Tools:      []llm.Tool{{Name: "f"}},
			ToolChoice: tc.choice,
		})
		a.Format = "openai-responses"
		if _, err := p.Complete(context.Background(), a); err != nil {
			t.Fatal(err)
		}
		if got := (*bodies)[len(*bodies)-1]; !strings.Contains(got, tc.want) {
			t.Errorf("body is missing %s:\n%s", tc.want, got)
		}
	}
}

func TestResponsesForwardsAnUnmodelledField(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"r","model":"m","status":"completed","output":[]}`))
	})
	a := attempt("m", &llm.Request{
		Model:     "m",
		Messages:  []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}},
		Extra:     map[string]json.RawMessage{"store": json.RawMessage(`false`)},
		ExtraFrom: "openai-responses",
	})
	a.Format = "openai-responses"
	if _, err := p.Complete(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	if got := (*bodies)[len(*bodies)-1]; !strings.Contains(got, `"store":false`) {
		t.Fatalf("a caller asking not to have its prompt retained was not asking anything:\n%s", got)
	}
}

func TestStreamedToolFragmentsWithoutAnIndexStayApart(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range []string{
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"id":"1","function":{"name":"f","arguments":""}}]}}]}`,
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"{\"a\":1}"}}]}}]}`,
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"id":"2","function":{"name":"g","arguments":""}}]}}]}`,
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"{\"b\":2}"}}]}}]}`,
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
			`[DONE]`,
		} {
			_, _ = w.Write([]byte("data: " + ev + "\n\n"))
		}
	})
	s, err := p.Stream(context.Background(), attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}}))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	args := map[int]string{}
	names := map[int]string{}
	for f := range s.Frames() {
		for _, part := range f.Delta {
			if tu, ok := part.(*llm.ToolUse); ok {
				i := 0
				if tu.Index != nil {
					i = *tu.Index
				}
				args[i] += string(tu.Args)
				if tu.Name != "" {
					names[i] = tu.Name
				}
			}
		}
	}
	if names[0] != "f" || args[0] != `{"a":1}` {
		t.Errorf("call 0 = %q %q", names[0], args[0])
	}
	if names[1] != "g" || args[1] != `{"b":2}` {
		t.Errorf("call 1 = %q %q", names[1], args[1])
	}
}

func TestAStreamFrameCarryingAWholeMessageIsRead(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range []string{
			`{"id":"c","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"whole"},"finish_reason":"stop"}]}`,
			`[DONE]`,
		} {
			_, _ = w.Write([]byte("data: " + ev + "\n\n"))
		}
	})
	s, err := p.Stream(context.Background(), attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}}))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	stopped := false
	for f := range s.Frames() {
		for _, part := range f.Delta {
			if tx, ok := part.(*llm.Text); ok {
				text.WriteString(tx.Text)
			}
		}
		if f.Stop != llm.StopNone {
			stopped = true
		}
	}
	if text.String() != "whole" {
		t.Errorf("text = %q: the frame carried the answer and it was dropped", text.String())
	}
	if !stopped {
		t.Error("the finish reason was lost with it")
	}
}

func TestARepeatedToolIDContinuesTheSameCall(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range []string{
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_1","function":{"name":"f","arguments":"{\"a\":"}}]}}]}`,
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_1","function":{"arguments":"1}"}}]}}]}`,
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_2","function":{"name":"g","arguments":"{}"}}]}}]}`,
			`{"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
			`[DONE]`,
		} {
			_, _ = w.Write([]byte("data: " + ev + "\n\n"))
		}
	})
	s, err := p.Stream(context.Background(), attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}}))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	args := map[int]string{}
	for f := range s.Frames() {
		for _, part := range f.Delta {
			if tu, ok := part.(*llm.ToolUse); ok && tu.Index != nil {
				args[*tu.Index] += string(tu.Args)
			}
		}
	}
	if len(args) != 2 {
		t.Fatalf("calls = %d: %v", len(args), args)
	}
	if args[0] != `{"a":1}` || args[1] != `{}` {
		t.Fatalf("arguments = %v", args)
	}
}

func TestTheBackendsOwnTimestampSurvives(t *testing.T) {
	p, _, _ := serve(t, Options{}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c1","model":"m","created":1709528767,
			"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`))
	})
	resp, err := p.Complete(context.Background(), attempt("m", hello()))
	if err != nil {
		t.Fatal(err)
	}
	if got := resp.Created.UTC().Unix(); got != 1709528767 {
		t.Fatalf("created = %d: the backend said when it made this", got)
	}

	quiet, _, _ := serve(t, Options{}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c1","model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`))
	})
	resp, err = quiet.Complete(context.Background(), attempt("m", hello()))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Created.IsZero() {
		t.Fatal("a backend that said nothing still needs a stamp")
	}
}

func TestTheServedTierReachesTheLedger(t *testing.T) {
	p, _, _ := serve(t, Options{}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c1","model":"m","service_tier":"flex",
			"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":3,"completion_tokens":1}}`))
	})
	resp, err := p.Complete(context.Background(), attempt("m", hello()))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Usage.Tier != "flex" {
		t.Fatalf("tier = %q: the backend said which one it served under", resp.Usage.Tier)
	}
}

func TestAFlatteningNamesTheBackendThatDidIt(t *testing.T) {
	p, _, _ := serve(t, Options{ID: "up"}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c1","model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`))
	})
	req := &llm.Request{Messages: []llm.Message{
		{Role: llm.RoleAssistant, Content: []llm.Part{&llm.ToolUse{ID: "t1", Name: "f"}}},
		{Role: llm.RoleUser, Content: []llm.Part{&llm.ToolResult{
			ID: "t1", Content: []llm.Part{&llm.Text{Text: "ok"}, &llm.Image{MIME: "image/png", Data: []byte("x")}},
		}}},
	}}
	resp, err := p.Complete(context.Background(), attempt("m", req))
	if err != nil {
		t.Fatal(err)
	}
	named := false
	for _, d := range resp.Diagnostics {
		if d.Code == llm.DropImage {
			named = d.Provider == "up"
		}
	}
	if !named {
		t.Fatalf("diagnostics = %+v: a loss with no backend on it names nothing", resp.Diagnostics)
	}
}

// Fields beside the answer are a fact about the backend, and a fact is said
// once. Saying it on every chunk puts a copy in the ledger row for every token
// of the answer.
func TestFieldsBesideTheAnswerAreSaidOnceAStream(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		chunk := `{"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"x"},"logprobs":{"content":[]}}]}`
		for range 200 {
			_, _ = w.Write([]byte("data: " + chunk + "\n\n"))
		}
		_, _ = w.Write([]byte(`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	s, err := p.Stream(context.Background(), attempt("m", hello()))
	if err != nil {
		t.Fatal(err)
	}
	// Drained the way the proxy drains it, so what is counted is what reaches
	// the ledger rather than what a fold of it happens to hold.
	for range s.Frames() {
	}
	var said int
	for _, d := range s.Diagnostics() {
		if d.Code == llm.DropExtraField {
			said++
		}
	}
	if said != 1 {
		t.Errorf("the backend's decoration was reported %d times for one stream", said)
	}
}

// The Anthropic and Gemini wires carry a tool result inside a user turn, and
// this endpoint takes one as a tool message of its own. A turn that held
// nothing else must not follow it empty, read as the user saying nothing, and
// one that held more still follows with the rest. Regression test for
// r4-seam-4.
func TestAToolResultInAUserTurnLeavesNoEmptyTurnBehind(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	})
	result := &llm.ToolResult{ID: "c1", Content: []llm.Part{&llm.Text{Text: "20C"}}}
	for name, c := range map[string]struct {
		last  []llm.Part
		roles []string
	}{
		"alone":                        {[]llm.Part{result}, []string{"user", "assistant", "tool"}},
		"beside the user's next words": {[]llm.Part{result, &llm.Text{Text: "and tomorrow?"}}, []string{"user", "assistant", "tool", "user"}},
	} {
		req := &llm.Request{Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "weather?"}}},
			{Role: llm.RoleAssistant, Content: []llm.Part{&llm.ToolUse{ID: "c1", Name: "get_weather", Args: json.RawMessage(`{}`)}}},
			{Role: llm.RoleUser, Content: c.last},
		}}
		if _, err := p.Complete(context.Background(), attempt("m", req)); err != nil {
			t.Fatal(err)
		}
		body := (*bodies)[len(*bodies)-1]
		var sent struct {
			Messages []struct {
				Role string `json:"role"`
			} `json:"messages"`
		}
		if err := json.Unmarshal([]byte(body), &sent); err != nil {
			t.Fatal(err)
		}
		var roles []string
		for _, m := range sent.Messages {
			roles = append(roles, m.Role)
		}
		if strings.Join(roles, ",") != strings.Join(c.roles, ",") {
			t.Errorf("%s: body = %s: roles %v, want %v", name, body, roles, c.roles)
		}
	}
}

func TestOnlyOpenAIsOwnEndpointNamesTheImageTypesItReads(t *testing.T) {
	own, err := New(Options{APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	if types := own.Capabilities().ImageTypes; len(types) != 4 {
		t.Errorf("image types = %v: OpenAI reads four", types)
	}
	other, err := New(Options{APIKey: "k", BaseURL: "http://127.0.0.1:8000/v1"})
	if err != nil {
		t.Fatal(err)
	}
	if types := other.Capabilities().ImageTypes; types != nil {
		t.Errorf("image types = %v: a compatible backend says for itself what it reads", types)
	}
}

func TestAnImageURLCarriesTheTypeItWasSentAs(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c","model":"m","choices":[]}`))
	})
	req := &llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{
		&llm.Image{MIME: "image/JPG", Data: []byte("x")},
		&llm.Image{Data: []byte("GIF89a")},
	}}}}
	if _, err := p.Complete(context.Background(), attempt("m", req)); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"data:image/jpeg;base64,", "data:image/gif;base64,"} {
		if !strings.Contains((*bodies)[0], want) {
			t.Errorf("body = %s: want %s", (*bodies)[0], want)
		}
	}
}

func TestAFileWithNothingInItIsNamedOnResponses(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"r","object":"response","model":"m","status":"completed","output":[]}`))
	})
	a := attempt("m", &llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{
		&llm.Text{Text: "read"}, &llm.File{MIME: "application/pdf", Name: "Spec.pdf"},
	}}}})
	a.Format = "openai-responses"
	resp, err := p.Complete(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains((*bodies)[0], "input_file") || !resp.Diagnostics.Has(llm.DropFile) {
		t.Fatalf("diagnostics = %v, body = %s: an empty file went without a word", resp.Diagnostics.Codes(), (*bodies)[0])
	}
}

func TestAFileChatCompletionsCannotTakeSaysWhy(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	})
	for _, c := range []struct {
		file *llm.File
		why  string
	}{
		{&llm.File{MIME: "application/pdf"}, "neither bytes nor an address"},
		{&llm.File{MIME: "application/pdf", URL: "https://leelsey.com/a.pdf"}, "came as an address"},
	} {
		resp, err := p.Complete(context.Background(), attempt("m", &llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{
			&llm.Text{Text: "read"}, c.file,
		}}}}))
		if err != nil {
			t.Fatal(err)
		}
		var said string
		for _, d := range resp.Diagnostics {
			if d.Code == llm.DropFile {
				said = d.Detail
			}
		}
		if !strings.Contains(said, c.why) {
			t.Errorf("file %+v: said %q, want %q", c.file, said, c.why)
		}
	}
}

// A message spelled twice in one answer is read as a struct is, so what the
// second does not say the first still does.
func TestAMessageSpelledTwiceKeepsWhatTheSecondLeavesOut(t *testing.T) {
	var m chatMessageOut
	if err := json.Unmarshal([]byte(`{"message":{"role":"assistant","content":"hello","x":1},"message":{"role":"assistant","y":2}}`), &struct {
		Message *chatMessageOut `json:"message"`
	}{&m}); err != nil {
		t.Fatal(err)
	}
	if m.Content == nil || len(m.extra) != 2 {
		t.Fatalf("message = %+v: the first spelling's content and fields went", m)
	}
	var c responsesContent
	if err := json.Unmarshal([]byte(`{"part":{"type":"output_text","text":"hello"},"part":{"type":"output_text","annotations":[]}}`), &struct {
		Part *responsesContent `json:"part"`
	}{&c}); err != nil {
		t.Fatal(err)
	}
	if c.Text != "hello" {
		t.Fatalf("part = %+v: the first spelling's text went", c)
	}
}

// An item that closes with a great many parts costs what its parts do.
func TestAnItemOfManyPartsClosesInTimeItsPartsTake(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	var item responsesItem
	item.ID, item.Type = "msg_1", "message"
	for range 40000 {
		item.Content = append(item.Content, responsesContent{Type: "output_text", Text: "abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklm"})
	}
	start := time.Now()
	f := (&responsesParser{}).tail(item)
	if took := time.Since(start); took > time.Second || f == nil {
		t.Fatalf("took %v: each part copied the text so far", took)
	}
}

// A message spelled many times over is read at the cost of its spellings.
func TestAMessageSpelledManyTimesIsReadInTimeItsSpellingsTake(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	var b strings.Builder
	b.WriteString(`{"message":{"role":"assistant","content":"hi"}`)
	for i := range 40000 {
		fmt.Fprintf(&b, `,"message":{"k%d":1}`, i)
	}
	b.WriteString(`}`)
	var m chatMessageOut
	start := time.Now()
	if err := json.Unmarshal([]byte(b.String()), &struct {
		Message *chatMessageOut `json:"message"`
	}{&m}); err != nil {
		t.Fatal(err)
	}
	if took := time.Since(start); took > 2*time.Second || len(m.extra) != 40000 {
		t.Fatalf("took %v for %d fields: each spelling copied all before it", took, len(m.extra))
	}
}

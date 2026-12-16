// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package ollama

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
)

func serve(t *testing.T, h http.HandlerFunc) (*Provider, *[]string) {
	t.Helper()
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(b))
		h(w, r)
	}))
	t.Cleanup(srv.Close)
	p, err := New(Options{BaseURL: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	return p, &bodies
}

func attempt(req *llm.Request) *llm.Attempt {
	return &llm.Attempt{Request: req, Model: "llama3.1:8b", Recorder: llm.NopRecorder{}}
}

func hello() *llm.Request {
	return &llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}}
}

func TestStreamCountersBecomeUsage(t *testing.T) {
	p, _ := serve(t, func(w http.ResponseWriter, r *http.Request) {
		for _, line := range []string{
			`{"model":"llama3.1:8b","message":{"role":"assistant","content":"he"},"done":false}`,
			`{"model":"llama3.1:8b","message":{"role":"assistant","content":"llo"},"done":false}`,
			`{"model":"llama3.1:8b","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":18,"eval_count":6,"total_duration":2000000}`,
		} {
			_, _ = w.Write([]byte(line + "\n"))
		}
	})
	s, err := p.Stream(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := wirecore.Fold(s, wirecore.FoldOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if llm.TextOf(resp.Choices[0].Message.Content) != "hello" {
		t.Fatalf("content = %q", llm.TextOf(resp.Choices[0].Message.Content))
	}
	if resp.Usage.Prompt != 18 || resp.Usage.Completion != 6 || resp.Usage.DurationMS != 2 {
		t.Fatalf("usage = %+v", resp.Usage)
	}
	if resp.Choices[0].Stop != llm.StopEnd {
		t.Fatalf("stop = %q", resp.Choices[0].Stop)
	}
}

func TestToolCallsAndThinkingSurvive(t *testing.T) {
	p, bodies := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"","thinking":"hmm",
			"tool_calls":[{"function":{"name":"f","arguments":{"a":1}}}]},"done":true,"done_reason":"stop",
			"prompt_eval_count":5,"eval_count":2}`))
	})
	req := hello()
	req.Thinking = &llm.ThinkingConfig{Enabled: true}
	resp, err := p.Complete(context.Background(), attempt(req))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains((*bodies)[0], `"think":true`) {
		t.Fatalf("body = %s", (*bodies)[0])
	}
	parts := resp.Choices[0].Message.Content
	if th, ok := parts[0].(*llm.Thinking); !ok || th.Text != "hmm" {
		t.Fatalf("thinking = %+v", parts[0])
	}
	tu := llm.ToolUses(parts)
	if len(tu) != 1 || tu[0].Name != "f" {
		t.Fatalf("tool call = %+v", tu)
	}
	if resp.Choices[0].Stop != llm.StopToolUse {
		t.Fatalf("stop = %q: a turn that called a tool did not merely stop", resp.Choices[0].Stop)
	}
}

func TestMalformedFrameIsAnError(t *testing.T) {
	p, _ := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("{\"model\":\"m\",\"message\":{\"content\":\"ok\"}}\nnot json\n"))
	})
	s, err := p.Stream(context.Background(), attempt(hello()))
	if err != nil {
		t.Fatal(err)
	}
	_, ferr := wirecore.Fold(s, wirecore.FoldOptions{})
	if ferr == nil {
		t.Fatal("a frame that cannot be parsed must not be skipped in silence")
	}
}

func TestTheBackendsOwnTimestampSurvives(t *testing.T) {
	p, _ := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model":"m","created_at":"2024-03-04T05:06:07Z","done":true,
			"done_reason":"stop","message":{"role":"assistant","content":"hi"},
			"prompt_eval_count":1,"eval_count":1}`))
	})
	resp, err := p.Complete(context.Background(), attempt(&llm.Request{
		Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}},
	}))
	if err != nil {
		t.Fatal(err)
	}
	if got := resp.Created.UTC().Format(time.RFC3339); got != "2024-03-04T05:06:07Z" {
		t.Fatalf("created = %s: the backend said when it made this", got)
	}

	quiet, _ := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model":"m","done":true,"done_reason":"stop",
			"message":{"role":"assistant","content":"hi"}}`))
	})
	resp, err = quiet.Complete(context.Background(), attempt(&llm.Request{
		Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}},
	}))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Created.IsZero() {
		t.Fatal("a backend that said nothing still needs a stamp")
	}
}

// The Anthropic and Gemini wires carry a tool result inside a user turn, and
// this backend takes one only as a tool message of its own. The result must
// reach it as one, named by the tool it answers, and the user turn that held
// nothing else must not reach it empty. Regression test for r4-prov-4.
func TestAToolResultInAUserTurnReachesTheBackend(t *testing.T) {
	p, bodies := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`))
	})
	result := &llm.ToolResult{ID: "c1", Content: []llm.Part{&llm.Text{Text: "20C"}}}
	for name, c := range map[string]struct {
		last []llm.Part
		want []map[string]string
	}{
		"alone": {[]llm.Part{result}, []map[string]string{
			{"role": "tool", "tool_name": "get_weather", "content": "20C"},
		}},
		"beside the user's next words": {[]llm.Part{result, &llm.Text{Text: "and tomorrow?"}}, []map[string]string{
			{"role": "tool", "tool_name": "get_weather", "content": "20C"},
			{"role": "user", "content": "and tomorrow?"},
		}},
	} {
		req := hello()
		req.Messages = []llm.Message{
			{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "weather?"}}},
			{Role: llm.RoleAssistant, Content: []llm.Part{&llm.ToolUse{ID: "c1", Name: "get_weather", Args: json.RawMessage(`{}`)}}},
			{Role: llm.RoleUser, Content: c.last},
		}
		if _, err := p.Complete(context.Background(), attempt(req)); err != nil {
			t.Fatal(err)
		}
		body := (*bodies)[len(*bodies)-1]
		var sent struct {
			Messages []map[string]any `json:"messages"`
		}
		if err := json.Unmarshal([]byte(body), &sent); err != nil {
			t.Fatal(err)
		}
		if len(sent.Messages) != 2+len(c.want) {
			t.Errorf("%s: body = %s: want the tool loop and %d more messages", name, body, len(c.want))
			continue
		}
		for i, want := range c.want {
			got := sent.Messages[2+i]
			for k, v := range want {
				if got[k] != v {
					t.Errorf("%s: message %d = %v, want %s %q", name, 2+i, got, k, v)
				}
			}
		}
	}
}

// A call keeps the id this backend gave it, and a call and its result go back
// to it under the id they share.
// A client hands back the calls of every answer in its conversation together,
// so two answers each calling one tool without an id do not give it one twice.
func TestTwoAnswersCallingOneToolGiveItIDsOfTheirOwn(t *testing.T) {
	p, _ := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"",
			"tool_calls":[{"function":{"name":"f","arguments":{}}}]},"done":true,"done_reason":"stop"}`))
	})
	var ids []string
	for range 2 {
		resp, err := p.Complete(context.Background(), attempt(hello()))
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, llm.ToolUses(resp.Choices[0].Message.Content)[0].ID)
	}
	if ids[0] == ids[1] {
		t.Fatalf("both answers' calls are %q", ids[0])
	}
}

func TestACallsIDTravelsBothWays(t *testing.T) {
	p, bodies := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"",
			"tool_calls":[{"id":"call_x7","function":{"name":"f","arguments":{"a":1}}}]},"done":true,"done_reason":"stop"}`))
	})
	req := hello()
	req.Messages = append(req.Messages,
		llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{&llm.ToolUse{ID: "call_abc", Name: "f", Args: json.RawMessage(`{}`)}}},
		llm.Message{Role: llm.RoleTool, Content: []llm.Part{&llm.ToolResult{ID: "call_abc", Name: "f", Content: []llm.Part{&llm.Text{Text: "42"}}}}},
	)
	resp, err := p.Complete(context.Background(), attempt(req))
	if err != nil {
		t.Fatal(err)
	}
	if tu := llm.ToolUses(resp.Choices[0].Message.Content); len(tu) != 1 || tu[0].ID != "call_x7" {
		t.Fatalf("calls = %+v: the backend named its call", tu)
	}
	var sent struct {
		Messages []struct {
			ToolCalls []struct {
				ID string `json:"id"`
			} `json:"tool_calls"`
			ToolCallID string `json:"tool_call_id"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte((*bodies)[0]), &sent); err != nil {
		t.Fatal(err)
	}
	if len(sent.Messages) != 3 || len(sent.Messages[1].ToolCalls) != 1 ||
		sent.Messages[1].ToolCalls[0].ID != "call_abc" || sent.Messages[2].ToolCallID != "call_abc" {
		t.Fatalf("body = %s: the call and its result did not go under the id they share", (*bodies)[0])
	}
}

// The images a tool's result holds ride its tool message, which takes them as
// any message does, and what it cannot take is named.
func TestAResultsImagesRideItsToolMessage(t *testing.T) {
	p, bodies := serve(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`))
	})
	req := hello()
	req.Messages = append(req.Messages,
		llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{&llm.ToolUse{ID: "c1", Name: "screenshot", Args: json.RawMessage(`{}`)}}},
		llm.Message{Role: llm.RoleTool, Content: []llm.Part{&llm.ToolResult{ID: "c1", Name: "screenshot", Content: []llm.Part{
			&llm.Text{Text: "here"}, &llm.Image{MIME: "image/png", Data: []byte("hi")}, &llm.Image{URL: "https://leelsey.com/a.png"},
		}}}},
	)
	resp, err := p.Complete(context.Background(), attempt(req))
	if err != nil {
		t.Fatal(err)
	}
	var sent struct {
		Messages []struct {
			Content string   `json:"content"`
			Images  []string `json:"images"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte((*bodies)[0]), &sent); err != nil {
		t.Fatal(err)
	}
	if len(sent.Messages) != 3 || sent.Messages[2].Content != "here" || len(sent.Messages[2].Images) != 1 || sent.Messages[2].Images[0] != "aGk=" {
		t.Fatalf("body = %s: the result's image did not ride its message", (*bodies)[0])
	}
	if lost := resp.Diagnostics.Find(llm.DropImage); len(lost) != 1 {
		t.Fatalf("diagnostics = %+v: an image held by its address went without a word", resp.Diagnostics)
	}
}

// Reasoning read from an effort alone switches nothing on, since whether the
// model thinks cannot be told here and one that does not refuses to be asked,
// and the effort that went unsent is named. Asked for itself, it is sent.
func TestReasoningAnEffortImpliesIsLeftToTheModel(t *testing.T) {
	for _, implied := range []bool{true, false} {
		p, bodies := serve(t, func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"ok"},"done":true}`))
		})
		req := hello()
		req.Effort = "high"
		req.Thinking = &llm.ThinkingConfig{Enabled: true, Implied: implied}
		var diags llm.Diagnostics
		a := attempt(req)
		a.Recorder = &diags
		resp, err := p.Complete(context.Background(), a)
		if err != nil {
			t.Fatal(err)
		}
		diags = append(diags, resp.Diagnostics...)
		sent := strings.Contains((*bodies)[0], `"think"`)
		noted := false
		for _, d := range diags {
			noted = noted || d.Field == "reasoning_effort"
		}
		if sent == implied || noted != implied {
			t.Errorf("implied %v: body = %s, effort noted %v", implied, (*bodies)[0], noted)
		}
	}
}

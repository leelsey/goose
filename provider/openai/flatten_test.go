// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/leelsey/goose/internal/race"
	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
)

func TestAFlattenedToolResultIsReported(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	})
	req := &llm.Request{
		Model: "m",
		Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "look"}}},
			{Role: llm.RoleAssistant, Content: []llm.Part{&llm.ToolUse{ID: "1", Name: "shot"}}},
			{Role: llm.RoleTool, Content: []llm.Part{&llm.ToolResult{ID: "1", Content: []llm.Part{
				&llm.Text{Text: "here"},
				&llm.Image{MIME: "image/png", Data: []byte{1, 2, 3}},
			}}}},
		},
	}
	resp, err := p.Complete(context.Background(), attempt("m", req))
	if err != nil {
		t.Fatal(err)
	}
	if !resp.Diagnostics.Has(llm.DropImage) {
		t.Fatalf("diagnostics = %v: the image inside the tool result went unreported", resp.Diagnostics.Codes())
	}
}

func TestTheStreamedResponseIDIsTheBackendsOwn(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range []string{
			`{"type":"response.created","response":{"id":"resp_real","model":"m","status":"in_progress"}}`,
			`{"type":"response.output_text.delta","delta":"hi"}`,
			`{"type":"response.completed","response":{"id":"resp_real","model":"m","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}`,
		} {
			_, _ = w.Write([]byte("data: " + ev + "\n\n"))
		}
	})
	a := attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}})
	a.Format = "openai-responses"
	s, err := p.Stream(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	if got := s.Meta().ID; got != "resp_real" {
		t.Fatalf("id = %q, want the backend's own before the first frame is written", got)
	}
	if got := s.Meta().Session; got != "resp_real" {
		t.Fatalf("session = %q", got)
	}
	var text strings.Builder
	for f := range s.Frames() {
		for _, part := range f.Delta {
			if tx, ok := part.(*llm.Text); ok {
				text.WriteString(tx.Text)
			}
		}
	}
	if text.String() != "hi" {
		t.Fatalf("text = %q", text.String())
	}
}

func TestAGeneratedImageIsReadOffTheAnswer(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"resp_1","model":"gpt-image-1","status":"completed","output":[
			{"type":"image_generation_call","id":"ig_1","status":"completed","result":"AQID","output_format":"png","revised_prompt":"a goose"}]}`))
	})
	a := attempt("gpt-image-1", &llm.Request{Model: "gpt-image-1", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "draw"}}},
	}})
	a.Format = "openai-responses"
	resp, err := p.Complete(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	img, ok := resp.Choices[0].Message.Content[0].(*llm.Image)
	if !ok {
		t.Fatalf("content = %T", resp.Choices[0].Message.Content[0])
	}
	if string(img.Data) != "\x01\x02\x03" || img.MIME != "image/png" || img.Prompt != "a goose" {
		t.Fatalf("image = %+v", img)
	}
}

func TestStreamedImagePreviewsAreWholeRenderings(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range []string{
			`{"type":"response.created","response":{"id":"resp_1","model":"gpt-image-1","status":"in_progress"}}`,
			`{"type":"response.image_generation_call.partial_image","item_id":"ig_1","partial_image_index":0,"partial_image_b64":"AQ==","output_format":"png"}`,
			`{"type":"response.output_item.done","item":{"type":"image_generation_call","id":"ig_1","result":"AQID","output_format":"png","revised_prompt":"a goose"}}`,
			`{"type":"response.completed","response":{"id":"resp_1","model":"gpt-image-1","status":"completed"}}`,
		} {
			_, _ = w.Write([]byte("data: " + ev + "\n\n"))
		}
	})
	a := attempt("gpt-image-1", &llm.Request{Model: "gpt-image-1", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "draw"}}},
	}})
	a.Format = "openai-responses"
	s, err := p.Stream(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var seen []*llm.Image
	for f := range s.Frames() {
		for _, part := range f.Delta {
			if img, ok := part.(*llm.Image); ok {
				seen = append(seen, img)
			}
		}
	}
	if len(seen) != 2 {
		t.Fatalf("images = %d, want a preview and the finished one", len(seen))
	}
	if !seen[0].Partial || string(seen[0].Data) != "\x01" {
		t.Errorf("preview = %+v", seen[0])
	}
	if seen[1].Partial || string(seen[1].Data) != "\x01\x02\x03" || seen[1].Prompt != "a goose" {
		t.Errorf("finished = %+v", seen[1])
	}
}

func TestAnImageOnlyModelIsRefusedByAFormatThatCannotCarryOne(t *testing.T) {
	p, bodies, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		t.Error("the backend was asked for an answer the client could not read")
	})
	a := attempt("gpt-image-1", &llm.Request{Model: "gpt-image-1", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "draw"}}},
	}})
	a.Format = "openai"
	a.Renders = llm.Renders{ToolCalls: true, Candidates: 128}
	_, err := p.Complete(context.Background(), a)
	if err == nil {
		t.Fatal("the call was made")
	}
	e := llm.AsError(err)
	if e.Kind != llm.KindUnsupported || e.Sent {
		t.Fatalf("error = %+v: nothing left the process, so nothing was billed", e)
	}
	if !strings.Contains(e.Message, "/v1/responses") {
		t.Errorf("the refusal must name the endpoint that serves it: %s", e.Message)
	}
	if len(*bodies) != 0 {
		t.Errorf("requests = %d", len(*bodies))
	}

	a.Format = "openai-responses"
	a.Renders = llm.Renders{ToolCalls: true, Images: true, Candidates: 1}
	if err := p.guardImageOnly(a); err != nil {
		t.Fatalf("the wire that has an item for it was refused: %v", err)
	}
}

func TestAnUnmodelledOutputItemIsCarriedOnBothPaths(t *testing.T) {
	const item = `{"type":"web_search_call","id":"ws_1","status":"completed"}`

	unary, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"r","model":"m","status":"completed","output":[` + item + `]}`))
	})
	a := attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}})
	a.Format = "openai-responses"
	resp, err := unary.Complete(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	if !hasRaw(resp.Choices[0].Message.Content, "web_search_call") {
		t.Fatalf("unary dropped it: %+v", resp.Choices[0].Message.Content)
	}

	streamed, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range []string{
			`{"type":"response.created","response":{"id":"r","model":"m","status":"in_progress"}}`,
			`{"type":"response.output_item.done","item":` + item + `}`,
			`{"type":"response.completed","response":{"id":"r","model":"m","status":"completed"}}`,
		} {
			_, _ = w.Write([]byte("data: " + e + "\n\n"))
		}
	})
	b := attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}})
	b.Format = "openai-responses"
	s, err := streamed.Stream(context.Background(), b)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var got []llm.Part
	for f := range s.Frames() {
		got = append(got, f.Delta...)
	}
	if !hasRaw(got, "web_search_call") {
		t.Fatalf("the stream dropped it: %+v", got)
	}
}

func hasRaw(parts []llm.Part, kind string) bool {
	for _, p := range parts {
		if r, ok := p.(*llm.Raw); ok && r.Type == kind {
			return true
		}
	}
	return false
}

func TestAStreamedReasoningSignatureIsRead(t *testing.T) {
	p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range []string{
			`{"type":"response.created","response":{"id":"r","model":"m","status":"in_progress"}}`,
			`{"type":"response.reasoning_summary_text.delta","delta":"because"}`,
			`{"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","encrypted_content":"sig"}}`,
			`{"type":"response.completed","response":{"id":"r","model":"m","status":"completed"}}`,
		} {
			_, _ = w.Write([]byte("data: " + ev + "\n\n"))
		}
	})
	a := attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
	}})
	a.Format = "openai-responses"
	s, err := p.Stream(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var signature, text string
	for f := range s.Frames() {
		for _, part := range f.Delta {
			if th, ok := part.(*llm.Thinking); ok {
				text += th.Text
				if th.Signature != "" {
					signature = th.Signature
				}
			}
		}
	}
	if text != "because" || signature != "sig" {
		t.Fatalf("thinking = %q signature = %q", text, signature)
	}
}

func TestAMessageDeliveredWholeIsNotAnEmptyAnswer(t *testing.T) {
	for name, events := range map[string][]string{
		"nothing streamed": {
			`{"type":"response.created","response":{"id":"r","model":"m","status":"in_progress"}}`,
			`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1","role":"assistant"}}`,
			`{"type":"response.output_item.done","item":{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"hello there"}]}}`,
			`{"type":"response.completed","response":{"id":"r","model":"m","status":"completed"}}`,
		},
		"half streamed": {
			`{"type":"response.created","response":{"id":"r","model":"m","status":"in_progress"}}`,
			`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1","role":"assistant"}}`,
			`{"type":"response.output_text.delta","item_id":"msg_1","delta":"hello"}`,
			`{"type":"response.output_item.done","item":{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"hello there"}]}}`,
			`{"type":"response.completed","response":{"id":"r","model":"m","status":"completed"}}`,
		},
		"all streamed": {
			`{"type":"response.created","response":{"id":"r","model":"m","status":"in_progress"}}`,
			`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1","role":"assistant"}}`,
			`{"type":"response.output_text.delta","item_id":"msg_1","delta":"hello there"}`,
			`{"type":"response.output_item.done","item":{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"hello there"}]}}`,
			`{"type":"response.completed","response":{"id":"r","model":"m","status":"completed"}}`,
		},
	} {
		p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, ev := range events {
				_, _ = w.Write([]byte("data: " + ev + "\n\n"))
			}
		})
		a := attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
		}})
		a.Format = "openai-responses"
		s, err := p.Stream(context.Background(), a)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Prime(); err != nil {
			t.Fatal(err)
		}
		var text strings.Builder
		for f := range s.Frames() {
			for _, part := range f.Delta {
				if tx, ok := part.(*llm.Text); ok {
					text.WriteString(tx.Text)
				}
			}
		}
		s.Close()
		if got := text.String(); got != "hello there" {
			t.Errorf("%s: text = %q, want the whole answer exactly once", name, got)
		}
	}
}

func TestAFunctionCallDeliveredWholeKeepsItsArguments(t *testing.T) {
	const (
		created   = `{"type":"response.created","response":{"id":"r","model":"m","status":"in_progress"}}`
		added     = `{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"search","arguments":""}}`
		done      = `{"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"search","arguments":"{\"q\":\"goose\"}"}}`
		completed = `{"type":"response.completed","response":{"id":"r","model":"m","status":"completed"}}`
	)
	for name, events := range map[string][]string{
		"nothing streamed": {created, added, done, completed},
		"half streamed": {created, added,
			`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"q\":"}`,
			done, completed},
		"all streamed": {created, added,
			`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"q\":\"goose\"}"}`,
			done, completed},
		"never announced": {created, done, completed},
		"never announced, half streamed": {created,
			`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"q\":"}`,
			done, completed},
		"never announced, all streamed": {created,
			`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"q\":\"goose\"}"}`,
			done, completed},
	} {
		p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, ev := range events {
				_, _ = w.Write([]byte("data: " + ev + "\n\n"))
			}
		})
		a := attempt("m", &llm.Request{Model: "m", Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
		}})
		a.Format = "openai-responses"
		s, err := p.Stream(context.Background(), a)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := wirecore.Fold(s, wirecore.FoldOptions{})
		if err != nil {
			t.Fatal(err)
		}
		tu := llm.ToolUses(resp.Choices[0].Message.Content)
		if len(tu) != 1 || tu[0].ID != "call_1" || tu[0].Name != "search" || string(tu[0].Args) != `{"q":"goose"}` {
			t.Errorf("%s: calls = %+v, want the whole call exactly once", name, tu)
		}
		if resp.Choices[0].Stop != llm.StopToolUse {
			t.Errorf("%s: stop = %q", name, resp.Choices[0].Stop)
		}
	}
}

// Calls a backend never announced are told apart by the items their deltas
// name, so the second does not land on the first, however they interleave.
func TestUnannouncedCallsStreamedTogetherStayApart(t *testing.T) {
	delta := func(item, args string) string {
		b, _ := json.Marshal(map[string]string{"type": "response.function_call_arguments.delta", "item_id": item, "delta": args})
		return string(b)
	}
	done := func(item, call, name, args string) string {
		b, _ := json.Marshal(map[string]any{"type": "response.output_item.done", "item": map[string]string{
			"type": "function_call", "id": item, "call_id": call, "name": name, "arguments": args,
		}})
		return string(b)
	}
	const (
		created   = `{"type":"response.created","response":{"id":"r","model":"m","status":"in_progress"}}`
		completed = `{"type":"response.completed","response":{"id":"r","model":"m","status":"completed"}}`
	)
	for name, events := range map[string][]string{
		"one after the other": {created,
			delta("fc_1", `{"a":1}`), done("fc_1", "call_1", "f", `{"a":1}`),
			delta("fc_2", `{"b":`), done("fc_2", "call_2", "g", `{"b":2}`), completed},
		"interleaved": {created,
			delta("fc_1", `{"a":`), delta("fc_2", `{"b":2}`), done("fc_2", "call_2", "g", `{"b":2}`),
			done("fc_1", "call_1", "f", `{"a":1}`), completed},
	} {
		p, _, _ := serve(t, Options{Dialect: OpenAIDialect()}, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, ev := range events {
				_, _ = w.Write([]byte("data: " + ev + "\n\n"))
			}
		})
		a := attempt("m", hello())
		a.Format = "openai-responses"
		s, err := p.Stream(context.Background(), a)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := wirecore.Fold(s, wirecore.FoldOptions{})
		if err != nil {
			t.Fatal(err)
		}
		got := map[string]string{}
		for _, tu := range llm.ToolUses(resp.Choices[0].Message.Content) {
			got[tu.ID+" "+tu.Name] = string(tu.Args)
		}
		want := map[string]string{"call_1 f": `{"a":1}`, "call_2 g": `{"b":2}`}
		if len(got) != len(want) || got["call_1 f"] != want["call_1 f"] || got["call_2 g"] != want["call_2 g"] {
			t.Errorf("%s: calls = %v, want %v", name, got, want)
		}
	}
}

// A turn joined to the one whose calls it follows keeps what each said: their
// refusals set apart, and a list of parts grown by the later turn's.
func TestAJoinedTurnKeepsWhatEachSaid(t *testing.T) {
	call := &llm.ToolUse{ID: "c1", Name: "w"}
	req := &llm.Request{Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}},
		{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Refusal{Text: "first"}, &llm.Text{Text: "a"}, &llm.Image{URL: "https://leelsey.com/a.png"}, call}},
		{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Refusal{Text: "second"}, &llm.Text{Text: "b"}}},
		{Role: llm.RoleTool, Content: []llm.Part{&llm.ToolResult{ID: "c1", Content: []llm.Part{&llm.Text{Text: "sun"}}}}},
	}}
	out, _ := chatMessages(req, "p", false, false)
	if len(out) != 3 {
		t.Fatalf("sent %d messages: %v", len(out), out)
	}
	if out[1]["refusal"] != "first\n\nsecond" {
		t.Fatalf("refusal = %q: the turns' refusals ran together or one was lost", out[1]["refusal"])
	}
	parts, _ := out[1]["content"].([]any)
	if len(parts) != 3 {
		t.Fatalf("content = %v: a turn's parts were lost in the join", out[1]["content"])
	}
	if first, _ := parts[0].(map[string]any); first["text"] != "a" {
		t.Fatalf("content = %v: the earlier turn's words were not kept first", parts)
	}
	if last, _ := parts[2].(map[string]any); last["text"] != "b" {
		t.Fatalf("content = %v: the later turn's words were not added", parts)
	}
}

// Turns joined to the one whose calls they follow cost what their words do,
// not those words again for every turn, timed against the same turns sent
// apart so a busy machine slows both alike.
func TestTurnsJoinedToOneCostWhatTheirWordsDo(t *testing.T) {
	if race.Enabled {
		t.Skip("what this costs under the race detector is the detector's")
	}
	send := func(calling bool) time.Duration {
		msgs := []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}
		if calling {
			msgs = append(msgs, llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{&llm.ToolUse{ID: "c1", Name: "w"}}})
		}
		for range 100000 {
			msgs = append(msgs, llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Text{Text: "words"}}})
		}
		start := time.Now()
		_, _ = chatMessages(&llm.Request{Messages: msgs}, "p", false, false)
		return time.Since(start)
	}
	if apart, joined := send(false), send(true); joined > 3*apart+250*time.Millisecond {
		t.Fatalf("took %v against %v: each turn copied every word joined before it", joined, apart)
	}
}

// A conversation of which only the instructions survive is not sent: the
// answer would be to the instructions alone. Instructions with no
// conversation behind them are.
func TestOnlyTheInstructionsLeftAreNotSent(t *testing.T) {
	p, err := New(Options{ID: "r", BaseURL: "https://example.invalid", APIKey: "k", Dialect: OpenAIDialect()})
	if err != nil {
		t.Fatal(err)
	}
	system := llm.Message{Role: llm.RoleSystem, Content: []llm.Part{&llm.Text{Text: "be brief"}}}
	lost := llm.Message{Role: llm.RoleUser, Content: []llm.Part{&llm.Raw{Vendor: "anthropic", Type: "x", JSON: []byte(`{"type":"x"}`)}}}
	_, _, err = p.responsesBody(&llm.Attempt{Request: &llm.Request{Model: "m", Messages: []llm.Message{system, lost}}}, false)
	if e := llm.AsError(err); e == nil || e.Kind != llm.KindUnsupported || e.Sent {
		t.Fatalf("err = %v: the instructions were sent as if they were the conversation", err)
	}
	if _, _, err := p.responsesBody(&llm.Attempt{Request: &llm.Request{Model: "m", Messages: []llm.Message{system}}}, false); err != nil {
		t.Fatalf("err = %v: instructions asked of alone were refused", err)
	}
}

// OpenAI's own endpoint is not sent a result whose call the request does not
// hold, which it refuses; a server merely speaking its wire, which may take
// one, still is.
func TestAResultWithNoCallIsRefusedOnlyWhereItWouldBe(t *testing.T) {
	req := &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleTool, Content: []llm.Part{&llm.ToolResult{ID: "call_1", Content: []llm.Part{&llm.Text{Text: "r"}}}}},
	}}
	own, _ := New(Options{ID: "own", BaseURL: "https://api.openai.com/v1", APIKey: "k"})
	if _, _, err := own.chatBody(&llm.Attempt{Request: req}, false); llm.AsError(err) == nil || llm.AsError(err).Kind != llm.KindUnsupported {
		t.Fatalf("err = %v: OpenAI was to be sent a result it refuses", err)
	}
	azure, _ := New(Options{ID: "azure", BaseURL: "https://res.openai.azure.com/openai/v1", APIKey: "k"})
	if _, _, err := azure.chatBody(&llm.Attempt{Request: req}, false); llm.AsError(err) == nil || llm.AsError(err).Kind != llm.KindUnsupported {
		t.Fatalf("err = %v: Azure was to be sent a result it refuses", err)
	}
	lenient, _ := New(Options{ID: "local", BaseURL: "http://localhost:8080/v1", APIKey: "k"})
	if _, _, err := lenient.chatBody(&llm.Attempt{Request: req}, false); err != nil {
		t.Fatalf("err = %v: a server that may take the result was not sent it", err)
	}
}

// OpenAI's own endpoint and Azure's take an assistant turn as text alone, so
// an image or file in one is named and not sent; a server merely speaking the
// chat wire, which may take it, is still sent it.
func TestAssistantMediaIsSentOnlyWhereItIsTaken(t *testing.T) {
	req := &llm.Request{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "draw"}}},
		{Role: llm.RoleAssistant, Content: []llm.Part{
			&llm.Text{Text: "here"},
			&llm.Image{Data: []byte("png"), MIME: "image/png"},
			&llm.File{Data: []byte("%PDF"), MIME: "application/pdf"},
		}},
		{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "thanks"}}},
	}}
	sent := func(body []byte) bool {
		return strings.Contains(string(body), "image_url") || strings.Contains(string(body), "input_image") ||
			strings.Contains(string(body), "file_data")
	}
	dropped := func(diags llm.Diagnostics) int {
		n := 0
		for _, d := range diags {
			if d.Code == llm.DropImage || d.Code == llm.DropFile {
				n++
			}
		}
		return n
	}
	for _, base := range []string{"https://api.openai.com/v1", "https://res.openai.azure.com/openai/v1"} {
		p, _ := New(Options{ID: "p", BaseURL: base, APIKey: "k"})
		body, diags, err := p.chatBody(&llm.Attempt{Request: req}, false)
		if err != nil || sent(body) || dropped(diags) != 2 {
			t.Fatalf("%s chat: err %v, body %s, diags %v", base, err, body, diags)
		}
		body, diags, err = p.responsesBody(&llm.Attempt{Request: req}, false)
		if err != nil || sent(body) || dropped(diags) != 2 {
			t.Fatalf("%s responses: err %v, body %s, diags %v", base, err, body, diags)
		}
	}
	lenient, _ := New(Options{ID: "local", BaseURL: "http://localhost:8080/v1", APIKey: "k"})
	if body, _, err := lenient.chatBody(&llm.Attempt{Request: req}, false); err != nil || !sent(body) {
		t.Fatalf("err %v, body %s: a server that may take the media was not sent it", err, body)
	}
}

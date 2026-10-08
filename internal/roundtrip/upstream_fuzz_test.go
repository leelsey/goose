// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package roundtrip

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/leelsey/goose/internal/awsstream"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/bedrock"
	"github.com/leelsey/goose/provider/google"
	"github.com/leelsey/goose/provider/ollama"
	"github.com/leelsey/goose/provider/openai"
)

// upstream answers every call with whatever body it was last given.
func upstream(t testing.TB, contentType string) (string, func([]byte)) {
	t.Helper()
	var mu sync.Mutex
	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		mu.Lock()
		b := body
		mu.Unlock()
		w.Header().Set("Content-Type", contentType)
		_, _ = w.Write(b)
	}))
	t.Cleanup(srv.Close)
	return srv.URL, func(b []byte) {
		mu.Lock()
		body = b
		mu.Unlock()
	}
}

// drain holds a stream read from whatever the upstream wrote to what every
// stream promises: it ends, and it says why it ended or that it does not know.
func drain(t *testing.T, p llm.Provider, format string, body []byte) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	a := &llm.Attempt{
		Request:  &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}},
		Model:    "m",
		Format:   format,
		Recorder: llm.NopRecorder{},
	}
	s, err := p.Stream(ctx, a)
	if err != nil {
		return
	}
	stopped := false
	for f := range s.Frames() {
		if f.Stop != llm.StopNone {
			stopped = true
		}
	}
	_ = s.Close()
	_ = s.Usage()
	if ctx.Err() != nil {
		t.Fatalf("the stream did not end before its deadline\n from: %q", body)
	}
	if s.Err() == nil && !stopped && !s.Diagnostics().Has(llm.WireNoFinish) {
		t.Fatalf("a stream that never said why it ended read as a whole answer\n from: %q", body)
	}
}

func FuzzAnthropicStreamFromAnyUpstream(f *testing.F) {
	f.Add([]byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"role\":\"assistant\",\"model\":\"m\",\"content\":[],\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"))
	f.Add([]byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"usage\":{\"input_tokens\":3}}}\n\n" +
		"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}\n\n"))
	f.Add([]byte("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"a\\\":\"}}\n\n"))
	url, set := upstream(f, "text/event-stream")
	p, err := anthropic.New(anthropic.Options{ID: "up", BaseURL: url, APIKey: "k"})
	if err != nil {
		f.Fatal(err)
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		set(body)
		drain(t, p, "anthropic", body)
	})
}

func FuzzGoogleStreamFromAnyUpstream(f *testing.F) {
	f.Add([]byte("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"hi\"}]},\"index\":0}]}\n\n" +
		"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\" there\"}]},\"finishReason\":\"STOP\",\"index\":0}],\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":2}}\n\n"))
	f.Add([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"f\",\"args\":{\"a\":1}},\"thoughtSignature\":\"c2ln\"}]},\"finishReason\":\"STOP\"}]}\n\n"))
	f.Add([]byte("data: {\"error\":{\"code\":503,\"message\":\"busy\",\"status\":\"UNAVAILABLE\"}}\n\n"))
	url, set := upstream(f, "text/event-stream")
	p, err := google.New(google.Options{ID: "up", BaseURL: url, APIKey: "k"})
	if err != nil {
		f.Fatal(err)
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		set(body)
		drain(t, p, "google", body)
	})
}

func FuzzOllamaStreamFromAnyUpstream(f *testing.F) {
	f.Add([]byte("{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"hi\"},\"done\":false}\n" +
		"{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\",\"prompt_eval_count\":3,\"eval_count\":2}\n"))
	f.Add([]byte("{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":{\"a\":1}}}]},\"done\":true}\n"))
	f.Add([]byte("{\"error\":\"model not found\"}\n"))
	url, set := upstream(f, "application/x-ndjson")
	p, err := ollama.New(ollama.Options{ID: "up", BaseURL: url})
	if err != nil {
		f.Fatal(err)
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		set(body)
		drain(t, p, "ollama", body)
	})
}

func FuzzResponsesStreamFromAnyUpstream(f *testing.F) {
	f.Add([]byte("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r\",\"model\":\"m\",\"status\":\"in_progress\"}}\n\n" +
		"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"i\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r\",\"status\":\"completed\",\"usage\":{\"input_tokens\":3,\"output_tokens\":2}}}\n\n"))
	f.Add([]byte("event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc\",\"call_id\":\"c\",\"name\":\"f\",\"arguments\":\"\"}}\n\n" +
		"event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc\",\"delta\":\"{}\"}\n\n" +
		"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"x\"}}}\n\n"))
	url, set := upstream(f, "text/event-stream")
	p, err := openai.New(openai.Options{ID: "up", BaseURL: url, APIKey: "k", Dialect: openai.OpenAIDialect()})
	if err != nil {
		f.Fatal(err)
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		set(body)
		drain(t, p, "openai-responses", body)
	})
}

// A Bedrock stream is framed in binary, which a fuzzer seldom writes whole, so
// it writes the events instead, one a line: the event type, a space and its
// payload. A type beginning with ! is sent as an exception.
func FuzzBedrockStreamFromAnyUpstream(f *testing.F) {
	f.Add("messageStart {\"role\":\"assistant\"}\n" +
		"contentBlockDelta {\"contentBlockIndex\":0,\"delta\":{\"text\":\"hi\"}}\n" +
		"contentBlockStop {\"contentBlockIndex\":0}\n" +
		"messageStop {\"stopReason\":\"end_turn\"}\n" +
		"metadata {\"usage\":{\"inputTokens\":3,\"outputTokens\":2}}")
	f.Add("contentBlockStart {\"contentBlockIndex\":0,\"start\":{\"toolUse\":{\"toolUseId\":\"t\",\"name\":\"f\"}}}\n" +
		"contentBlockDelta {\"contentBlockIndex\":0,\"delta\":{\"toolUse\":{\"input\":\"{\\\"a\\\":\"}}}\n" +
		"!throttlingException {\"message\":\"slow down\"}")
	url, set := upstream(f, "application/vnd.amazon.eventstream")
	p, err := bedrock.New(bedrock.Options{ID: "up", Region: "us-east-1", BaseURL: url,
		Credentials: bedrock.StaticCredentials(bedrock.Credentials{AccessKeyID: "AKID", SecretAccessKey: "secret"})})
	if err != nil {
		f.Fatal(err)
	}
	f.Fuzz(func(t *testing.T, events string) {
		var body bytes.Buffer
		for _, line := range strings.Split(events, "\n") {
			name, payload, _ := strings.Cut(line, " ")
			kind := "event"
			if rest, ok := strings.CutPrefix(name, "!"); ok {
				kind, name = "exception", rest
			}
			headers := map[string]string{":message-type": kind, ":event-type": name}
			if kind == "exception" {
				headers = map[string]string{":message-type": kind, ":exception-type": name}
			}
			body.Write(awsstream.Encode(headers, []byte(payload)))
		}
		set(body.Bytes())
		drain(t, p, "", body.Bytes())
	})
}

// An unstreamed Converse answer of any shape is either an answer or a failure.
func FuzzBedrockAnswerFromAnyUpstream(f *testing.F) {
	f.Add([]byte(`{"output":{"message":{"role":"assistant","content":[{"text":"hi"}]}},"stopReason":"end_turn","usage":{"inputTokens":3,"outputTokens":2}}`))
	f.Add([]byte(`{"output":{"message":{"role":"assistant","content":[{"toolUse":{"toolUseId":"t","name":"f","input":{"a":1}}},{"reasoningContent":{"reasoningText":{"text":"why","signature":"s"}}}]}},"stopReason":"tool_use"}`))
	f.Add([]byte(`{"message":"The security token included in the request is invalid."}`))
	url, set := upstream(f, "application/json")
	p, err := bedrock.New(bedrock.Options{ID: "up", Region: "us-east-1", BaseURL: url,
		Credentials: bedrock.StaticCredentials(bedrock.Credentials{AccessKeyID: "AKID", SecretAccessKey: "secret"})})
	if err != nil {
		f.Fatal(err)
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		set(body)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		resp, err := p.Complete(ctx, &llm.Attempt{
			Request:  &llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{&llm.Text{Text: "hi"}}}}},
			Model:    "m",
			Recorder: llm.NopRecorder{},
		})
		if err == nil && (resp == nil || len(resp.Choices) == 0) {
			t.Fatalf("no error and no answer\n from: %q", body)
		}
	})
}

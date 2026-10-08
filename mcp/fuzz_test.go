// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/leelsey/goose/llm"
)

func echoing(t testing.TB) *Manager {
	t.Helper()
	m := NewManager()
	err := m.Serve("goose", Tool{
		Definition: llm.Tool{Name: "echo", Description: "echo", Schema: json.RawMessage(`{"type":"object","properties":{"x":{"type":"string"}}}`)},
		Call: func(ctx context.Context, args json.RawMessage) (*Result, error) {
			Report(ctx, Progress{Done: 1, Total: 2, Message: "half"})
			return &Result{Content: []llm.Part{&llm.Text{Text: string(args)}}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

// The endpoint answers whatever a client sends it, of either era, and returns.
func FuzzServeHTTP(f *testing.F) {
	for _, seed := range []string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"c","version":"1"}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28"}}}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"echo","arguments":{"x":"y"},"_meta":{"progressToken":7}}}`,
		`[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}]`,
		`{"jsonrpc":"2.0","id":4,"method":"server/discover"}`,
		`{"jsonrpc":"2.0","id":5,"method":"subscriptions/listen","params":{}}`,
	} {
		f.Add([]byte(seed), "2026-07-28", "tools/call", "echo")
		f.Add([]byte(seed), "", "", "")
	}
	h := echoing(f).Handler()
	f.Fuzz(func(t *testing.T, body []byte, version, method, name string) {
		r := httptest.NewRequest("POST", "/", bytes.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		r.Header.Set("Accept", "application/json, text/event-stream")
		for k, v := range map[string]string{"MCP-Protocol-Version": version, "Mcp-Method": method, "Mcp-Name": name} {
			if v != "" {
				r.Header.Set(k, v)
			}
		}
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		done := make(chan struct{})
		go func() {
			defer close(done)
			h.ServeHTTP(httptest.NewRecorder(), r.WithContext(ctx))
		}()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatalf("the endpoint held a request past its caller's deadline\n body: %q", body)
		}
	})
}

// The pipe answers whatever a client writes on it and returns when the client
// goes away.
func FuzzServeStdio(f *testing.F) {
	f.Add([]byte(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"c","version":"1"}}}` + "\n" +
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"echo","arguments":{"x":"y"},"_meta":{"progressToken":"p"}}}` + "\n"))
	f.Add([]byte(`{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28"}}}` + "\n" +
		`{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":2}}` + "\n"))
	m := echoing(f)
	f.Fuzz(func(t *testing.T, in []byte) {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		var out bytes.Buffer
		done := make(chan struct{})
		go func() {
			defer close(done)
			_ = m.ServeStdio(ctx, bytes.NewReader(in), &out)
		}()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatalf("the pipe was still being served after its client had gone\n input: %q", in)
		}
		for _, line := range bytes.Split(bytes.TrimSpace(out.Bytes()), []byte("\n")) {
			if len(line) > 0 && !json.Valid(line) {
				t.Fatalf("a line on the pipe is not a frame: %q\n input: %q", line, in)
			}
		}
	})
}

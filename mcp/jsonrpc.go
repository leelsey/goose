// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

// Package mcp speaks the Model Context Protocol to tool servers.
package mcp

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"sync/atomic"
)

const (
	protocolVersion = "2025-11-25"
	jsonrpcVersion  = "2.0"
)

var version atomic.Pointer[string]

// SetVersion sets the version every Manager that names none of its own gives.
// A Manager's Version is the way to say it without touching anybody else's.
func SetVersion(v string) { version.Store(&v) }

func Version() string {
	if v := version.Load(); v != nil && *v != "" {
		return *v
	}
	return "unknown"
}

// implementation is how goose names itself to the other end, under the
// version given, or the one SetVersion set where none is.
func implementation(version string) map[string]any {
	if version == "" {
		version = Version()
	}
	return map[string]any{"name": "goose", "version": version}
}

type request struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      any             `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type response struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
	status  int
}

func (e *rpcError) Error() string {
	if e == nil {
		return "<nil>"
	}
	return fmt.Sprintf("%d %s", e.Code, e.Message)
}

func (r *response) isAnswer(id string) bool {
	if r.Method != "" || len(r.ID) == 0 {
		return false
	}
	return idText(r.ID) == id
}

// idText spells a JSON-RPC id the one way. A server is free to send back as a
// number what goose sent as text, and fmt would write a large one in exponent
// form, which matches nothing.
func idText(raw json.RawMessage) string {
	var got any
	if json.Unmarshal(raw, &got) != nil {
		return ""
	}
	switch v := got.(type) {
	case string:
		return v
	case float64:
		return strconv.FormatFloat(v, 'f', -1, 64)
	case nil:
		return ""
	default:
		return fmt.Sprint(v)
	}
}

// readExact decodes what a client sent with its numbers kept as they were
// written. An id or a token read as a float comes back rounded past 2^53, and
// the client matches what it gets back against what it sent.
func readExact(raw []byte, into any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(into); err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		return errors.New("invalid character after top-level value")
	}
	return nil
}

func newRequest(id string, method string, params any) ([]byte, error) {
	req := request{JSONRPC: jsonrpcVersion, Method: method}
	if id != "" {
		req.ID = id
	}
	if params != nil {
		raw, err := json.Marshal(params)
		if err != nil {
			return nil, err
		}
		req.Params = raw
	}
	return json.Marshal(req)
}

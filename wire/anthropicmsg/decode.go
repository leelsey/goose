// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package anthropicmsg

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire"
)

var known = map[string]bool{
	"model": true, "messages": true, "system": true, "max_tokens": true,
	"stream": true, "temperature": true, "top_p": true, "top_k": true,
	"stop_sequences": true, "tools": true, "tool_choice": true,
	"thinking": true, "metadata": true, "mcp_servers": true,
}

type cacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl"`
}

func (c *cacheControl) hint() *llm.CacheHint {
	if c == nil {
		return nil
	}
	h := &llm.CacheHint{}
	if d, err := time.ParseDuration(c.TTL); err == nil {
		h.TTL = d
	}
	return h
}

func (c *Codec) Decode(in *wire.Inbound) (*llm.Request, wire.Options, llm.Diagnostics, error) {
	var diags llm.Diagnostics
	opts := wire.Options{Format: Name, Header: in.Header}

	var top map[string]json.RawMessage
	if err := json.Unmarshal(in.Body, &top); err != nil {
		return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "malformed JSON body: %v", err)
	}
	// Counting a request's tokens asks for no answer, so it names no ceiling.
	opts.Count = strings.HasSuffix(in.Path, "/count_tokens")

	req := &llm.Request{}
	if err := field(top, "model", &req.Model); err != nil {
		return nil, opts, diags, err
	}
	opts.RequestModel = req.Model

	if raw, ok := top["system"]; ok && string(raw) != "null" {
		parts, hint, d, err := decodeBlocks(raw, true, false)
		if err != nil {
			return nil, opts, diags, fmt.Errorf("system: %w", err)
		}
		diags = append(diags, d...)
		req.System = parts
		req.SystemCache = hint
	}

	var msgs []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
		Cache   *cacheControl   `json:"cache_control"`
	}
	if err := field(top, "messages", &msgs); err != nil {
		return nil, opts, diags, err
	}
	if len(msgs) == 0 {
		return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "messages is required")
	}
	for i, m := range msgs {
		if m.Role != "user" && m.Role != "assistant" {
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "messages[%d]: unknown role %q", i, m.Role)
		}
		parts, hint, d, err := decodeBlocks(m.Content, true, false)
		if err != nil {
			return nil, opts, diags, fmt.Errorf("messages[%d]: %w", i, err)
		}
		diags = append(diags, d...)
		if hint == nil {
			hint = m.Cache.hint()
		}
		req.Messages = append(req.Messages, llm.Message{Role: llm.Role(m.Role), Content: parts, Cache: hint})
	}

	var maxTokens int
	if err := field(top, "max_tokens", &maxTokens); err != nil {
		return nil, opts, diags, err
	}
	switch {
	case maxTokens > 0:
		req.MaxOutputTokens = &maxTokens
	case !opts.Count:
		return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "max_tokens is required")
	}

	if err := field(top, "stream", &opts.Stream); err != nil {
		return nil, opts, diags, err
	}
	if err := field(top, "temperature", &req.Temperature); err != nil {
		return nil, opts, diags, err
	}
	if err := field(top, "top_p", &req.TopP); err != nil {
		return nil, opts, diags, err
	}
	if err := field(top, "top_k", &req.TopK); err != nil {
		return nil, opts, diags, err
	}
	if err := field(top, "stop_sequences", &req.Stop); err != nil {
		return nil, opts, diags, err
	}

	if raw, ok := top["mcp_servers"]; ok && string(raw) != "null" {
		servers, err := DecodeMCPServers(raw)
		if err != nil {
			return nil, opts, diags, err
		}
		req.MCPServers = servers
	}

	if raw, ok := top["tools"]; ok && string(raw) != "null" {
		var entries []json.RawMessage
		if err := json.Unmarshal(raw, &entries); err != nil {
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "tools: %v", err)
		}
		for _, entry := range entries {
			var t struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Schema      json.RawMessage `json:"input_schema"`
				Type        string          `json:"type"`
				Cache       *cacheControl   `json:"cache_control"`
			}
			if err := json.Unmarshal(entry, &t); err != nil {
				return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "tools: %v", err)
			}
			if t.Type == ToolsetType {
				unsent, err := MergeMCPToolset(req.MCPServers, entry)
				if err != nil {
					return nil, opts, diags, err
				}
				for _, field := range unsent {
					diags = append(diags, llm.Diagnostic{
						Code: llm.DropMCPServer, Class: llm.ClassCapability, Stage: llm.StageDecode,
						Severity: llm.SeverityInfo, Format: Name, Field: field,
						Detail: "this setting on a tool server is not carried between backends, so it reaches only one of them",
					})
				}
				continue
			}
			if t.Type != "" && !strings.HasPrefix(t.Type, "custom") {
				return nil, opts, diags, llm.Errorf(llm.KindUnsupported, "tool type %q is not portable across providers", t.Type)
			}
			req.Tools = append(req.Tools, llm.Tool{
				Name: t.Name, Description: t.Description, Schema: t.Schema, Cache: t.Cache.hint(),
			})
		}
	}
	if raw, ok := top["tool_choice"]; ok && string(raw) != "null" {
		var tc struct {
			Type            string `json:"type"`
			Name            string `json:"name"`
			DisableParallel *bool  `json:"disable_parallel_tool_use"`
		}
		if err := json.Unmarshal(raw, &tc); err != nil {
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "tool_choice: %v", err)
		}
		if tc.DisableParallel != nil {
			parallel := !*tc.DisableParallel
			req.ParallelTools = &parallel
		}
		switch tc.Type {
		case "auto":
			req.ToolChoice = &llm.ToolChoice{Mode: llm.ToolAuto}
		case "any":
			req.ToolChoice = &llm.ToolChoice{Mode: llm.ToolRequired}
		case "none":
			req.ToolChoice = &llm.ToolChoice{Mode: llm.ToolNone}
		case "tool":
			req.ToolChoice = &llm.ToolChoice{Mode: llm.ToolSpecific, Name: tc.Name}
		default:
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "tool_choice: unknown type %q", tc.Type)
		}
	}

	if raw, ok := top["thinking"]; ok && string(raw) != "null" {
		var th struct {
			Type    string `json:"type"`
			Budget  int    `json:"budget_tokens"`
			Display string `json:"display"`
		}
		if err := json.Unmarshal(raw, &th); err != nil {
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "thinking: %v", err)
		}
		req.Thinking = &llm.ThinkingConfig{Enabled: th.Type == "enabled", Budget: th.Budget}
		switch th.Type {
		case "enabled", "disabled":
		case "adaptive":
			// The models that take this mode refuse a budget, so the mode itself
			// travels; a backend without it reads the budget of -1 instead.
			req.Thinking = &llm.ThinkingConfig{Enabled: true, Budget: -1, Adaptive: true}
		default:
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageDecode,
				Severity: llm.SeverityLoss, Format: Name, Field: "thinking.type",
				Detail: "thinking mode " + quoted(th.Type) + " is not one this format knows, so thinking was not enabled",
			})
		}
		// How the thoughts are handed back travels as it was named, and a
		// request for none of them is one for thinking kept hidden.
		if req.Thinking.Enabled {
			req.Thinking.Display = th.Display
			req.Thinking.Hidden = th.Display == "omitted"
		}
	}

	if raw, ok := top["metadata"]; ok && string(raw) != "null" {
		var md map[string]string
		if err := json.Unmarshal(raw, &md); err == nil {
			for k, v := range md {
				req.Metadata = setMeta(req.Metadata, k, v)
			}
		}
	}

	for k, v := range top {
		if known[k] {
			continue
		}
		if req.Extra == nil {
			req.Extra = map[string]json.RawMessage{}
			req.ExtraFrom = Name
		}
		req.Extra[k] = v
	}

	req.Betas = betas(in)
	opts.Key = in.Get("x-api-key")
	if opts.Key == "" {
		opts.Key = bearer(in.Get("Authorization"))
	}
	return req, opts, diags, nil
}

// betas are the flags the caller opened its own fields with, once each. A
// field sent without the flag it needs makes the backend refuse the request.
func betas(in *wire.Inbound) []string {
	if in == nil {
		return nil
	}
	var out []string
	seen := map[string]bool{}
	for _, v := range in.Header.Values("anthropic-beta") {
		for _, b := range strings.Split(v, ",") {
			if b = strings.TrimSpace(b); b != "" && !seen[b] {
				seen[b] = true
				out = append(out, b)
			}
		}
	}
	return out
}

// DecodeBlocks reads blocks a backend on this wire sent, so every signature on
// them is Anthropic's as it stands.
func DecodeBlocks(raw json.RawMessage) ([]llm.Part, *llm.CacheHint, llm.Diagnostics, error) {
	return decodeBlocks(raw, false, false)
}

// decodeBlocks reads a turn's blocks. A client's signature may be one goose
// handed it for another family, and says so; a backend's is its own. inResult
// says the blocks are a tool result's content, which holds no tool result of
// its own.
func decodeBlocks(raw json.RawMessage, client, inResult bool) ([]llm.Part, *llm.CacheHint, llm.Diagnostics, error) {
	var diags llm.Diagnostics
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil, diags, nil
	}
	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		if text == "" {
			return nil, nil, diags, nil
		}
		return []llm.Part{&llm.Text{Text: text}}, nil, diags, nil
	}

	var items []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &items); err != nil {
		return nil, nil, diags, llm.Errorf(llm.KindInvalidRequest, "content: %v", err)
	}
	var parts []llm.Part
	var hint *llm.CacheHint
	for i, item := range items {
		var kind string
		_ = field(item, "type", &kind)
		var asked *llm.CacheHint
		if raw, ok := item["cache_control"]; ok && string(raw) != "null" {
			var cc cacheControl
			if err := json.Unmarshal(raw, &cc); err == nil {
				asked = cc.hint()
			}
		}
		before := len(parts)
		switch kind {
		case "text":
			var s string
			_ = field(item, "text", &s)
			t := &llm.Text{Text: s}
			if extra := wirecore.Carried(item, "type", "text", "cache_control"); len(extra) > 0 {
				t.Extra, t.ExtraFrom = extra, Name
			}
			if s != "" || len(t.Extra) > 0 {
				parts = append(parts, t)
			}
		case "thinking":
			var t struct {
				Thinking  string `json:"thinking"`
				Signature string `json:"signature"`
			}
			b, _ := json.Marshal(item)
			_ = json.Unmarshal(b, &t)
			th := &llm.Thinking{Text: t.Thinking, Signature: t.Signature}
			switch {
			case client:
				th.Signer, th.Signature = wirecore.OpenSignature(llm.FamilyAnthropic, t.Signature)
			case t.Signature != "":
				th.Signer = llm.FamilyAnthropic
			}
			parts = append(parts, th)
		case "redacted_thinking":
			var d string
			_ = field(item, "data", &d)
			parts = append(parts, &llm.Thinking{Redacted: []byte(d)})
		case "tool_use":
			var t struct {
				ID    string          `json:"id"`
				Name  string          `json:"name"`
				Input json.RawMessage `json:"input"`
			}
			b, _ := json.Marshal(item)
			_ = json.Unmarshal(b, &t)
			parts = append(parts, &llm.ToolUse{ID: t.ID, Name: t.Name, Args: t.Input})
		case "tool_result":
			// Each level read again from the top would cost the square of how
			// deep a caller nests them, and the backend refuses the nesting
			// anyway.
			if inResult {
				return nil, nil, diags, llm.Errorf(llm.KindInvalidRequest, "content: a tool result cannot hold another tool result")
			}
			var id string
			var isError bool
			_ = field(item, "tool_use_id", &id)
			_ = field(item, "is_error", &isError)
			inner, innerHint, d, err := decodeBlocks(item["content"], client, true)
			if err != nil {
				return nil, nil, diags, err
			}
			diags = append(diags, d...)
			if innerHint != nil {
				// A tool result holds its content but carries no breakpoint of
				// its own, so what was asked for inside it cannot be kept.
				diags = append(diags, llm.Diagnostic{
					Code: llm.DropCacheHint, Class: llm.ClassCapability, Stage: llm.StageDecode,
					Severity: llm.SeverityInfo, Format: Name,
					Detail: "a breakpoint inside a tool result has nowhere to sit once the result is a part, so it was not kept",
				})
			}
			parts = append(parts, &llm.ToolResult{ID: id, Content: inner, IsError: isError})
		case "image", "document":
			decode := decodeImage
			if kind == "document" {
				decode = decodeDocument
			}
			img, err := decode(item)
			if err != nil {
				return nil, nil, diags, err
			}
			parts = append(parts, img)
			if _, carried := img.(*llm.Raw); carried {
				diags = append(diags, llm.Diagnostic{
					Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageDecode,
					Severity: llm.SeverityInfo, Format: Name, Field: kind,
					Detail: "content block carried verbatim",
				})
			}
		default:
			b, _ := json.Marshal(item)
			parts = append(parts, &llm.Raw{Vendor: Name, Type: kind, JSON: b})
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageDecode,
				Severity: llm.SeverityInfo, Format: Name, Field: kind,
				Detail: "content block carried verbatim",
			})
		}
		if asked == nil {
			continue
		}
		var made llm.Part
		if len(parts) > before {
			made = parts[len(parts)-1]
		}
		// A document, or a block carried as written, keeps its own
		// breakpoint, which is where a large one is cached from, except as a
		// turn's last block, where it is the turn's and every wire that
		// caches has a place for it. Any other block's is the turn's as its
		// last, and has no place elsewhere.
		last := i == len(items)-1
		switch p := made.(type) {
		case *llm.File:
			if last && !inResult {
				hint = asked
				if delete(p.Extra, "cache_control"); len(p.Extra) == 0 {
					p.Extra, p.ExtraFrom = nil, ""
				}
			}
		case *llm.Raw:
			if last && !inResult {
				hint = asked
				p.JSON = withoutCacheControl(p.JSON)
			}
		default:
			if last {
				hint = asked
				continue
			}
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropCacheHint, Class: llm.ClassCapability, Stage: llm.StageDecode,
				Severity: llm.SeverityInfo, Format: Name, Count: i,
				Detail: "a breakpoint on a block other than the last one cannot be expressed, and was not extended to cover more than was asked",
			})
		}
	}
	return parts, hint, diags, nil
}

func decodeImage(item map[string]json.RawMessage) (llm.Part, error) {
	var src struct {
		Type      string `json:"type"`
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
		URL       string `json:"url"`
	}
	if raw, ok := item["source"]; ok {
		if err := json.Unmarshal(raw, &src); err != nil {
			return nil, llm.Errorf(llm.KindInvalidRequest, "image source: %v", err)
		}
	}
	switch src.Type {
	case "", "base64", "url":
	default:
		// A file the Files API holds is a name only the backend that keeps it
		// can resolve. As an image it would carry neither bytes nor an address.
		b, _ := json.Marshal(item)
		return &llm.Raw{Vendor: Name, Type: "image", JSON: b}, nil
	}
	img := &llm.Image{MIME: src.MediaType, URL: src.URL}
	if src.Type == "base64" && src.Data != "" {
		b, err := base64.StdEncoding.DecodeString(src.Data)
		if err != nil {
			return nil, llm.Errorf(llm.KindInvalidRequest, "image data: %v", err)
		}
		img.Data = b
	}
	return img, nil
}

// decodeDocument reads a document given as bytes, as text or by its address.
// One the Files API holds, or one written as blocks of its own, only this wire
// can say, and it travels whole.
func decodeDocument(item map[string]json.RawMessage) (llm.Part, error) {
	var src struct {
		Type      string `json:"type"`
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
		URL       string `json:"url"`
	}
	if raw, ok := item["source"]; ok {
		if err := json.Unmarshal(raw, &src); err != nil {
			return nil, llm.Errorf(llm.KindInvalidRequest, "document source: %v", err)
		}
	}
	f := &llm.File{MIME: src.MediaType}
	switch src.Type {
	case "base64":
		b, err := base64.StdEncoding.DecodeString(src.Data)
		if err != nil {
			return nil, llm.Errorf(llm.KindInvalidRequest, "document data: %v", err)
		}
		f.Data = b
	case "text":
		f.Data = []byte(src.Data)
		if f.MIME == "" {
			f.MIME = "text/plain"
		}
	case "url":
		// This wire takes a document by its address only as a PDF.
		f.URL, f.MIME = src.URL, "application/pdf"
	default:
		b, _ := json.Marshal(item)
		return &llm.Raw{Vendor: Name, Type: "document", JSON: b}, nil
	}
	_ = field(item, "title", &f.Name)
	if extra := wirecore.Carried(item, "type", "source", "title"); len(extra) > 0 {
		f.Extra, f.ExtraFrom = extra, Name
	}
	return f, nil
}

func setMeta(m map[string]string, k, v string) map[string]string {
	if m == nil {
		m = map[string]string{}
	}
	m[k] = v
	return m
}

func bearer(h string) string { return wirecore.Bearer(h) }

func field[T any](m map[string]json.RawMessage, key string, dst *T) error {
	return wirecore.Field(m, key, dst)
}

func quoted(s string) string {
	if s == "" {
		return `""`
	}
	return `"` + s + `"`
}

// withoutCacheControl is a block carried as written without its breakpoint,
// which the turn it ends now holds.
func withoutCacheControl(block json.RawMessage) json.RawMessage {
	var obj map[string]json.RawMessage
	if json.Unmarshal(block, &obj) != nil {
		return block
	}
	delete(obj, "cache_control")
	b, err := json.Marshal(obj)
	if err != nil {
		return block
	}
	return b
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"maps"
	"slices"
	"strings"

	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire/openairesp"
)

func (p *Provider) responsesBody(a *llm.Attempt, stream bool) ([]byte, llm.Diagnostics, error) {
	var diags llm.Diagnostics
	req := a.Request
	body := map[string]any{"model": p.model(a)}

	system, msgs := req.SystemAndMessages()
	if len(system) > 0 {
		body["instructions"] = req.SystemText()
		diags = append(diags, llm.Flattened(system, p.ID(),
			"this endpoint takes instructions as text, so what was not text did not travel")...)
	}
	input, d := responsesInput(msgs, p.ID(), p.Capabilities().Takes(openairesp.Name))
	diags = append(diags, d...)
	// A conversation of which only the instructions survived is not one to
	// send: the answer would be to them alone.
	if len(input) == 0 && (body["instructions"] == nil || len(msgs) > 0) {
		return nil, diags, llm.Errorf(llm.KindUnsupported, "no input survived translation")
	}
	body["input"] = input

	if u, key := caller(req.Metadata); u != "" {
		body["user"] = u
		if rest := unsentMeta(req.Metadata, key); len(rest) > 0 {
			diags = append(diags, metaDropped(p.ID(), rest))
		}
	} else if rest := unsentMeta(req.Metadata, ""); len(rest) > 0 {
		diags = append(diags, metaDropped(p.ID(), rest))
	}
	if req.MaxOutputTokens != nil {
		body["max_output_tokens"] = *req.MaxOutputTokens
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		body["top_p"] = *req.TopP
	}
	if req.Effort != "" || (req.Thinking != nil && req.Thinking.Enabled) {
		reasoning := map[string]any{}
		for k, v := range wirecore.NestedFrom(req.Extra, "reasoning") {
			reasoning[k] = v
		}
		if req.Effort != "" {
			reasoning["effort"] = string(req.Effort)
		}
		if _, named := reasoning["summary"]; !named {
			reasoning["summary"] = "auto"
		}
		body["reasoning"] = reasoning
	}
	text := map[string]any{}
	for k, v := range wirecore.NestedFrom(req.Extra, "text") {
		text[k] = v
	}
	if req.ResponseFormat != nil {
		format := map[string]any{"type": req.ResponseFormat.Type}
		if len(req.ResponseFormat.Schema) > 0 {
			format = map[string]any{
				"type": "json_schema", "name": nameOr(req.ResponseFormat.Name, "response"),
				"strict": req.ResponseFormat.Strict, "schema": req.ResponseFormat.Schema,
			}
		}
		text["format"] = format
	}
	if len(text) > 0 {
		body["text"] = text
	}
	tools := a.Tools
	if len(tools) == 0 {
		tools = req.Tools
	}
	for _, t := range tools {
		schema := t.Schema
		if len(schema) == 0 || string(schema) == "null" {
			schema = json.RawMessage(`{"type":"object","properties":{}}`)
		}
		fn := map[string]any{"type": "function", "name": t.Name, "parameters": schema}
		if t.Strict {
			fn["strict"] = true
		}
		if t.Description != "" {
			fn["description"] = t.Description
		}
		body["tools"] = append(bodyTools(body), fn)
	}
	for _, server := range req.MCPServers {
		if server.Enabled != nil && !*server.Enabled {
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropMCPServer, Class: llm.ClassCapability, Stage: llm.StageRequest,
				Severity: llm.SeverityInfo, Provider: p.ID(), Field: "enabled",
				Detail: "this backend cannot carry a tool server it is told not to use, so the server was left out",
			})
			continue
		}
		if len(server.DeniedTools) > 0 {
			return nil, diags, llm.Errorf(llm.KindUnsupported,
				"tool server %q refuses individual tools, which this backend cannot express; name the tools to allow instead",
				server.Name)
		}
		if server.DeferLoading != nil {
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropMCPServer, Class: llm.ClassCapability, Stage: llm.StageRequest,
				Severity: llm.SeverityInfo, Provider: p.ID(), Field: "defer_loading",
				Detail: "this backend decides for itself when to load a tool server's descriptions, so the request to hold them back was not sent",
			})
		}
		body["tools"] = append(bodyTools(body), openairesp.EncodeMCPTool(server))
	}
	// A tool the client's wire carried whole joins the ones built above:
	// extend writes a carried field only where the body has none. Each value
	// stays in the bytes it came in, since read as a number it could not be
	// written back the same.
	if raw, ok := req.Extra["tools"]; ok && p.Capabilities().Takes(req.ExtraFrom) {
		var carried []map[string]json.RawMessage
		if err := json.Unmarshal(raw, &carried); err != nil {
			return nil, diags, llm.Errorf(llm.KindInvalidRequest, "tools: %v", err)
		}
		for _, c := range carried {
			tool := make(map[string]any, len(c))
			for k, v := range c {
				tool[k] = v
			}
			body["tools"] = append(bodyTools(body), tool)
		}
	}
	if req.ToolChoice != nil {
		if tc := responsesToolChoice(req.ToolChoice); tc != nil {
			body["tool_choice"] = tc
		}
	}
	if a.Session != "" {
		body["previous_response_id"] = a.Session
	}
	if stream {
		body["stream"] = true
	}
	diags = append(diags, p.extend(body, req)...)
	for k, v := range p.opts.ResponsesBody {
		body[k] = v
	}
	diags = append(diags, llm.UnsentSampling(req, p.ID(),
		llm.FieldTemperature, llm.FieldTopP, llm.FieldMaxOutputTokens)...)
	for _, x := range diags {
		a.Note(x)
	}
	if err := a.Check(); err != nil {
		return nil, diags, err
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return nil, diags, llm.Errorf(llm.KindInternal, "encode request: %v", err)
	}
	return raw, diags, nil
}

func responsesToolChoice(tc *llm.ToolChoice) any {
	switch tc.Mode {
	case llm.ToolAuto:
		return "auto"
	case llm.ToolNone:
		return "none"
	case llm.ToolRequired:
		return "required"
	case llm.ToolSpecific:
		if tc.Name == "" {
			return nil
		}
		return map[string]any{"type": "function", "name": tc.Name}
	default:
		return nil
	}
}

func bodyTools(body map[string]any) []map[string]any {
	if v, ok := body["tools"].([]map[string]any); ok {
		return v
	}
	return nil
}

func responsesInput(msgs []llm.Message, provider string, verbatim bool) ([]any, llm.Diagnostics) {
	var diags llm.Diagnostics
	var out []any
	unresolved := 0
	for _, m := range msgs {
		role := string(m.Role)
		if m.Name != "" {
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageRequest,
				Severity: llm.SeverityInfo, Provider: provider, Field: "name",
				Detail: "this backend has no field to name a participant, so the name was not sent",
			})
		}
		// This endpoint writes back beside a text only what its own wire
		// wrote there.
		if d, lost := wirecore.RequestExtraLost(m.Content, openairesp.Name, provider); lost {
			diags = diags.Add(d)
		}
		before := len(out)
		var content []any
		for _, part := range m.Content {
			switch v := part.(type) {
			case *llm.Text:
				kind := "input_text"
				if m.Role == llm.RoleAssistant {
					kind = "output_text"
				}
				text := map[string]any{"type": kind, "text": v.Text}
				if v.ExtraFrom == openairesp.Name {
					for k, raw := range v.Extra {
						if _, taken := text[k]; !taken {
							text[k] = raw
						}
					}
				}
				content = append(content, text)
			case *llm.Refusal:
				content = append(content, map[string]any{"type": "refusal", "refusal": v.Text})
			case *llm.Image:
				if m.Role == llm.RoleAssistant {
					diags = append(diags, assistantMedia(provider, v))
					continue
				}
				url := v.URL
				if len(v.Data) > 0 {
					url = "data:" + nameOr(v.MediaType(), "image/png") + ";base64," + base64.StdEncoding.EncodeToString(v.Data)
				}
				img := map[string]any{"type": "input_image", "image_url": url}
				if v.Detail != "" {
					img["detail"] = v.Detail
				}
				content = append(content, img)
			case *llm.File:
				if m.Role == llm.RoleAssistant {
					diags = append(diags, assistantMedia(provider, v))
					continue
				}
				file := map[string]any{"type": "input_file", "filename": fileName(v)}
				switch {
				case len(v.Data) > 0:
					file["file_data"] = "data:" + v.MediaType() + ";base64," + base64.StdEncoding.EncodeToString(v.Data)
				case v.URL != "":
					file["file_url"] = v.URL
				default:
					diags = append(diags, fileUnsent(provider, v))
					continue
				}
				content = append(content, file)
			case *llm.ToolUse:
				if len(content) > 0 {
					out = append(out, map[string]any{"type": "message", "role": role, "content": content})
					content = nil
				}
				args := string(v.Args)
				if args == "" {
					args = "{}"
				}
				out = append(out, map[string]any{"type": "function_call", "call_id": v.ID, "name": v.Name, "arguments": args})
			case *llm.ToolResult:
				if len(content) > 0 {
					out = append(out, map[string]any{"type": "message", "role": role, "content": content})
					content = nil
				}
				out = append(out, map[string]any{"type": "function_call_output", "call_id": v.ID, "output": llm.TextOf(v.Content)})
				diags = append(diags, llm.Flattened(v.Content, provider, toolResultText)...)
			case *llm.Thinking:
				// A reasoning item is found by its id or rebuilt from its
				// encrypted content, and one with neither is refused, which
				// is what thinking another backend produced comes to here.
				if v.ID == "" && v.Signature == "" {
					unresolved++
					continue
				}
				if len(content) > 0 {
					out = append(out, map[string]any{"type": "message", "role": role, "content": content})
					content = nil
				}
				item := map[string]any{"type": "reasoning", "summary": []map[string]any{}}
				// The id is what the backend issued, and a reasoning item it stored
				// is found again by nothing else.
				if v.ID != "" {
					item["id"] = v.ID
				}
				if v.Text != "" {
					item["summary"] = []map[string]any{{"type": "summary_text", "text": v.Text}}
				}
				if v.Signature != "" {
					item["encrypted_content"] = v.Signature
				}
				out = append(out, item)
			case *llm.Raw:
				if verbatim && v.Vendor == openairesp.Name && json.Valid(v.JSON) {
					if contentPart(v.Type) {
						content = append(content, v.JSON)
						continue
					}
					if len(content) > 0 {
						out = append(out, map[string]any{"type": "message", "role": role, "content": content})
						content = nil
					}
					out = append(out, v.JSON)
					continue
				}
				diags = append(diags, llm.Diagnostic{
					Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageRequest,
					Severity: llm.SeverityLoss, Field: v.Type, Detail: "content block has no shape on this endpoint",
				})
			}
		}
		switch {
		case len(content) > 0:
			out = append(out, map[string]any{"type": "message", "role": role, "content": content})
		case len(out) == before:
			diags = append(diags, llm.DroppedMessage(m.Role, provider,
				"this turn reached no item on this endpoint, so the conversation arrives a turn shorter"))
		}
	}
	if unresolved > 0 {
		diags = append(diags, llm.Diagnostic{
			Code: llm.DropThinking, Class: llm.ClassContent, Stage: llm.StageRequest,
			Severity: llm.SeverityInfo, Provider: provider, Count: unresolved,
			Detail: "thinking with neither the id nor the encrypted content of a reasoning item cannot be replayed to this backend",
		})
	}
	return out, diags
}

// contentPart tells a part that belongs inside a message from an item that
// stands beside one. The wire carries both whole in the same turn and only the
// name tells them apart: the parts it leaves unmodelled are input_ or output_
// ones, and no item is.
func contentPart(kind string) bool {
	return strings.HasPrefix(kind, "input_") || strings.HasPrefix(kind, "output_")
}

type responsesUsage struct {
	InputTokens        int `json:"input_tokens"`
	InputTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokens        int `json:"output_tokens"`
	OutputTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	TotalTokens int `json:"total_tokens"`
}

func (u *responsesUsage) neutral() llm.Usage {
	return llm.RawUsage{
		Prompt: u.InputTokens, Completion: u.OutputTokens,
		CacheRead: u.InputTokensDetails.CachedTokens,
		Reasoning: u.OutputTokensDetails.ReasoningTokens, Reported: true,
	}.Normalise()
}

type responsesItem struct {
	Type    string             `json:"type"`
	ID      string             `json:"id"`
	Role    string             `json:"role"`
	Content []responsesContent `json:"content"`
	Summary []struct {
		Text string `json:"text"`
	} `json:"summary"`
	EncryptedContent string `json:"encrypted_content"`
	CallID           string `json:"call_id"`
	Name             string `json:"name"`
	Arguments        string `json:"arguments"`
	Result           string `json:"result"`
	OutputFormat     string `json:"output_format"`
	RevisedPrompt    string `json:"revised_prompt"`

	raw json.RawMessage
}

type responsesContent struct {
	Type    string `json:"type"`
	Text    string `json:"text"`
	Refusal string `json:"refusal"`
	// extra is what the backend wrote beside a text, such as the annotations
	// that cite its sources.
	extra map[string]json.RawMessage
}

// UnmarshalJSON reads a part into what it already holds, as a struct is read.
func (c *responsesContent) UnmarshalJSON(b []byte) error {
	type alias responsesContent
	a := alias(*c)
	if err := json.Unmarshal(b, &a); err != nil {
		return err
	}
	extra := c.extra
	*c = responsesContent(a)
	var obj map[string]json.RawMessage
	if json.Unmarshal(b, &obj) == nil && (c.Type == "output_text" || c.Type == "text") {
		c.extra = overlay(extra, wirecore.CarriedFolded(obj, "type", "text"))
	}
	return nil
}

func (it *responsesItem) UnmarshalJSON(b []byte) error {
	type alias responsesItem
	var a alias
	if err := json.Unmarshal(b, &a); err != nil {
		return err
	}
	*it = responsesItem(a)
	it.raw = append(json.RawMessage(nil), b...)
	return nil
}

func imagePart(it responsesItem, index *int) *llm.Image {
	data, err := base64.StdEncoding.DecodeString(it.Result)
	if err != nil {
		return nil
	}
	idx := *index
	*index++
	format := it.OutputFormat
	if format == "" {
		format = "png"
	}
	return &llm.Image{
		ID: it.ID, MIME: "image/" + format, Data: data,
		Prompt: it.RevisedPrompt, Index: &idx,
	}
}

var responsesKnown = map[string]bool{
	"id": true, "model": true, "status": true, "output": true,
	"usage": true, "incomplete_details": true, "error": true,
	"created_at": true, "service_tier": true,
	// goose puts its own session handle here and reads it back as one, so an
	// upstream's is not a spare field to be carried through.
	"previous_response_id": true,
}

type responsesBodyOut struct {
	ID                string          `json:"id"`
	Model             string          `json:"model"`
	CreatedAt         int64           `json:"created_at"`
	ServiceTier       string          `json:"service_tier"`
	Status            string          `json:"status"`
	Output            []responsesItem `json:"output"`
	Usage             *responsesUsage `json:"usage"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error *struct {
		Code    httpcore.Code `json:"code"`
		Message string        `json:"message"`
	} `json:"error"`
}

func itemParts(items []responsesItem, toolIndex *int) []llm.Part {
	var out []llm.Part
	imageIndex := new(int)
	for _, it := range items {
		switch it.Type {
		case "reasoning":
			th := &llm.Thinking{ID: it.ID, Signature: it.EncryptedContent, Signer: llm.FamilyOpenAI}
			for _, s := range it.Summary {
				th.Text += s.Text
			}
			out = append(out, th)
		case "message":
			for _, c := range it.Content {
				switch c.Type {
				case "output_text", "text":
					if c.Text != "" || len(c.extra) > 0 {
						t := &llm.Text{Text: c.Text}
						if len(c.extra) > 0 {
							t.Extra, t.ExtraFrom = c.extra, openairesp.Name
						}
						out = append(out, t)
					}
				case "refusal":
					if c.Refusal != "" {
						out = append(out, &llm.Refusal{Text: c.Refusal})
					}
				}
			}
		case "function_call":
			idx := *toolIndex
			*toolIndex++
			args := it.Arguments
			if args == "" {
				args = "{}"
			}
			out = append(out, &llm.ToolUse{ID: it.CallID, Name: it.Name, Args: json.RawMessage(args), Index: &idx})
		case "image_generation_call":
			if img := imagePart(it, imageIndex); img != nil {
				out = append(out, img)
			}
		default:
			if len(it.raw) > 0 {
				out = append(out, &llm.Raw{Vendor: openairesp.Name, Type: it.Type, JSON: it.raw})
			}
		}
	}
	return out
}

func stopFor(status string, reason string, hasTool bool) llm.StopReason {
	switch status {
	case "incomplete":
		switch reason {
		case "max_output_tokens":
			return llm.StopLength
		case "content_filter":
			return llm.StopContentFilter
		default:
			return llm.StopPause
		}
	case "failed":
		return llm.StopError
	default:
		if hasTool {
			return llm.StopToolUse
		}
		return llm.StopEnd
	}
}

func (p *Provider) completeResponses(ctx context.Context, a *llm.Attempt) (*llm.Response, error) {
	body, diags, err := p.responsesBody(a, false)
	if err != nil {
		return nil, err
	}
	resp, err := p.call.Do(ctx, httpcore.Request{
		URL: p.endpoint("/responses", p.opts.ResponsesPath), Body: body, Header: p.header(a), Sign: p.opts.Sign, OnDiscard: httpcore.BookDiscards(a), Limits: a.Limits,
	})
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	raw, rerr := io.ReadAll(resp.Body)
	if rerr != nil {
		return nil, httpcore.BodyError(ctx, p.ID(), rerr)
	}
	var out responsesBodyOut
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, &llm.Error{Kind: llm.KindUpstream, Provider: p.ID(), Sent: true, Message: "malformed response: " + err.Error(), Err: err}
	}
	if out.Error != nil {
		return nil, &llm.Error{
			Kind: llm.KindUpstream, Provider: p.ID(), Sent: true, Status: 200,
			Code: string(out.Error.Code), Message: out.Error.Message, Body: out.failure(),
		}
	}
	idx := 0
	parts := itemParts(out.Output, &idx)
	reason := ""
	if out.IncompleteDetails != nil {
		reason = out.IncompleteDetails.Reason
	}
	res := &llm.Response{
		ID: out.ID, Provider: p.ID(), Model: out.Model, Requested: a.Request.Model,
		Created: created(out.CreatedAt, p.now()), Session: out.ID, Diagnostics: diags,
		Extra: wirecore.Extras(raw, responsesKnown, a, openairesp.Name),
		Choices: []llm.Choice{{
			Index:   0,
			Message: llm.Message{Role: llm.RoleAssistant, Content: parts},
			Stop:    stopFor(out.Status, reason, llm.HasKind(parts, llm.KindToolUse)),
		}},
	}
	if out.Usage != nil {
		u := out.Usage.neutral()
		u.Tier = out.ServiceTier
		res.Usage = u
	}
	return res, nil
}

func (p *Provider) streamResponses(ctx context.Context, a *llm.Attempt) (*llm.Stream, error) {
	body, _, err := p.responsesBody(a, true)
	if err != nil {
		return nil, err
	}
	h := p.header(a)
	h.Set("Accept", "text/event-stream")
	resp, err := p.call.Do(ctx, httpcore.Request{
		URL: p.endpoint("/responses", p.opts.ResponsesPath), Body: body, Header: h, Sign: p.opts.Sign, OnDiscard: httpcore.BookDiscards(a), Limits: a.Limits,
	})
	if err != nil {
		return nil, err
	}
	sc := wirecore.NewScanner(resp.Body, a.Limits.MaxFrameBytes, a.Limits.MaxFrameBytes)
	st := &responsesParser{ctx: ctx, provider: p.ID(), sc: sc, attempt: a}
	return llm.NewStream(
		llm.StreamMeta{Provider: p.ID(), Model: p.model(a), Requested: a.Request.Model, Created: p.now()},
		st.frames,
		func() error { return resp.Body.Close() },
	), nil
}

type responsesParser struct {
	ctx         context.Context
	provider    string
	sc          *wirecore.Scanner
	done        bool
	toolIdx     int
	imageIdx    int
	attempt     *llm.Attempt
	textSent    int
	refusalSent int
	// texting is the message item textSent and refusalSent count for: a
	// backend that never announces its items says which one a delta or a
	// closing item is only by naming it.
	texting string
	// calls are the calls open now, by the item each delta names; last is the
	// one opened most recently, which a delta naming none continues.
	calls map[string]*streamCall
	last  string
	// summarised is the reasoning item whose summary has streamed, so its
	// closing item adds nothing unless it brings a signature.
	summarised string
	// run is how much output text has streamed since the last part that ends
	// a message on this wire: text streamed in the same run is written as one.
	run int
}

// frames is next with the run kept: it ends at a part this wire writes as an
// item of its own, which closes the message the text went into, and at no
// other. An item that streams nothing such, as an image that failed or a
// reasoning item with nothing in it does, leaves the message open.
func (r *responsesParser) frames() (*llm.Frame, error) {
	f, err := r.next()
	if f != nil && slices.ContainsFunc(f.Delta, openairesp.EndsMessage) {
		r.run = 0
	}
	return f, err
}

// textFor starts counting what has streamed of another message item. One that
// goes unnamed is the item already streaming, which is all a backend that
// names none of its deltas can mean, and the first name given is that item's.
func (r *responsesParser) textFor(item string) {
	switch {
	case item == "" || item == r.texting:
	case r.texting == "":
		r.texting = item
	default:
		r.texting, r.textSent, r.refusalSent = item, 0, 0
	}
}

func (r *responsesParser) tail(it responsesItem) *llm.Frame {
	r.textFor(it.ID)
	// Built a part at a time, since an item may close with a great many.
	var texts, refusals strings.Builder
	var extra map[string]json.RawMessage
	var replaced []string
	// An annotation points into its own part's text. Streamed, that text is
	// written after whatever the run already holds, so an annotation on a
	// part that does not begin the run points at the wrong words.
	start := r.run - r.textSent
	misplaced := false
	for _, c := range it.Content {
		switch c.Type {
		case "output_text", "text":
			cites := slices.ContainsFunc(slices.Collect(maps.Keys(c.extra)), func(k string) bool { return strings.EqualFold(k, "annotations") })
			if cites && start+texts.Len() > 0 {
				misplaced = true
			}
			texts.WriteString(c.Text)
			if len(c.extra) > 0 {
				var lost []string
				extra, lost = wirecore.GatherExtra(extra, c.extra)
				replaced = append(replaced, lost...)
			}
		case "refusal":
			refusals.WriteString(c.Refusal)
		}
	}
	text, refusal := texts.String(), refusals.String()
	var parts []llm.Part
	// What the text carried beside it, its annotations among them, is whole
	// only once the item closes, so it travels on the closing frame.
	if len(text) > r.textSent || len(extra) > 0 {
		t := &llm.Text{}
		if len(text) > r.textSent {
			t.Text = text[r.textSent:]
		}
		if len(extra) > 0 {
			t.Extra, t.ExtraFrom = extra, openairesp.Name
		}
		parts = append(parts, t)
	}
	if len(refusal) > r.refusalSent {
		parts = append(parts, &llm.Refusal{Text: refusal[r.refusalSent:]})
	}
	r.run += max(len(text)-r.textSent, 0)
	// The item is closed, so what streams next is another's.
	r.texting, r.textSent, r.refusalSent = "", 0, 0
	if len(parts) == 0 {
		return nil
	}
	f := &llm.Frame{Delta: parts}
	if misplaced {
		f.Diagnostics = append(f.Diagnostics, llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageResponse,
			Severity: llm.SeverityLoss, Provider: r.provider, Field: "annotations",
			Detail: "an annotation points into its own part's text, and streamed after other text in the same run it is read against both",
		})
	}
	if len(replaced) > 0 {
		d := wirecore.Replaced(replaced, llm.StageResponse)
		d.Provider = r.provider
		f.Diagnostics = append(f.Diagnostics, d)
	}
	return f
}

// closeCall delivers what the item closing a function call holds that its
// deltas did not: a gateway that buffers sends the arguments there alone, and
// one that never announced the call sends the whole of it there.
func (r *responsesParser) closeCall(it responsesItem) *llm.Frame {
	key, c := r.call(it.ID)
	if c == nil {
		idx := r.toolIdx
		r.toolIdx++
		return &llm.Frame{Delta: []llm.Part{&llm.ToolUse{
			ID: it.CallID, Name: it.Name, Args: json.RawMessage(it.Arguments), Index: &idx,
		}}}
	}
	delete(r.calls, key)
	if r.last == key {
		r.last = ""
	}
	idx := c.idx
	t := &llm.ToolUse{Index: &idx}
	if !c.named {
		t.ID, t.Name = it.CallID, it.Name
	}
	if len(it.Arguments) > c.sent {
		t.Args = json.RawMessage(it.Arguments[c.sent:])
	}
	if t.ID == "" && t.Name == "" && len(t.Args) == 0 {
		return nil
	}
	return &llm.Frame{Delta: []llm.Part{t}}
}

// streamCall is a call whose item has not yet closed: where it stands among
// the calls, how much of its arguments has streamed, and whether it was
// announced with its id and name or is to be named when it closes.
type streamCall struct {
	idx   int
	sent  int
	named bool
}

func (r *responsesParser) openCall(item string, named bool) *streamCall {
	if r.calls == nil {
		r.calls = map[string]*streamCall{}
	}
	c := &streamCall{idx: r.toolIdx, named: named}
	r.toolIdx++
	r.calls[item], r.last = c, item
	return c
}

// call finds the open call an item belongs to. An item that names none is the
// call opened last, and one not yet seen is a call announced without an item.
func (r *responsesParser) call(item string) (string, *streamCall) {
	if item == "" {
		item = r.last
	}
	if c, ok := r.calls[item]; ok {
		return item, c
	}
	if c, ok := r.calls[""]; ok {
		delete(r.calls, "")
		r.calls[item] = c
		if r.last == "" {
			r.last = item
		}
		return item, c
	}
	return item, nil
}

func (r *responsesParser) next() (*llm.Frame, error) {
	for {
		if r.done {
			return nil, nil
		}
		if !r.sc.Scan() {
			if err := r.sc.Err(); err != nil {
				return nil, httpcore.ReadError(r.ctx, r.provider, err)
			}
			r.done = true
			return nil, nil
		}
		ev := r.sc.Event()
		data := bytes.TrimSpace(ev.Data)
		if len(data) == 0 || string(data) == "[DONE]" {
			continue
		}
		var env struct {
			Type         string          `json:"type"`
			Delta        string          `json:"delta"`
			ItemID       string          `json:"item_id"`
			Item         *responsesItem  `json:"item"`
			Response     json.RawMessage `json:"response"`
			Code         httpcore.Code   `json:"code"`
			Message      string          `json:"message"`
			PartialImage string          `json:"partial_image_b64"`
			PartialIndex int             `json:"partial_image_index"`
			OutputFormat string          `json:"output_format"`
		}
		if err := json.Unmarshal(data, &env); err != nil {
			return nil, &llm.Error{
				Kind: llm.KindUpstream, Provider: r.provider, Sent: true, Code: llm.WireFrameMalformed,
				Message: "malformed stream frame: " + err.Error(), Err: err,
			}
		}
		name := env.Type
		if name == "" {
			name = ev.Name
		}
		switch name {
		case "response.created", "response.in_progress":
			var out responsesBodyOut
			if len(env.Response) > 0 {
				_ = json.Unmarshal(env.Response, &out)
			}
			if out.ID == "" {
				continue
			}
			return &llm.Frame{
				ID: out.ID, Model: out.Model, Session: out.ID,
				Extra: wirecore.Extras(env.Response, responsesKnown, r.attempt, openairesp.Name),
			}, nil
		case "response.output_text.delta":
			r.textFor(env.ItemID)
			r.textSent += len(env.Delta)
			r.run += len(env.Delta)
			return &llm.Frame{Delta: []llm.Part{&llm.Text{Text: env.Delta}}}, nil
		case "response.refusal.delta":
			r.textFor(env.ItemID)
			r.refusalSent += len(env.Delta)
			return &llm.Frame{Delta: []llm.Part{&llm.Refusal{Text: env.Delta}}}, nil
		case "response.reasoning_summary_text.delta":
			r.summarised = env.ItemID
			return &llm.Frame{Delta: []llm.Part{&llm.Thinking{ID: env.ItemID, Text: env.Delta}}}, nil
		case "response.output_item.added":
			if env.Item != nil && env.Item.Type == "message" {
				r.texting, r.textSent, r.refusalSent = env.Item.ID, 0, 0
			}
			if env.Item != nil && env.Item.Type == "function_call" {
				idx := r.openCall(env.Item.ID, true).idx
				return &llm.Frame{Delta: []llm.Part{&llm.ToolUse{ID: env.Item.CallID, Name: env.Item.Name, Index: &idx}}}, nil
			}
		case "response.image_generation_call.partial_image":
			data, err := base64.StdEncoding.DecodeString(env.PartialImage)
			if err != nil {
				continue
			}
			idx := env.PartialIndex
			return &llm.Frame{Delta: []llm.Part{&llm.Image{
				ID: env.ItemID, MIME: "image/" + nameOr(env.OutputFormat, "png"),
				Data: data, Index: &idx, Partial: true,
			}}}, nil
		case "response.output_item.done":
			if env.Item == nil {
				continue
			}
			switch env.Item.Type {
			case "image_generation_call":
				if img := imagePart(*env.Item, &r.imageIdx); img != nil {
					return &llm.Frame{Delta: []llm.Part{img}}, nil
				}
			case "reasoning":
				// An item with neither a summary nor a signature is still one the
				// backend stored, and a client that never saw it cannot hand it
				// back; the unstreamed answer carries it too.
				if env.Item.EncryptedContent != "" || env.Item.ID != r.summarised {
					return &llm.Frame{Delta: []llm.Part{&llm.Thinking{
						ID: env.Item.ID, Signature: env.Item.EncryptedContent, Signer: llm.FamilyOpenAI,
					}}}, nil
				}
			case "message":
				if f := r.tail(*env.Item); f != nil {
					return f, nil
				}
			case "function_call":
				if f := r.closeCall(*env.Item); f != nil {
					return f, nil
				}
			default:
				if len(env.Item.raw) > 0 {
					return &llm.Frame{Delta: []llm.Part{&llm.Raw{
						Vendor: openairesp.Name, Type: env.Item.Type, JSON: env.Item.raw,
					}}}, nil
				}
			}
		case "response.function_call_arguments.delta":
			key, c := r.call(env.ItemID)
			if c == nil {
				c = r.openCall(key, false)
			}
			idx := c.idx
			c.sent += len(env.Delta)
			return &llm.Frame{Delta: []llm.Part{&llm.ToolUse{Index: &idx, Args: json.RawMessage(env.Delta)}}}, nil
		case "response.completed", "response.incomplete", "response.failed":
			var out responsesBodyOut
			if len(env.Response) > 0 {
				_ = json.Unmarshal(env.Response, &out)
			}
			r.done = true
			frame := &llm.Frame{
				ID: out.ID, Model: out.Model, Session: out.ID, TurnEnd: true,
				Extra: wirecore.Extras(env.Response, responsesKnown, r.attempt, openairesp.Name),
			}
			reason := ""
			if out.IncompleteDetails != nil {
				reason = out.IncompleteDetails.Reason
			}
			frame.Stop = stopFor(strings.TrimPrefix(name, "response."), reason, r.toolIdx > 0)
			if out.Usage != nil {
				u := out.Usage.neutral()
				u.Tier = out.ServiceTier
				frame.Usage = &u
			}
			if name == "response.failed" && out.Error != nil {
				frame.Err = &llm.Error{
					Kind: llm.KindUpstream, Provider: r.provider, Sent: true,
					Code: string(out.Error.Code), Message: out.Error.Message, Body: out.failure(),
				}
			}
			return frame, nil
		case "error":
			r.done = true
			return &llm.Frame{Err: &llm.Error{
				Kind: llm.KindUpstream, Provider: r.provider, Sent: true,
				Code: string(env.Code), Message: env.Message, Body: httpcore.ErrorBody(data),
			}}, nil
		}
	}
}

// failure is what a response said of its own failure and nothing more of it:
// the rest carries the caller's instructions and whatever was generated before
// it failed.
func (o *responsesBodyOut) failure() string {
	said, _ := json.Marshal(o.Error)
	return httpcore.ErrorBody(said)
}

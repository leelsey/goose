// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package geminiapi

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"maps"
	neturl "net/url"
	"slices"
	"strconv"
	"strings"

	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire"
)

var known = map[string]bool{
	"contents": true, "systemInstruction": true, "system_instruction": true,
	"tools": true, "toolConfig": true, "tool_config": true,
	"generationConfig": true, "generation_config": true}

type genConfig struct {
	Temperature      *float64        `json:"temperature"`
	TopP             *float64        `json:"topP"`
	TopK             *int            `json:"topK"`
	MaxOutputTokens  *int            `json:"maxOutputTokens"`
	StopSequences    []string        `json:"stopSequences"`
	CandidateCount   int             `json:"candidateCount"`
	ResponseMimeType string          `json:"responseMimeType"`
	ResponseSchema   json.RawMessage `json:"responseSchema"`
	Seed             *int64          `json:"seed"`
	FrequencyPenalty *float64        `json:"frequencyPenalty"`
	PresencePenalty  *float64        `json:"presencePenalty"`
	ThinkingConfig   json.RawMessage `json:"thinkingConfig"`
}

var modelledConfig = map[string]bool{
	"temperature": true, "topp": true, "topk": true, "maxoutputtokens": true,
	"stopsequences": true, "candidatecount": true, "responsemimetype": true,
	"responseschema": true, "seed": true, "thinkingconfig": true,
	"frequencypenalty": true, "presencepenalty": true,
}

var modelledThinking = map[string]bool{"thinkingbudget": true, "includethoughts": true}

func (c *Codec) Decode(in *wire.Inbound) (*llm.Request, wire.Options, llm.Diagnostics, error) {
	var diags llm.Diagnostics
	opts := wire.Options{Format: Name, Header: in.Header}

	model, action, err := parsePath(in.Path)
	if err != nil {
		return nil, opts, diags, err
	}
	if body, respelt := jsonNames(in.Body); respelt {
		named := *in
		named.Body = body
		in = &named
	}
	switch action {
	case "generateContent":
	case "streamGenerateContent":
		opts.Stream = true
	case "countTokens":
		opts.Count = true
		// Counted whole, the request rides inside one of its own, which names
		// the model the path already does.
		if body, ok := wrappedRequest(in.Body); ok {
			inner := *in
			inner.Body = body
			in = &inner
		}
	default:
		return nil, opts, diags, &llm.Error{
			Kind:    llm.KindNotFound,
			Message: "this proxy serves generateContent, streamGenerateContent and countTokens; " + action + " is not one of them",
		}
	}
	if in.Query != nil && in.Query.Get("alt") == "sse" {
		opts.Stream = true
	}

	var top map[string]json.RawMessage
	if err := json.Unmarshal(in.Body, &top); err != nil {
		return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "malformed JSON body: %v", err)
	}

	req := &llm.Request{Model: model}
	opts.RequestModel = model

	var contents []struct {
		Role  string            `json:"role"`
		Parts []json.RawMessage `json:"parts"`
	}
	if err := field(top, "contents", &contents); err != nil {
		return nil, opts, diags, err
	}
	if len(contents) == 0 {
		return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "contents is required")
	}
	mint := newIDMinters()
	modelRun := false
	for _, ct := range contents {
		role := llm.RoleUser
		switch ct.Role {
		case "model":
			role = llm.RoleAssistant
		case "", "user":
		default:
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageDecode,
				Severity: llm.SeverityLoss, Format: Name, Field: "role",
				Detail: "role " + strconv.Quote(ct.Role) + " is not one this format has, so the turn was read as the caller's",
			})
		}
		if role == llm.RoleAssistant && !modelRun {
			mint.turn++
		}
		modelRun = role == llm.RoleAssistant
		parts, d, err := decodeParts(ct.Parts, mint, true)
		if err != nil {
			return nil, opts, diags, err
		}
		diags = append(diags, d...)
		req.Messages = append(req.Messages, llm.Message{Role: role, Content: parts})
	}

	sys := top["systemInstruction"]
	if len(sys) > 0 && string(sys) != "null" {
		var block struct {
			Parts []json.RawMessage `json:"parts"`
		}
		if err := json.Unmarshal(sys, &block); err != nil {
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "systemInstruction: %v", err)
		}
		parts, d, err := decodeParts(block.Parts, mint, true)
		if err != nil {
			return nil, opts, diags, err
		}
		diags = append(diags, d...)
		req.System = parts
	}

	cfgRaw := top["generationConfig"]
	if len(cfgRaw) > 0 && string(cfgRaw) != "null" {
		var cfg genConfig
		if err := json.Unmarshal(cfgRaw, &cfg); err != nil {
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "generationConfig: %v", err)
		}
		req.Temperature, req.TopP, req.TopK = cfg.Temperature, cfg.TopP, cfg.TopK
		req.MaxOutputTokens, req.Seed, req.Stop = cfg.MaxOutputTokens, cfg.Seed, cfg.StopSequences
		req.Candidates = cfg.CandidateCount
		req.FrequencyPenalty, req.PresencePenalty = cfg.FrequencyPenalty, cfg.PresencePenalty
		for _, name := range wirecore.Shadowed(cfgRaw, modelledConfig) {
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageDecode,
				Severity: llm.SeverityLoss, Format: Name, Field: "generationConfig" + "." + name,
				Detail: "this setting arrived spelled more than one way, and only the last of them was read",
			})
		}
		rest := map[string]json.RawMessage{}
		if kept := wirecore.NestedExtra(cfgRaw, modelledConfig); kept != nil {
			if err := json.Unmarshal(kept, &rest); err != nil {
				return nil, opts, diags, llm.Errorf(llm.KindInternal, "generationConfig: %v", err)
			}
		}
		if cfg.ResponseMimeType == "application/json" || len(cfg.ResponseSchema) > 0 {
			req.ResponseFormat = &llm.ResponseFormat{Type: "json_schema", Schema: cfg.ResponseSchema}
			if len(cfg.ResponseSchema) == 0 {
				req.ResponseFormat.Type = "json_object"
			}
		}
		if len(cfg.ThinkingConfig) > 0 && string(cfg.ThinkingConfig) != "null" {
			thinking, carried, err := decodeThinking(cfg.ThinkingConfig)
			if err != nil {
				return nil, opts, diags, err
			}
			req.Thinking = thinking
			if carried != nil {
				rest["thinkingConfig"] = carried
			}
		}
		if len(rest) > 0 {
			raw, err := json.Marshal(rest)
			if err != nil {
				return nil, opts, diags, llm.Errorf(llm.KindInternal, "generationConfig: %v", err)
			}
			if req.Extra == nil {
				req.Extra = map[string]json.RawMessage{}
				req.ExtraFrom = Name
			}
			req.Extra["generationConfig"] = raw
		}
	}

	// What a function or the tool settings say beyond what goose reads of
	// them has no place in a request, and is named.
	unread := map[string]json.RawMessage{}
	if raw, ok := top["tools"]; ok && string(raw) != "null" {
		var tools []struct {
			FunctionDeclarations []struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Parameters  json.RawMessage `json:"parameters"`
				// A schema written as JSON Schema rather than Gemini's own
				// is the same schema for any backend.
				ParametersJSONSchema json.RawMessage `json:"parametersJsonSchema"`
			} `json:"functionDeclarations"`
		}
		if err := json.Unmarshal(raw, &tools); err != nil {
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "tools: %v", err)
		}
		var entries []map[string]json.RawMessage
		_ = json.Unmarshal(raw, &entries)
		var carried []json.RawMessage
		for i, t := range tools {
			for _, fd := range t.FunctionDeclarations {
				schema := fd.Parameters
				if len(schema) == 0 || string(schema) == "null" {
					schema = fd.ParametersJSONSchema
				}
				if string(schema) == "null" {
					schema = nil
				}
				req.Tools = append(req.Tools, llm.Tool{Name: fd.Name, Description: fd.Description, Schema: schema})
			}
			if i >= len(entries) {
				continue
			}
			// A tool of another kind, such as Google's search, travels as
			// written to a Gemini backend and is named anywhere else. Empty,
			// as a search asking nothing more is, it is still a tool; null,
			// as a client writes one it left unset, it is none.
			rest := map[string]json.RawMessage{}
			for k, v := range entries[i] {
				if !strings.EqualFold(k, "functionDeclarations") {
					if string(v) != "null" {
						rest[k] = v
					}
					continue
				}
				var decls []map[string]json.RawMessage
				_ = json.Unmarshal(v, &decls)
				for _, decl := range decls {
					for f, v := range wirecore.CarriedFolded(decl, "name", "description", "parameters", "parametersJsonSchema") {
						unread["functionDeclarations."+f] = v
					}
				}
			}
			if len(rest) > 0 {
				if b, err := plainJSON(rest); err == nil {
					carried = append(carried, b)
				}
			}
		}
		if len(carried) > 0 {
			if req.Extra == nil {
				req.Extra, req.ExtraFrom = map[string]json.RawMessage{}, Name
			}
			req.Extra["tools"], _ = plainJSON(carried)
		}
	}

	tc := top["toolConfig"]
	if len(tc) > 0 && string(tc) != "null" {
		var cfg struct {
			FunctionCallingConfig struct {
				Mode                 string   `json:"mode"`
				AllowedFunctionNames []string `json:"allowedFunctionNames"`
			} `json:"functionCallingConfig"`
		}
		if err := json.Unmarshal(tc, &cfg); err != nil {
			return nil, opts, diags, llm.Errorf(llm.KindInvalidRequest, "toolConfig: %v", err)
		}
		var settings map[string]json.RawMessage
		_ = json.Unmarshal(tc, &settings)
		for f, v := range wirecore.CarriedFolded(settings, "functionCallingConfig") {
			unread["toolConfig."+f] = v
		}
		for k, v := range settings {
			if strings.EqualFold(k, "functionCallingConfig") {
				var calling map[string]json.RawMessage
				_ = json.Unmarshal(v, &calling)
				for f, v := range wirecore.CarriedFolded(calling, "mode", "allowedFunctionNames") {
					unread["toolConfig.functionCallingConfig."+f] = v
				}
			}
		}
		switch mode := cfg.FunctionCallingConfig.Mode; mode {
		case "AUTO", "", "MODE_UNSPECIFIED":
			req.ToolChoice = &llm.ToolChoice{Mode: llm.ToolAuto}
		case "NONE":
			req.ToolChoice = &llm.ToolChoice{Mode: llm.ToolNone}
		case "ANY":
			ch := &llm.ToolChoice{Mode: llm.ToolRequired}
			// A call narrowed to some functions says which, and a backend
			// that cannot narrow one says what it offers beyond them.
			allowed := slices.Compact(slices.Sorted(slices.Values(cfg.FunctionCallingConfig.AllowedFunctionNames)))
			switch {
			case len(allowed) == 1:
				ch.Mode, ch.Name = llm.ToolSpecific, allowed[0]
			case len(allowed) > 1:
				ch.Among = allowed
			}
			req.ToolChoice = ch
		default:
			unread["toolConfig.functionCallingConfig.mode"] = json.RawMessage(strconv.Quote(mode))
		}
	}
	if len(unread) > 0 {
		diags = append(diags, llm.Diagnostic{
			Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageDecode,
			Severity: llm.SeverityLoss, Format: Name, Field: llm.ExtraFields(unread),
			Detail: "what a function or the tool settings say beyond the functions, their schemas and a call asked of one or of any has no place in a request, so it did not travel",
		})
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

	opts.Key = in.Get("x-goog-api-key")
	if opts.Key == "" && in.Query != nil {
		opts.Key = in.Query.Get("key")
	}
	return req, opts, diags, nil
}

// decodeThinking reads a thinkingConfig into the neutral request and returns
// what the neutral request has no field for, such as a thinking level, to
// travel to a backend on this wire. This wire hands the thoughts back only
// when asked to.
func decodeThinking(raw json.RawMessage) (*llm.ThinkingConfig, json.RawMessage, error) {
	var th struct {
		ThinkingBudget  *int `json:"thinkingBudget"`
		IncludeThoughts bool `json:"includeThoughts"`
	}
	if err := json.Unmarshal(raw, &th); err != nil {
		return nil, nil, llm.Errorf(llm.KindInvalidRequest, "generationConfig.thinkingConfig: %v", err)
	}
	out := &llm.ThinkingConfig{Enabled: true}
	if th.ThinkingBudget != nil {
		out.Budget = *th.ThinkingBudget
		out.Enabled = *th.ThinkingBudget != 0
	}
	// With thinking off there is no level to keep and no thought to show.
	if !out.Enabled {
		return out, nil, nil
	}
	out.Hidden = !th.IncludeThoughts
	return out, wirecore.NestedExtra(raw, modelledThinking), nil
}

// DecodeParts reads parts a Gemini backend sent, so every signature on them is
// Google's as it stands.
func DecodeParts(raw []json.RawMessage) ([]llm.Part, llm.Diagnostics, error) {
	return NewPartReader().Read(raw)
}

// PartReader reads the parts of one answer a Gemini backend sent, a chunk or a
// candidate at a time. A call that names no id is minted one counting on from
// the calls before it in the answer, so two calls of one name streamed in
// chunks of their own are not given the same one, and marked as this answer's,
// so neither are two calls of one name in two answers.
type PartReader struct{ mint *idMinters }

func NewPartReader() *PartReader {
	m := newIDMinters()
	m.calls = wirecore.NewAnswerIDMinter()
	return &PartReader{mint: m}
}

// Read is DecodeParts for the next of the answer's chunks or candidates.
func (r *PartReader) Read(raw []json.RawMessage) ([]llm.Part, llm.Diagnostics, error) {
	return decodeParts(raw, r.mint, false)
}

// textKeys are what a text part is made of. A signed part with anything else
// is a kind this wire does not model, and read as text it would lose that.
var textKeys = map[string]bool{"text": true, "thought": true, "thoughtSignature": true}

func textLike(item json.RawMessage) bool {
	var keys map[string]json.RawMessage
	if json.Unmarshal(item, &keys) != nil {
		return false
	}
	for k := range keys {
		if !textKeys[k] {
			return false
		}
	}
	return true
}

// decodeParts reads a turn's parts. A client's signature may be one goose
// handed it for another family, and says so; a backend's is its own.
func decodeParts(raw []json.RawMessage, mint *idMinters, client bool) ([]llm.Part, llm.Diagnostics, error) {
	var diags llm.Diagnostics
	var out []llm.Part
	for _, item := range raw {
		var p struct {
			Text             string `json:"text"`
			Thought          bool   `json:"thought"`
			ThoughtSignature string `json:"thoughtSignature"`
			InlineData       *struct {
				MimeType string `json:"mimeType"`
				Data     string `json:"data"`
			} `json:"inlineData"`
			FileData *struct {
				MimeType string `json:"mimeType"`
				FileURI  string `json:"fileUri"`
			} `json:"fileData"`
			FunctionCall *struct {
				ID   string          `json:"id"`
				Name string          `json:"name"`
				Args json.RawMessage `json:"args"`
			} `json:"functionCall"`
			FunctionResponse *struct {
				ID       string          `json:"id"`
				Name     string          `json:"name"`
				Response json.RawMessage `json:"response"`
			} `json:"functionResponse"`
		}
		if err := json.Unmarshal(item, &p); err != nil {
			return nil, diags, llm.Errorf(llm.KindInvalidRequest, "parts: %v", err)
		}
		signer, sig := llm.Family(""), p.ThoughtSignature
		switch {
		case client:
			signer, sig = wirecore.OpenBytesSignature(llm.FamilyGoogle, sig)
		case sig != "":
			signer = llm.FamilyGoogle
		}
		switch {
		case p.FunctionCall != nil:
			id := p.FunctionCall.ID
			if id == "" {
				id = mint.calls.Next(p.FunctionCall.Name)
			}
			mint.called(p.FunctionCall.Name, id)
			out = append(out, &llm.ToolUse{ID: id, Name: p.FunctionCall.Name, Args: p.FunctionCall.Args, Signature: sig, Signer: signer})
			diags = append(diags, besideLost(item, "call", "functionCall", "thoughtSignature")...)
			diags = append(diags, insideLost(item, "functionCall", "call", "id", "name", "args")...)
		case p.FunctionResponse != nil:
			id := mint.answer(p.FunctionResponse.Name, p.FunctionResponse.ID)
			out = append(out, &llm.ToolResult{ID: id, Name: p.FunctionResponse.Name,
				Content: []llm.Part{&llm.Text{Text: string(p.FunctionResponse.Response)}}})
			diags = append(diags, besideLost(item, "tool result", "functionResponse")...)
			diags = append(diags, insideLost(item, "functionResponse", "tool result", "id", "name", "response")...)
		case p.Thought && (p.InlineData != nil || p.FileData != nil):
			// An image a model drew while it thought, as Gemini's image models
			// do before the one they answer with, is not one of the answer's:
			// no part goose holds can say so, so it travels whole on this wire.
			out = append(out, &llm.Raw{Vendor: Name, Type: "part", JSON: item})
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageDecode,
				Severity: llm.SeverityInfo, Format: Name, Field: "thought",
				Detail: "an image or a file drawn while the model thought is not the answer's own, so it is carried verbatim",
			})
		case p.InlineData != nil:
			b, err := decodeBytes(p.InlineData.Data)
			if err != nil {
				return nil, diags, llm.Errorf(llm.KindInvalidRequest, "inlineData: %v", err)
			}
			if media(p.InlineData.MimeType, b) {
				out = append(out, &llm.Image{MIME: p.InlineData.MimeType, Data: b, Signature: sig, Signer: signer})
				diags = append(diags, besideLost(item, "image", inlineFields...)...)
			} else {
				out = append(out, beside(&llm.File{MIME: p.InlineData.MimeType, Data: b, Signature: sig, Signer: signer}, item, inlineFields))
			}
		case p.FileData != nil && held(p.FileData.FileURI):
			out = append(out, &llm.Raw{Vendor: Name, Type: "fileData", JSON: item})
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageDecode,
				Severity: llm.SeverityInfo, Format: Name, Field: "fileData",
				Detail: "a file Google holds is a name only Google resolves, so it is carried verbatim",
			})
		case p.FileData != nil && strings.TrimSpace(p.FileData.MimeType) == "":
			// A file named only by its address, as a video Gemini watches on
			// YouTube is, is of a kind only Gemini can tell.
			out = append(out, &llm.Raw{Vendor: Name, Type: "fileData", JSON: item})
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageDecode,
				Severity: llm.SeverityInfo, Format: Name, Field: "fileData",
				Detail: "a file that names no type is of a kind only Gemini can tell, so it is carried verbatim",
			})
		case p.FileData != nil:
			if media(p.FileData.MimeType, nil) {
				out = append(out, &llm.Image{MIME: p.FileData.MimeType, URL: p.FileData.FileURI, Signature: sig, Signer: signer})
				diags = append(diags, besideLost(item, "image", fileFields...)...)
			} else {
				out = append(out, beside(&llm.File{MIME: p.FileData.MimeType, URL: p.FileData.FileURI, Signature: sig, Signer: signer}, item, fileFields))
			}
		case p.Thought:
			out = append(out, &llm.Thinking{Text: p.Text, Signature: sig, Signer: signer})
			diags = append(diags, besideLost(item, "thought", textFields...)...)
		case p.Text == "" && sig == "" && textLike(item):
			// An empty text, as a stream's last chunk may carry beside its
			// finish, says nothing.
		case p.Text != "" || sig != "" && textLike(item):
			t := &llm.Text{Text: p.Text, Signature: sig, Signer: signer}
			if extra := besides(item, textFields...); len(extra) > 0 {
				t.Extra, t.ExtraFrom = extra, Name
			}
			out = append(out, t)
		default:
			out = append(out, &llm.Raw{Vendor: Name, Type: "part", JSON: item})
			diags = append(diags, llm.Diagnostic{
				Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageDecode,
				Severity: llm.SeverityInfo, Format: Name, Detail: "part carried verbatim",
			})
		}
	}
	return out, diags, nil
}

func field[T any](m map[string]json.RawMessage, key string, dst *T) error {
	return wirecore.Field(m, key, dst)
}

// inlineFields and fileFields are what goose reads of a part holding an image
// or a file by its bytes or its address. The other's field, where a part
// holds both, is one it did not read.
var (
	inlineFields = []string{"inlineData", "thoughtSignature", "thought"}
	fileFields   = []string{"fileData", "thoughtSignature", "thought"}
)

// textFields are what goose reads of a part holding a text or a thought.
var textFields = []string{"text", "thought", "thoughtSignature"}

// besides is what a part says beyond the fields goose reads of it, such as the
// clip of a video it is to watch, and, of the data it holds, beyond its type
// and its bytes or address, such as a name to show it by.
func besides(item json.RawMessage, fields ...string) map[string]json.RawMessage {
	var obj map[string]json.RawMessage
	if json.Unmarshal(item, &obj) != nil {
		return nil
	}
	extra := wirecore.CarriedFolded(obj, fields...)
	for holder, read := range map[string][]string{"inlineData": {"mimeType", "data"}, "fileData": {"mimeType", "fileUri"}} {
		if !slices.Contains(fields, holder) {
			continue
		}
		inner := heldBy(item, holder)
		if more := wirecore.CarriedFolded(inner, read...); len(more) > 0 {
			raw, err := json.Marshal(more)
			if err != nil {
				continue
			}
			if extra == nil {
				extra = map[string]json.RawMessage{}
			}
			extra[holder] = raw
		}
	}
	return extra
}

// heldBy is the object a decoder reads as the field name of a part: every
// spelling of it, in any case, read into the one value in the order written,
// as a struct is read.
func heldBy(item json.RawMessage, name string) map[string]json.RawMessage {
	dec := json.NewDecoder(bytes.NewReader(item))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil
	}
	var held map[string]json.RawMessage
	for dec.More() {
		key, err := dec.Token()
		if err != nil {
			return held
		}
		var raw json.RawMessage
		if dec.Decode(&raw) != nil {
			return held
		}
		var more map[string]json.RawMessage
		if k, _ := key.(string); !strings.EqualFold(k, name) || json.Unmarshal(raw, &more) != nil {
			continue
		}
		if held == nil {
			held = map[string]json.RawMessage{}
		}
		maps.Copy(held, more)
	}
	return held
}

// beside keeps what the part said of a file, for this wire to write back.
func beside(f *llm.File, item json.RawMessage, fields []string) *llm.File {
	if extra := besides(item, fields...); len(extra) > 0 {
		f.Extra, f.ExtraFrom = extra, Name
	}
	return f
}

// insideLost names what a call or its result says beyond what goose reads of
// it, such as the images a result carries beside its response.
func insideLost(item json.RawMessage, holder, what string, read ...string) llm.Diagnostics {
	extra := wirecore.CarriedFolded(heldBy(item, holder), read...)
	if len(extra) == 0 {
		return nil
	}
	return llm.Diagnostics{{
		Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageDecode,
		Severity: llm.SeverityLoss, Format: Name, Field: llm.ExtraFields(extra),
		Detail: "what a " + what + " says beyond its name and its " + read[len(read)-1] + " has no place in goose, so it went without it",
	}}
}

// besideLost names what a part said beside what it holds where no part goose
// holds has a place for it: an image, a thought, a call or its result.
func besideLost(item json.RawMessage, what string, fields ...string) llm.Diagnostics {
	extra := besides(item, fields...)
	if len(extra) == 0 {
		return nil
	}
	return llm.Diagnostics{{
		Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageDecode,
		Severity: llm.SeverityLoss, Format: Name, Field: llm.ExtraFields(extra),
		Detail: "what a part said beside its " + what + " has no place in goose, so it went without it",
	}}
}

// decodeBytes reads a field of bytes as Gemini reads one: base64 in either
// alphabet, padded or not, as Google's own SDKs write it in either.
func decodeBytes(s string) ([]byte, error) {
	b, err := base64.StdEncoding.DecodeString(s)
	if err == nil {
		return b, nil
	}
	trimmed := strings.TrimRight(s, "=")
	for _, enc := range []*base64.Encoding{base64.RawStdEncoding, base64.RawURLEncoding} {
		if b, rerr := enc.DecodeString(trimmed); rerr == nil {
			return b, nil
		}
	}
	return nil, err
}

// held says a file is one Google holds for its callers, in the Files API or
// in Cloud Storage, rather than one at an address anybody can read.
func held(uri string) bool {
	u, err := neturl.Parse(uri)
	if err != nil {
		return false
	}
	return strings.EqualFold(u.Scheme, "gs") || strings.EqualFold(u.Hostname(), "generativelanguage.googleapis.com")
}

// media says a part is an image, which every wire has a part for; any other
// type is a file. Bytes whose type says only that they are bytes are what they
// show, and a part that names no type and shows none is taken as the image it
// usually is.
func media(mime string, data []byte) bool {
	if t := (&llm.File{MIME: mime, Data: data}).MediaType(); t != "" {
		return llm.IsImage(t)
	}
	return mime == ""
}

// wrappedRequest is the request a count carries whole, without the model the
// path already names. It is written back as it was written: escaped for HTML,
// a text of angle brackets would grow six times over.
func wrappedRequest(body []byte) ([]byte, bool) {
	var wrapped struct {
		Request map[string]json.RawMessage `json:"generateContentRequest"`
	}
	if json.Unmarshal(body, &wrapped) != nil || wrapped.Request == nil {
		return nil, false
	}
	delete(wrapped.Request, "model")
	b, err := plainJSON(wrapped.Request)
	return b, err == nil
}

// plainJSON is v as JSON written as it was given: escaped for HTML, a text of
// angle brackets would grow six times over.
func plainJSON(v any) ([]byte, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(b.Bytes(), []byte("\n")), nil
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package google

import (
	"context"
	"encoding/json"
	"io"
	"strings"

	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
)

// vertexCountable are the fields Vertex counts, given beside one another
// rather than as a request of their own.
var vertexCountable = map[string]bool{"contents": true, "systemInstruction": true, "tools": true, "generationConfig": true}

// CountTokens asks the backend how many tokens a request's input is. The
// Gemini API counts the system instruction and the tools only inside a whole
// request; Vertex takes them as they are.
func (p *Provider) CountTokens(ctx context.Context, a *llm.Attempt) (int, error) {
	body, _, err := p.body(a)
	if err != nil {
		return 0, err
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(body, &obj); err != nil {
		return 0, llm.Errorf(llm.KindInternal, "count: %v", err)
	}
	var count any
	if strings.Contains(p.opts.Prefix, "/projects/") {
		var gone []string
		for k := range obj {
			if !vertexCountable[k] {
				delete(obj, k)
				if _, asked := a.Request.Extra[k]; asked {
					gone = append(gone, k)
				}
			}
		}
		if err := wirecore.Uncounted(a, p.ID(), gone); err != nil {
			return 0, err
		}
		count = obj
	} else {
		model, _ := json.Marshal(modelPath(p.model(a)))
		obj["model"] = model
		count = map[string]any{"generateContentRequest": obj}
	}
	if body, err = json.Marshal(count); err != nil {
		return 0, llm.Errorf(llm.KindInternal, "count: %v", err)
	}
	resp, err := p.call.Do(ctx, httpcore.Request{
		URL: p.url(a, "countTokens", false), Body: body, Header: p.header(a), Sign: p.opts.Sign, Limits: a.Limits,
	})
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	raw, rerr := io.ReadAll(resp.Body)
	if rerr != nil {
		return 0, httpcore.BodyError(ctx, p.ID(), rerr)
	}
	var out struct {
		TotalTokens *int `json:"totalTokens"`
	}
	if json.Unmarshal(raw, &out) != nil || out.TotalTokens == nil || *out.TotalTokens < 0 {
		return 0, &llm.Error{Kind: llm.KindUpstream, Provider: p.ID(), Sent: true, Message: "the backend's count named no number of tokens"}
	}
	return *out.TotalTokens, nil
}

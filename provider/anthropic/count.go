// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package anthropic

import (
	"context"
	"encoding/json"
	"io"

	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/llm"
)

// countable are the fields the counting endpoint takes; it refuses the rest.
var countable = map[string]bool{
	"model": true, "messages": true, "system": true, "tools": true,
	"tool_choice": true, "thinking": true, "mcp_servers": true,
}

// CountTokens asks the Messages API how many tokens a request's input is. A
// backend reached by a path of its own, as Claude on Vertex is, counts at an
// endpoint of another shape and is not asked.
func (p *Provider) CountTokens(ctx context.Context, a *llm.Attempt) (int, error) {
	if p.opts.Path != nil {
		return 0, &llm.Error{Kind: llm.KindUnsupported, Provider: p.ID(), Message: "this backend counts tokens at an endpoint goose does not speak"}
	}
	body, _, err := p.buildRequest(a, false)
	if err != nil {
		return 0, err
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(body, &obj); err != nil {
		return 0, llm.Errorf(llm.KindInternal, "count: %v", err)
	}
	for k := range obj {
		if !countable[k] {
			delete(obj, k)
		}
	}
	if body, err = json.Marshal(obj); err != nil {
		return 0, llm.Errorf(llm.KindInternal, "count: %v", err)
	}
	resp, err := p.call.Do(ctx, httpcore.Request{
		URL: httpcore.JoinURL(p.opts.BaseURL, "/v1/messages/count_tokens"), Body: body,
		Header: p.header(a), Sign: p.opts.Sign, Limits: a.Limits,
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
		InputTokens *int `json:"input_tokens"`
	}
	if json.Unmarshal(raw, &out) != nil || out.InputTokens == nil || *out.InputTokens < 0 {
		return 0, &llm.Error{Kind: llm.KindUpstream, Provider: p.ID(), Sent: true, Message: "the backend's count named no number of tokens"}
	}
	return *out.InputTokens, nil
}

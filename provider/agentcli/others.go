// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"encoding/json"
	"strings"

	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire/anthropicmsg"
)

type codexEvent struct {
	Type     string     `json:"type"`
	ThreadID string     `json:"thread_id"`
	Item     *codexItem `json:"item"`
	Message  string     `json:"message"`
	Error    struct {
		Message string `json:"message"`
	} `json:"error"`
	Usage *codexUsage `json:"usage"`
}

type codexItem struct {
	ID      string `json:"id"`
	Type    string `json:"type"`
	Text    string `json:"text"`
	Message string `json:"message"`
	Name    string `json:"name"`
	Command string `json:"command"`
	raw     json.RawMessage
}

func (it *codexItem) UnmarshalJSON(b []byte) error {
	type alias codexItem
	var a alias
	if err := json.Unmarshal(b, &a); err != nil {
		return err
	}
	*it = codexItem(a)
	it.raw = append(json.RawMessage(nil), b...)
	return nil
}

var codexToolItem = map[string]bool{
	"command_execution": true, "mcp_tool_call": true,
	"file_change": true, "web_search": true, "patch_apply": true,
}

// An item names the call in its own bookkeeping; what describes the call is
// everything else, so the naming is not handed over as an argument.
func codexToolArgs(raw json.RawMessage) json.RawMessage {
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) != nil {
		return wirecore.ObjectArgs(raw)
	}
	for _, key := range []string{"id", "type", "name", "message"} {
		delete(obj, key)
	}
	trimmed, err := json.Marshal(obj)
	if err != nil {
		return wirecore.ObjectArgs(raw)
	}
	return wirecore.ObjectArgs(trimmed)
}

type codexUsage struct {
	InputTokens           int `json:"input_tokens"`
	CachedInputTokens     int `json:"cached_input_tokens"`
	OutputTokens          int `json:"output_tokens"`
	ReasoningOutputTokens int `json:"reasoning_output_tokens"`
}

func (u *codexUsage) neutral() llm.Usage {
	if u == nil {
		return llm.Usage{}
	}
	return llm.RawUsage{
		Prompt: u.InputTokens, Completion: u.OutputTokens,
		CacheRead: u.CachedInputTokens, Reasoning: u.ReasoningOutputTokens,
		Reported: true,
	}.Normalise()
}

func (u codexUsage) covers(b codexUsage) bool {
	return u.InputTokens >= b.InputTokens && u.CachedInputTokens >= b.CachedInputTokens &&
		u.OutputTokens >= b.OutputTokens && u.ReasoningOutputTokens >= b.ReasoningOutputTokens
}

func (u codexUsage) less(b codexUsage) codexUsage {
	return codexUsage{
		InputTokens:           u.InputTokens - b.InputTokens,
		CachedInputTokens:     u.CachedInputTokens - b.CachedInputTokens,
		OutputTokens:          u.OutputTokens - b.OutputTokens,
		ReasoningOutputTokens: u.ReasoningOutputTokens - b.ReasoningOutputTokens,
	}
}

// codexOwn is this run's share of the usage codex reports, which is the
// running total of the whole conversation: a conversation taken up is counted
// from where the run before it left the total, and a new one from nothing.
// Where a conversation was taken up and that is not known here, as after a
// restart, the total cannot be divided and is marked as holding more than this
// run used.
func codexOwn(p *Provider, st *state, total *codexUsage) llm.Usage {
	if total == nil {
		return llm.Usage{}
	}
	before, known := p.counted(firstNonEmpty(st.session, st.resumed), *total)
	switch {
	case st.spent != nil:
		before, known = *st.spent, true
	case st.resumed == "":
		before, known = codexUsage{}, true
	}
	st.spent = total
	if known && total.covers(before) {
		own := total.less(before)
		return own.neutral()
	}
	u := total.neutral()
	for _, code := range []string{llm.AnomalyInputUnknown, llm.AnomalyOutputUnknown} {
		u = u.WithAnomaly(llm.Anomaly{
			Code:   code,
			Detail: "the binary reports the conversation's running total, and what it had reached before this run was not counted here, so the figure includes earlier turns",
		})
	}
	return u
}

func codexParse(p *Provider, line []byte, st *state) ([]*llm.Frame, error) {
	var evt codexEvent
	if err := unmarshal(line, &evt, p.ID()); err != nil {
		return nil, err
	}
	switch evt.Type {
	case "thread.started":
		if evt.ThreadID != "" {
			st.began(p, evt.ThreadID)
		}
		return []*llm.Frame{{Role: llm.RoleAssistant, Session: st.session}}, nil

	case "item.completed":
		if evt.Item == nil {
			return nil, nil
		}
		switch evt.Item.Type {
		case "agent_message":
			if evt.Item.Text == "" {
				return nil, nil
			}
			st.lastWasTool = false
			return []*llm.Frame{{Delta: []llm.Part{&llm.Text{Text: evt.Item.Text}}}}, nil
		case "reasoning":
			if evt.Item.Text == "" {
				return nil, nil
			}
			st.lastWasTool = false
			return []*llm.Frame{{Delta: []llm.Part{&llm.Thinking{Text: evt.Item.Text}}}}, nil
		case "error":
			// An error item is a notice the run goes on past: a warning, a
			// deprecation, a model swapped for another.
			return binaryNotice(p, st, evt.Item.Message), nil
		}
		if codexToolItem[evt.Item.Type] {
			return st.toolFrame(
				firstNonEmpty(evt.Item.ID, evt.Item.Type),
				firstNonEmpty(evt.Item.Name, evt.Item.Type),
				codexToolArgs(evt.Item.raw)), nil
		}
		if len(evt.Item.raw) > 0 {
			return []*llm.Frame{{
				Delta: []llm.Part{&llm.Raw{Vendor: "codex", Type: evt.Item.Type, JSON: evt.Item.raw}},
				Diagnostics: llm.Diagnostics{{
					Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageResponse,
					Severity: llm.SeverityInfo, Provider: p.ID(), Field: evt.Item.Type,
					Detail: "item carried verbatim",
				}},
			}}, nil
		}
		return nil, nil

	case "turn.completed":
		u := codexOwn(p, st, evt.Usage)
		f := &llm.Frame{Usage: &u, TurnEnd: true, Session: st.session}
		f.Stop = st.ending()
		return []*llm.Frame{f}, nil

	case "error":
		// The run says an error and goes on: it is retrying, or it is about
		// to say the turn failed. Its words are kept for a failure that
		// brings none, and for a run that ends without saying which it was.
		st.said = firstNonEmpty(evt.Message, evt.Error.Message, st.said)
		return binaryNotice(p, st, firstNonEmpty(evt.Message, evt.Error.Message)), nil

	case "turn.failed":
		return []*llm.Frame{{Err: st.fail(p, firstNonEmpty(evt.Error.Message, evt.Message, st.said), "the turn failed")}}, nil
	}
	return nil, nil
}

// binaryNotice notes words the binary raised beside its answer. The note goes
// to the ledger too, which may have been asked to hold none of the upstream's
// words.
func binaryNotice(p *Provider, st *state, said string) []*llm.Frame {
	detail := firstNonEmpty(said, "the binary raised a notice with no words")
	if st.redact {
		detail = "the binary raised a notice beside its answer"
	}
	return []*llm.Frame{{Diagnostics: llm.Diagnostics{{
		Code: llm.WireErrorInBody, Class: llm.ClassTransport, Stage: llm.StageResponse,
		Severity: llm.SeverityInfo, Provider: p.ID(), Detail: detail,
	}}}}
}

// antigravityEvent is a line of the Gemini CLI's stream-json output. The
// names before the documented ones are kept, for a binary that wrote them.
type antigravityEvent struct {
	Type       string          `json:"type"`
	SessionID  string          `json:"session_id"`
	Role       string          `json:"role"`
	Text       string          `json:"text"`
	Content    string          `json:"content"`
	ToolName   string          `json:"tool_name"`
	ToolID     string          `json:"tool_id"`
	Parameters json.RawMessage `json:"parameters"`
	Name       string          `json:"name"`
	ID         string          `json:"id"`
	Arguments  json.RawMessage `json:"arguments"`
	Status     string          `json:"status"`
	Error      json.RawMessage `json:"error"`
	Message    string          `json:"message"`
	Stats      *struct {
		InputTokens      int `json:"input_tokens"`
		OutputTokens     int `json:"output_tokens"`
		Cached           int `json:"cached"`
		PromptTokens     int `json:"prompt_tokens"`
		CandidatesTokens int `json:"candidates_tokens"`
		ThoughtsTokens   int `json:"thoughts_tokens"`
		CachedTokens     int `json:"cached_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"stats"`
}

// failure is the words an error gives, as a string or as an object's message.
func (evt antigravityEvent) failure() string {
	var said string
	if json.Unmarshal(evt.Error, &said) == nil {
		return said
	}
	var obj struct {
		Message string `json:"message"`
	}
	_ = json.Unmarshal(evt.Error, &obj)
	return obj.Message
}

func antigravityParse(p *Provider, line []byte, st *state) ([]*llm.Frame, error) {
	var evt antigravityEvent
	if err := unmarshal(line, &evt, p.ID()); err != nil {
		return nil, err
	}
	if evt.SessionID != "" {
		st.began(p, evt.SessionID)
	}
	switch evt.Type {
	case "init":
		return []*llm.Frame{{Role: llm.RoleAssistant, Session: st.session}}, nil

	case "message":
		// The prompt it was given comes back first as the user's message.
		text := firstNonEmpty(evt.Text, evt.Content)
		if text == "" || evt.Role == "user" {
			return nil, nil
		}
		st.lastWasTool = false
		return []*llm.Frame{{Delta: []llm.Part{&llm.Text{Text: text}}}}, nil

	case "tool_use":
		args := evt.Parameters
		if len(args) == 0 {
			args = evt.Arguments
		}
		return st.toolFrame(firstNonEmpty(evt.ToolID, evt.ID), firstNonEmpty(evt.ToolName, evt.Name), args), nil

	case "result":
		if evt.Status == "error" {
			return []*llm.Frame{{Err: st.fail(p, firstNonEmpty(evt.failure(), st.said), "the invocation failed")}}, nil
		}
		u := llm.Usage{}
		if n := evt.Stats; n != nil {
			prompt := max(n.InputTokens, n.PromptTokens)
			u = llm.RawUsage{
				Prompt: prompt, Completion: max(n.OutputTokens, n.CandidatesTokens),
				Reasoning: n.ThoughtsTokens, CacheRead: max(n.Cached, n.CachedTokens),
				ReasoningOutsideCompletion: true, Reported: true,
			}.Normalise()
			// A total past what it breaks out holds what it does not, its
			// thinking among it, which output alone leaves out of the bill.
			if n.ThoughtsTokens == 0 && n.TotalTokens > u.Total {
				u = u.WithAnomaly(llm.Anomaly{
					Code:   llm.AnomalyOutputUnknown,
					Detail: "the binary's total counts more than the input and output it breaks out, such as thinking it does not name",
				})
			}
		}
		f := &llm.Frame{Usage: &u, TurnEnd: true, Session: st.session}
		f.Stop = st.ending()
		return []*llm.Frame{f}, nil

	case "error":
		// It warns, or says a turn went wrong, and goes on to say how the run
		// ended. Its words are kept for a failure that brings none, and for a
		// run that ends without saying.
		said := firstNonEmpty(evt.Message, evt.failure())
		st.said = firstNonEmpty(said, st.said)
		return binaryNotice(p, st, said), nil
	}
	return nil, nil
}

type copilotEvent struct {
	Type         string          `json:"type"`
	SessionID    string          `json:"session_id"`
	Session      string          `json:"sessionId"`
	Data         json.RawMessage `json:"data"`
	ExitCode     *int            `json:"exitCode"`
	ThreadID     string          `json:"thread_id"`
	ID           string          `json:"id"`
	Text         string          `json:"text"`
	Content      json.RawMessage `json:"content"`
	Delta        json.RawMessage `json:"delta"`
	ContentBlock json.RawMessage `json:"content_block"`
	Name         string          `json:"name"`
	Arguments    json.RawMessage `json:"arguments"`
	Error        struct {
		Message string `json:"message"`
	} `json:"error"`
	// Message is a failure's words, or, framed as Anthropic's, the message a
	// turn opens with.
	Message json.RawMessage `json:"message"`
	Usage   *struct {
		InputTokens   int `json:"input_tokens"`
		OutputTokens  int `json:"output_tokens"`
		PromptTokens  int `json:"prompt_tokens"`
		TotalTokens   int `json:"total_tokens"`
		CacheRead     int `json:"cache_read_input_tokens"`
		CacheCreation int `json:"cache_creation_input_tokens"`
	} `json:"usage"`
}

// words is a failure's message where the line gives it as words.
func (evt copilotEvent) words() string {
	var s string
	_ = json.Unmarshal(evt.Message, &s)
	return s
}

// unreadBlock names a block, or a delta to one, of a kind goose does not read
// from a framed turn, such as redacted thinking or a server tool's.
func unreadBlock(p *Provider, kind string) []*llm.Frame {
	return []*llm.Frame{{Diagnostics: llm.Diagnostics{{
		Code: llm.DropUnknownBlock, Class: llm.ClassContent, Stage: llm.StageResponse,
		Severity: llm.SeverityLoss, Provider: p.ID(), Field: llm.Clip(kind),
		Detail: "this binary framed a block goose does not read from it, so it did not travel",
	}}}}
}

// copilotText is the text a line carries, wherever the binary put it.
func copilotText(evt copilotEvent, st *state) []*llm.Frame {
	text := firstNonEmpty(evt.Text, jsonText(evt.Delta), jsonText(evt.Content), jsonText(evt.ContentBlock))
	if text == "" {
		return nil
	}
	st.lastWasTool = false
	return []*llm.Frame{{Delta: []llm.Part{&llm.Text{Text: text}}}}
}

func copilotParse(p *Provider, line []byte, st *state) ([]*llm.Frame, error) {
	var evt copilotEvent
	if err := unmarshal(line, &evt, p.ID()); err != nil {
		return nil, err
	}
	data := evt.data()
	if id := firstNonEmpty(evt.SessionID, evt.ThreadID, evt.Session, data.SessionID); id != "" {
		st.began(p, id)
	}
	if frames, ok := copilotSessionEvent(p, evt, data, st); ok {
		return frames, nil
	}
	switch evt.Type {
	case "session.started", "session.start", "session.resume", "session", "ready", "thread.started", "init":
		return []*llm.Frame{{Role: llm.RoleAssistant, Session: st.session}}, nil

	case "message_start":
		// Framed as Anthropic's, each turn says it began, so one that failed
		// before it wrote anything is not taken for the run having ended, and
		// one that ends without saying why is given a stop as the first was.
		st.finished, st.framed, st.lastWasTool = false, true, false
		f := &llm.Frame{Role: llm.RoleAssistant, Session: st.session, Opens: true}
		var opened struct {
			Usage *anthropicmsg.Usage `json:"usage"`
		}
		if json.Unmarshal(evt.Message, &opened) == nil && opened.Usage != nil {
			u := anthropicmsg.DecodeUsage(*opened.Usage)
			f.Usage = &u
		}
		return []*llm.Frame{f}, nil

	case "content_block_start":
		// Framed as Anthropic's, a turn's thinking and the tools it calls
		// come in blocks of their own, read as the Claude CLI's are.
		var block struct {
			Type string `json:"type"`
			ID   string `json:"id"`
			Name string `json:"name"`
		}
		_ = json.Unmarshal(evt.ContentBlock, &block)
		st.openTool = block.Type == "tool_use"
		switch block.Type {
		case "tool_use":
			return st.toolFrame(block.ID, block.Name, nil), nil
		case "", "text", "thinking":
			return copilotText(evt, st), nil
		}
		return unreadBlock(p, block.Type), nil

	case "content_block_delta":
		var delta struct {
			Type        string `json:"type"`
			Thinking    string `json:"thinking"`
			Signature   string `json:"signature"`
			PartialJSON string `json:"partial_json"`
		}
		_ = json.Unmarshal(evt.Delta, &delta)
		switch delta.Type {
		case "thinking_delta":
			if delta.Thinking == "" {
				return nil, nil
			}
			return []*llm.Frame{{Delta: []llm.Part{&llm.Thinking{Text: delta.Thinking}}}}, nil
		case "signature_delta":
			if delta.Signature == "" {
				return nil, nil
			}
			return []*llm.Frame{{Delta: []llm.Part{&llm.Thinking{Signature: delta.Signature, Signer: llm.FamilyAnthropic}}}}, nil
		case "input_json_delta":
			if delta.PartialJSON == "" || !st.openTool {
				return nil, nil
			}
			idx := st.toolIdx - 1
			return []*llm.Frame{{Delta: []llm.Part{&llm.ToolUse{Index: &idx, Args: json.RawMessage(delta.PartialJSON)}}}}, nil
		case "", "text_delta":
			return copilotText(evt, st), nil
		}
		return unreadBlock(p, delta.Type), nil

	case "message", "message.delta", "assistant_message", "item.assistant_message", "text", "content",
		"content.delta", "text.delta":
		return copilotText(evt, st), nil

	case "tool_use", "tool.use", "tool.call", "tool_call", "item.tool_use":
		return st.toolFrame(evt.ID, evt.Name, evt.Arguments), nil

	case "completion", "completed", "complete", "done", "finished", "end", "turn.completed", "result",
		"message_delta", "message_stop":
		u := llm.Usage{}
		// A line may report what the run cost in requests alone, which says
		// nothing of the tokens it used.
		if n := evt.Usage; n != nil && n.InputTokens+n.PromptTokens+n.OutputTokens+n.TotalTokens > 0 {
			prompt := evt.Usage.InputTokens
			if prompt == 0 {
				prompt = evt.Usage.PromptTokens
			}
			// Framed as Anthropic's, what was read from the cache or written
			// to it is counted beside the input rather than in it.
			u = llm.RawUsage{
				Prompt: prompt, Completion: evt.Usage.OutputTokens, Reported: true,
				CacheRead: evt.Usage.CacheRead, CacheWrite: evt.Usage.CacheCreation, CacheOutsidePrompt: true,
			}.Normalise()
		}
		f := &llm.Frame{Usage: &u, TurnEnd: true, Session: st.session}
		st.framed = false
		f.Stop = st.ending()
		// Framed as Anthropic's, each turn says why it stopped, which is
		// taken over the one made up for the run.
		var said struct {
			StopReason string `json:"stop_reason"`
		}
		if !st.failed && json.Unmarshal(evt.Delta, &said) == nil && said.StopReason != "" {
			f.Stop = claudeStop(said.StopReason)
		}
		return []*llm.Frame{f}, nil

	case "error", "failed":
		st.failed = true
		said := firstNonEmpty(evt.Error.Message, evt.words())
		return []*llm.Frame{{Err: &llm.Error{
			Kind: llm.KindUpstream, Provider: p.ID(), Sent: true, Retryable: true,
			Message: firstNonEmpty(said, "the invocation failed"), Body: httpcore.ErrorBody([]byte(said)),
		}}}, nil
	}
	return nil, nil
}

func jsonText(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var blocks []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &blocks) == nil {
		var out strings.Builder
		for _, b := range blocks {
			out.WriteString(b.Text)
		}
		return out.String()
	}
	var obj struct {
		Text    string `json:"text"`
		Content string `json:"content"`
	}
	if json.Unmarshal(raw, &obj) == nil {
		return firstNonEmpty(obj.Text, obj.Content)
	}
	return ""
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

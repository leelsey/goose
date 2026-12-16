// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"encoding/json"

	"github.com/leelsey/goose/llm"
)

// copilotData is what an event names under data, where the binary names its
// events by what they belong to, the session or the assistant.
type copilotData struct {
	SessionID    string          `json:"sessionId"`
	MessageID    string          `json:"messageId"`
	ReasoningID  string          `json:"reasoningId"`
	ToolCallID   string          `json:"toolCallId"`
	ToolName     string          `json:"toolName"`
	DeltaContent string          `json:"deltaContent"`
	InputDelta   string          `json:"inputDelta"`
	Content      json.RawMessage `json:"content"`
	Message      string          `json:"message"`
	ToolRequests []struct {
		ToolCallID string          `json:"toolCallId"`
		Name       string          `json:"name"`
		Arguments  json.RawMessage `json:"arguments"`
	} `json:"toolRequests"`
}

func (evt copilotEvent) data() copilotData {
	var d copilotData
	if len(evt.Data) > 0 && json.Unmarshal(evt.Data, &d) != nil {
		return copilotData{}
	}
	return d
}

// sawPiece records an id a piece arrived under, and hadPiece reports whether
// one had.
func (st *state) sawPiece(id string) {
	if st.seen == nil {
		st.seen = map[string]int{}
	}
	if _, had := st.seen[id]; id != "" && !had {
		st.seen[id] = -1
	}
}

func (st *state) hadPiece(id string) bool {
	_, had := st.seen[id]
	return id != "" && had
}

// copilotSessionEvent reads an event of that naming. A turn streams its
// reasoning, its calls and its words before it repeats each whole, so the
// whole is read only for what streamed none.
func copilotSessionEvent(p *Provider, evt copilotEvent, d copilotData, st *state) ([]*llm.Frame, bool) {
	switch evt.Type {
	case "assistant.turn_start":
		st.finished, st.framed, st.lastWasTool, st.callFailed = false, true, false, false
		return []*llm.Frame{{Role: llm.RoleAssistant, Session: st.session, Opens: true}}, true

	case "model.call_start":
		st.callFailed = false
		return nil, true

	case "model.call_failure":
		// It may be tried again; only a turn that ends on it failed.
		st.callFailed = true
		return nil, true

	case "assistant.turn_end":
		st.framed = false
		f := &llm.Frame{TurnEnd: true, Session: st.session}
		// A turn whose call failed says nothing of why an answer stopped.
		if !st.callFailed {
			f.Stop = st.ending()
		}
		return []*llm.Frame{f}, true

	case "assistant.reasoning_delta":
		st.sawPiece(d.ReasoningID)
		return copilotThought(d.DeltaContent), true

	case "assistant.reasoning":
		if st.hadPiece(d.ReasoningID) {
			return nil, true
		}
		return copilotThought(jsonText(d.Content)), true

	case "assistant.message_delta":
		st.sawPiece(d.MessageID)
		return copilotWords(d.DeltaContent, st), true

	case "assistant.tool_call_delta":
		if d.ToolCallID == "" {
			return nil, true
		}
		var frames []*llm.Frame
		if !st.hadPiece(d.ToolCallID) {
			frames = st.toolFrame(d.ToolCallID, d.ToolName, nil)
			st.sawPiece(d.ToolCallID)
			st.seen[d.ToolCallID] = st.toolIdx - 1
		}
		if d.InputDelta != "" {
			idx := st.seen[d.ToolCallID]
			frames = append(frames, &llm.Frame{Delta: []llm.Part{&llm.ToolUse{Index: &idx, Args: json.RawMessage(d.InputDelta)}}})
		}
		return frames, true

	case "assistant.message":
		var frames []*llm.Frame
		if !st.hadPiece(d.MessageID) {
			frames = copilotWords(jsonText(d.Content), st)
		}
		for _, call := range d.ToolRequests {
			if call.ToolCallID == "" || st.hadPiece(call.ToolCallID) {
				continue
			}
			frames = append(frames, st.toolFrame(call.ToolCallID, call.Name, call.Arguments)...)
			st.sawPiece(call.ToolCallID)
		}
		return frames, true

	case "session.error":
		return []*llm.Frame{{Err: st.fail(p, d.Message, "the invocation failed")}}, true

	case "result":
		if evt.ExitCode == nil {
			return nil, false
		}
		if *evt.ExitCode != 0 && !st.failed {
			return []*llm.Frame{{Err: st.fail(p, "", "the invocation failed")}}, true
		}
		// What it reports here is the requests the run cost, not its tokens.
		if stop := st.ending(); stop != llm.StopNone {
			return []*llm.Frame{{TurnEnd: true, Session: st.session, Stop: stop}}, true
		}
		return []*llm.Frame{{Session: st.session}}, true
	}
	return nil, false
}

func copilotThought(text string) []*llm.Frame {
	if text == "" {
		return nil
	}
	return []*llm.Frame{{Delta: []llm.Part{&llm.Thinking{Text: text}}}}
}

func copilotWords(text string, st *state) []*llm.Frame {
	if text == "" {
		return nil
	}
	st.lastWasTool = false
	return []*llm.Frame{{Delta: []llm.Part{&llm.Text{Text: text}}}}
}

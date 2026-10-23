// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

// Package geminiapi serves the Google generateContent shape.
package geminiapi

import (
	"net/http"
	"strings"
	"time"

	"github.com/leelsey/goose/internal/wirecore"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire"
)

const Name = "google"

type Options struct {
	Now func() time.Time
}

type Codec struct{ opts Options }

func New(o Options) *Codec { return &Codec{opts: o} }

func (c *Codec) Name() string { return Name }

func (c *Codec) Routes() []wire.Route {
	return []wire.Route{
		{Method: "POST", Pattern: "/v1beta/models/"},
		{Method: "POST", Pattern: "/v1/models/"},
		{Method: "POST", Pattern: "/models/"},
	}
}

func (c *Codec) Renders() wire.Renders {
	return wire.Renders{Thinking: true,
		ToolCalls: true, Images: true, Files: true, Candidates: 8, Raw: []string{Name}, Extra: []string{Name},
	}
}

func parsePath(path string) (model, action string, err error) {
	i := strings.LastIndex(path, "/models/")
	if i < 0 {
		return "", "", llm.Errorf(llm.KindInvalidRequest, "path %q names no model", path)
	}
	rest := path[i+len("/models/"):]
	j := strings.LastIndex(rest, ":")
	if j < 0 {
		return rest, "generateContent", nil
	}
	return rest[:j], rest[j+1:], nil
}

func finishName(s llm.StopReason) (string, bool) {
	switch s {
	case llm.StopEnd, llm.StopSequence, llm.StopToolUse, llm.StopPause:
		return "STOP", true
	case llm.StopLength, llm.StopContextOverflow:
		return "MAX_TOKENS", true
	case llm.StopContentFilter, llm.StopRefusal:
		return "SAFETY", true
	case llm.StopNone:
		return "", true
	default:
		return "OTHER", false
	}
}

type usageMetadata struct {
	PromptTokenCount        int `json:"promptTokenCount,omitempty"`
	CandidatesTokenCount    int `json:"candidatesTokenCount,omitempty"`
	ThoughtsTokenCount      int `json:"thoughtsTokenCount,omitempty"`
	CachedContentTokenCount int `json:"cachedContentTokenCount,omitempty"`
	ToolUsePromptTokenCount int `json:"toolUsePromptTokenCount,omitempty"`
	TotalTokenCount         int `json:"totalTokenCount,omitempty"`
}

func encodeUsage(u llm.Usage) *usageMetadata {
	if u.Empty() {
		return nil
	}
	return &usageMetadata{
		PromptTokenCount:        u.Prompt,
		CandidatesTokenCount:    u.Completion - u.Reasoning,
		ThoughtsTokenCount:      u.Reasoning,
		CachedContentTokenCount: u.CacheRead,
		TotalTokenCount:         u.Prompt + u.Completion,
	}
}

func DecodeUsage(m usageMetadata) llm.Usage {
	return llm.RawUsage{
		Prompt:                     m.PromptTokenCount,
		Completion:                 m.CandidatesTokenCount,
		Reasoning:                  m.ThoughtsTokenCount,
		CacheRead:                  m.CachedContentTokenCount,
		ToolPrompt:                 m.ToolUsePromptTokenCount,
		ReasoningOutsideCompletion: true,
		ToolPromptOutsidePrompt:    true,
		Reported:                   true,
	}.Normalise()
}

type idMinter = wirecore.IDMinter

// This wire carries no id of its own, so one is minted per name. Calls and the
// responses answering them are numbered apart, so that the nth call and the nth
// response of a name mint the same id and pair up again.
type idMinters struct {
	calls, results *idMinter
	// open are the calls of each name in the order they were made, from
	// next on, so a result that names no call answers the first of its name
	// not yet answered; answered are the calls a result has answered.
	open     map[string][]string
	next     map[string]int
	answered map[string]bool
	// turn counts the turns read, and madeIn is the turn the open calls of
	// each name were made in: a result answers the latest turn's calls, not
	// one an earlier turn left unanswered.
	turn   int
	madeIn map[string]int
}

func newIDMinters() *idMinters {
	return &idMinters{
		calls: wirecore.NewIDMinter(), results: wirecore.NewIDMinter(),
		open: map[string][]string{}, next: map[string]int{}, answered: map[string]bool{}, madeIn: map[string]int{},
	}
}

// called notes a call made, for a result that names no call to answer.
func (m *idMinters) called(name, id string) {
	if m.madeIn[name] != m.turn {
		m.open[name], m.next[name], m.madeIn[name] = nil, 0, m.turn
	}
	m.open[name] = append(m.open[name], id)
}

// answer is the call a result answers: the one it names, or the first of its
// name not yet answered, or one minted where there is none.
func (m *idMinters) answer(name, id string) string {
	if id == "" {
		waiting, i := m.open[name], m.next[name]
		for i < len(waiting) && m.answered[waiting[i]] {
			i++
		}
		m.next[name] = i
		// Minted in step with the calls, so one past every call of its name
		// is not given the id of a call already answered.
		minted := m.results.Next(name)
		if i == len(waiting) {
			return minted
		}
		id = waiting[i]
	}
	m.answered[id] = true
	return id
}

func (c *Codec) EncodeCount(tokens int, _ wire.Options) (*wire.Outbound, error) {
	return &wire.Outbound{
		Status: http.StatusOK, Header: http.Header{"Content-Type": []string{"application/json"}},
		Body: mustJSON(map[string]any{"totalTokens": tokens}),
	}, nil
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"context"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/usage"
)

// A session id is a handle to a conversation that is still on this host, with
// its history and its working directory. It reaches goose as a string in a
// request body, so two things are asked of it before it is acted on.
//
// First, it must look like a handle. It goes into the argument list of a child
// process, and for codex it goes there as a bare positional before the "--"
// terminator, where a value beginning with a dash is in the flag-parsing region
// and could be read as one.
//
// Second, it must belong to whoever is presenting it. Sessions are remembered
// against the credential they were issued to, and one presented by anybody else
// starts a new conversation instead of resuming that one. Where callers carry
// no credential of their own — a proxy with a single key, which is every caller
// proving the same thing — they are one caller as far as this can tell, and the
// check has nothing to separate them by.
const maxSessions = 1024

// held is what is remembered of a session: the caller it was issued to and,
// where the binary reports a conversation's running total rather than each
// run's own share, the total it had reached when a run was last counted, in
// tokens or in cost.
type held struct {
	by    string
	spent *codexUsage
	cost  *float64
}

func safeSession(id string) bool {
	if id == "" || len(id) > 256 || id[0] == '-' {
		return false
	}
	for i := range len(id) {
		c := id[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9':
		case c == '-', c == '_', c == '.', c == ':':
		default:
			return false
		}
	}
	return true
}

// ownerOf is who a session belongs to: the credential a caller brought and the
// key the proxy knew it by, so that callers a proxy tells apart by their keys
// do not take up each other's conversations, whatever credential they share.
// A credential withheld from this link still names its caller by its digest.
func ownerOf(ctx context.Context, a *llm.Attempt) string {
	by := a.Owner
	if by == "" {
		by = a.Credential.Digest()
	}
	if name := usage.CallerOf(ctx); name != "" {
		return "key:" + name + "/" + by
	}
	return by
}

// remember records which caller a session was issued to. Past the cap the
// oldest is dropped rather than the whole table: emptying it would let anyone
// who can open a thousand conversations forget who owns the rest.
func (p *Provider) remember(session, by string) {
	if session == "" {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.sessions == nil {
		p.sessions = map[string]held{}
	}
	h, known := p.sessions[session]
	if !known {
		for len(p.order) >= maxSessions {
			delete(p.sessions, p.order[0])
			p.order = p.order[1:]
		}
		p.order = append(p.order, session)
	}
	h.by = by
	p.sessions[session] = h
}

// counted records the running total a session has reached, and reports the one
// it had reached when a run of it was last counted here; costed does the same
// for its cost.
func (p *Provider) counted(session string, total codexUsage) (before codexUsage, known bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	h, remembered := p.sessions[session]
	if !remembered {
		return codexUsage{}, false
	}
	if h.spent != nil {
		before, known = *h.spent, true
	}
	h.spent = &total
	p.sessions[session] = h
	return before, known
}

func (p *Provider) costed(session string, total float64) (before float64, known bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	h, remembered := p.sessions[session]
	if !remembered {
		return 0, false
	}
	if h.cost != nil {
		before, known = *h.cost, true
	}
	h.cost = &total
	p.sessions[session] = h
	return before, known
}

// resumable reports whether this caller may take up that session.
//
// A handle nobody remembers issuing is refused to a caller that has a
// credential of its own, because between two callers this proxy can tell apart
// there is no reason to hand one the other's conversation on its say-so; the
// cost is a resumption lost after a restart, which is a new conversation rather
// than a wrong one. Where callers carry no credential they are one caller here,
// so there is nothing to protect and an unknown handle is taken at its word.
func (p *Provider) resumable(session, by string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	h, known := p.sessions[session]
	if !known {
		return by == ""
	}
	return h.by == by
}

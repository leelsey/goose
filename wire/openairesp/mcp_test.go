// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package openairesp

import (
	"encoding/json"
	"testing"

	"github.com/leelsey/goose/llm"
)

func TestAToolServerTheBackendDialsIsCarried(t *testing.T) {
	r, _ := decode(t, `{"model":"gpt-5","input":"hi","tools":[
		{"type":"function","name":"f","parameters":{"type":"object"}},
		{"type":"mcp","server_label":"docs","server_url":"https://tools.test/mcp",
		 "server_description":"the docs","authorization":"tok","headers":{"X-Team":"core"},
		 "allowed_tools":{"tool_names":["read"],"read_only":true},
		 "require_approval":{"never":{"tool_names":["read"]}}}]}`)

	if len(r.Tools) != 1 || r.Tools[0].Name != "f" {
		t.Fatalf("tools = %+v: the connector is not a function the client runs", r.Tools)
	}
	if len(r.MCPServers) != 1 {
		t.Fatalf("servers = %+v", r.MCPServers)
	}
	s := r.MCPServers[0]
	switch {
	case s.Name != "docs" || s.URL != "https://tools.test/mcp":
		t.Fatalf("server = %+v", s)
	case s.Description != "the docs" || s.Token != "tok" || s.Headers["X-Team"] != "core":
		t.Fatalf("server = %+v", s)
	case len(s.AllowedTools) != 1 || s.AllowedTools[0] != "read" || !s.ReadOnly:
		t.Fatalf("allowed = %+v", s)
	case s.Approval != llm.MCPApprovalNever || len(s.ApprovalTools) != 1:
		t.Fatalf("approval = %+v", s)
	}

	out, err := json.Marshal(EncodeMCPTool(s))
	if err != nil {
		t.Fatal(err)
	}
	again, err := DecodeMCPTool(out)
	if err != nil {
		t.Fatal(err)
	}
	if again.Name != s.Name || again.ReadOnly != s.ReadOnly || again.Approval != s.Approval {
		t.Fatalf("round trip = %+v, was %+v", again, s)
	}
}

func TestTheShortFormsOfATheConnectorAreRead(t *testing.T) {
	r, _ := decode(t, `{"model":"gpt-5","input":"hi","tools":[
		{"type":"mcp","server_label":"docs","server_url":"https://tools.test/mcp",
		 "allowed_tools":["read","write"],"require_approval":"always"}]}`)
	s := r.MCPServers[0]
	if len(s.AllowedTools) != 2 || s.Approval != llm.MCPApprovalAlways || len(s.ApprovalTools) != 0 {
		t.Fatalf("server = %+v", s)
	}
}

// A tool the backend runs for itself is offered by clients that send it with
// every request, whatever they are asking. It travels as written beside the
// functions, and so does a choice that names it, for the backend that can run
// it; refused here, such a client could not be served at all.
func TestAToolTheBackendRunsIsCarriedNotRefused(t *testing.T) {
	const search = `{"type":"web_search","external_web_access":false}`
	r, _ := decode(t, `{"model":"gpt-5","input":"hi","tools":[
		{"type":"function","name":"run","parameters":{"type":"object"}},`+search+`],
		"tool_choice":"auto"}`)
	if len(r.Tools) != 1 || r.Tools[0].Name != "run" {
		t.Fatalf("tools = %+v: the function beside it still travels as one", r.Tools)
	}
	if string(r.Extra["tools"]) != "["+search+"]" || r.ExtraFrom != Name {
		t.Fatalf("carried = %s from %q: it must reach the backend that can run it", r.Extra["tools"], r.ExtraFrom)
	}
	if r.ToolChoice == nil || r.ToolChoice.Mode != llm.ToolAuto {
		t.Fatalf("choice = %+v", r.ToolChoice)
	}

	r, _ = decode(t, `{"model":"gpt-5","input":"hi","tools":[`+search+`],"tool_choice":{"type":"web_search"}}`)
	if r.ToolChoice != nil || string(r.Extra["tool_choice"]) != `{"type":"web_search"}` {
		t.Fatalf("choice = %+v, carried = %s: a choice of it travels with it", r.ToolChoice, r.Extra["tool_choice"])
	}
}

// A restriction the caller asked for must never widen on the way through. The
// empty list is the whole point: "none of this server's tools" is a setting,
// not the absence of one.
func TestAToolFilterSurvivesTheRoundTrip(t *testing.T) {
	for _, tc := range []struct {
		name, in string
		want     any
	}{
		{"none allowed", `{"type":"mcp","server_label":"x","server_url":"https://h/","allowed_tools":[]}`, []string{}},
		{"two allowed", `{"type":"mcp","server_label":"x","server_url":"https://h/","allowed_tools":["a","b"]}`, []string{"a", "b"}},
		{"none allowed, read only", `{"type":"mcp","server_label":"x","server_url":"https://h/","allowed_tools":{"read_only":true,"tool_names":[]}}`, nil},
		{"unset", `{"type":"mcp","server_label":"x","server_url":"https://h/"}`, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server, err := DecodeMCPTool(json.RawMessage(tc.in))
			if err != nil {
				t.Fatal(err)
			}
			out := EncodeMCPTool(server)
			got, set := out["allowed_tools"]
			switch want := tc.want.(type) {
			case nil:
				if tc.name == "unset" && set {
					t.Fatalf("allowed_tools = %v, want nothing: the caller set no filter", got)
				}
				if tc.name != "unset" && !set {
					t.Fatal("the read-only filter was dropped")
				}
			case []string:
				if !set {
					t.Fatalf("allowed_tools was dropped, so %q became every tool this server serves", tc.in)
				}
				names, ok := got.([]string)
				if !ok || len(names) != len(want) {
					t.Fatalf("allowed_tools = %#v, want %#v", got, want)
				}
			}
		})
	}
}

// An approval mode goose does not recognise must not read as "no approval
// needed": a backend that cannot wait for one refuses on exactly that signal.
func TestAnUnknownApprovalModeIsRefused(t *testing.T) {
	for _, word := range []string{"Always", "ALWAYS", "alway", "banana", ""} {
		raw := `{"type":"mcp","server_label":"x","server_url":"https://h/","require_approval":"` + word + `"}`
		server, err := DecodeMCPTool(json.RawMessage(raw))
		if err == nil {
			t.Errorf("require_approval %q was accepted as %q, and needs approval = %v",
				word, server.Approval, server.NeedsApproval())
		}
	}
	for _, word := range []string{"always", "never"} {
		raw := `{"type":"mcp","server_label":"x","server_url":"https://h/","require_approval":"` + word + `"}`
		if _, err := DecodeMCPTool(json.RawMessage(raw)); err != nil {
			t.Errorf("require_approval %q is a mode this wire defines: %v", word, err)
		}
	}
}

// Taking the permissive half of a policy and dropping the other is the one
// answer that must not be given.
func TestAnApprovalPolicyIsNotHalfApplied(t *testing.T) {
	both := `{"type":"mcp","server_label":"x","server_url":"https://h/",
		"require_approval":{"always":{"tool_names":["delete_everything"]},"never":{"tool_names":["search"]}}}`
	if server, err := DecodeMCPTool(json.RawMessage(both)); err == nil {
		t.Fatalf("both halves were asked for and one was kept: %+v", server)
	}

	only := `{"type":"mcp","server_label":"x","server_url":"https://h/",
		"require_approval":{"always":{"tool_names":["delete_everything"]}}}`
	server, err := DecodeMCPTool(json.RawMessage(only))
	if err != nil {
		t.Fatal(err)
	}
	if !server.NeedsApproval() {
		t.Fatalf("%+v: a named always list is a request for approval", server)
	}

	// "never" naming nothing exempts nothing, so everything still waits.
	exempt := `{"type":"mcp","server_label":"x","server_url":"https://h/",
		"require_approval":{"never":{"tool_names":[]}}}`
	server, err = DecodeMCPTool(json.RawMessage(exempt))
	if err != nil {
		t.Fatal(err)
	}
	if !server.NeedsApproval() {
		t.Fatalf("%+v: an empty exemption list exempts nothing", server)
	}
}

// A tool_choice naming a hosted MCP server is this backend's own shape: it
// travels as written, exactly as an unmodelled tool_choice of any other kind
// does. Regression test for r3-wire-5.
func TestAToolChoiceNamingAnMCPServerIsCarriedNotRefused(t *testing.T) {
	r, _ := decode(t, `{"model":"gpt-5","input":"hi","tools":[
		{"type":"mcp","server_label":"dice","server_url":"https://tools.test/mcp"}],
		"tool_choice":{"type":"mcp","server_label":"dice"}}`)
	if r.ToolChoice != nil {
		t.Fatalf("choice = %+v: an mcp choice is not a modelled function choice", r.ToolChoice)
	}
	if string(r.Extra["tool_choice"]) != `{"type":"mcp","server_label":"dice"}` {
		t.Fatalf("carried = %s: it must reach the backend that can act on it", r.Extra["tool_choice"])
	}
	if r.ExtraFrom != Name {
		t.Fatalf("extra from = %q", r.ExtraFrom)
	}
}

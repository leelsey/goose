// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package geminiapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"unicode"
)

// Gemini's API reads a field by its proto name as well as by its JSON one,
// generation_config as generationConfig, and its own documentation writes a
// request both ways. jsonNames spells the JSON way every field whose place in
// a request goose knows, so that what reads the request reads one spelling,
// and the later of two spellings is the one read, as it is of one spelled
// twice; what a client wrote inside a value that is its own, such as a call's
// arguments or a schema's property names, is left as it was written.

// shapes names, for each kind of object a request holds, the fields that hold
// objects of a kind named here: "[]" after a kind is a list of them and "{}"
// an object whose values are. A field not named keeps its value as written,
// though its own name is spelled the JSON way.
var shapes = map[string]map[string]string{
	"request": {
		"contents": "content[]", "systemInstruction": "content", "tools": "tool[]",
		"toolConfig": "toolConfig", "generationConfig": "generationConfig",
		"safetySettings": "plain[]", "generateContentRequest": "request",
	},
	"content": {"parts": "part[]"},
	"part": {
		"inlineData": "plain", "fileData": "plain", "functionCall": "plain",
		"functionResponse": "functionResponse", "executableCode": "plain",
		"codeExecutionResult": "plain", "videoMetadata": "plain",
	},
	"functionResponse": {"parts": "part[]"},
	"tool":             {"functionDeclarations": "function[]"},
	"function":         {"parameters": "schema", "response": "schema"},
	"schema":           {"items": "schema", "anyOf": "schema[]", "properties": "schema{}"},
	"toolConfig":       {"functionCallingConfig": "plain", "retrievalConfig": "retrievalConfig"},
	"retrievalConfig":  {"latLng": "plain"},
	"generationConfig": {"responseSchema": "schema", "thinkingConfig": "plain", "imageConfig": "plain"},
	"plain":            {},
}

// jsonNames is body with every field it knows the place of spelled the JSON
// way, and says whether any was spelled otherwise. The body is read once,
// byte by byte, and copied as written but for the names respelt: a value is
// not read again for each object it sits in. A body that is not JSON is left
// as it came, for the decoder to refuse.
func jsonNames(body []byte) ([]byte, bool) {
	if bytes.IndexByte(body, '_') < 0 && !bytes.Contains(body, []byte(`\u005`)) {
		return body, false
	}
	r := respeller{in: body, out: make([]byte, 0, len(body))}
	if err := r.value("request", 0); err != nil || !r.changed {
		return body, false
	}
	r.space()
	if r.i != len(r.in) {
		return body, false
	}
	return r.out, true
}

// maxDepth is as deep as the decoder reads a body, past which it refuses one.
const maxDepth = 10000

// maxName is as long as a field name, quoted, that the scanner reads.
const maxName = 128

var errNotJSON = errors.New("not JSON")

type respeller struct {
	in      []byte
	i       int
	out     []byte
	changed bool
}

// space copies the white space before what comes next.
func (r *respeller) space() {
	for r.i < len(r.in) {
		switch r.in[r.i] {
		case ' ', '\t', '\n', '\r':
			r.out = append(r.out, r.in[r.i])
			r.i++
		default:
			return
		}
	}
}

// value copies one value of the kind named: an object of a kind respells its
// field names and reads each field's value by the kind shapes give it, a
// list of a kind reads each item so, and any other value, or one of a kind
// it is not, is copied as written.
func (r *respeller) value(kind string, depth int) error {
	if depth > maxDepth {
		return errNotJSON
	}
	r.space()
	if r.i >= len(r.in) {
		return errNotJSON
	}
	switch c := r.in[r.i]; {
	case c == '{':
		switch {
		case strings.HasSuffix(kind, "{}"):
			return r.object(depth, false, func(string) string { return strings.TrimSuffix(kind, "{}") })
		case kind != "" && !strings.HasSuffix(kind, "[]"):
			fields := shapes[kind]
			return r.object(depth, true, func(name string) string { return fields[name] })
		}
		return r.object(depth, false, func(string) string { return "" })
	case c == '[':
		item := ""
		if strings.HasSuffix(kind, "[]") {
			item = strings.TrimSuffix(kind, "[]")
		}
		return r.list(item, depth)
	case c == '"':
		_, err := r.str()
		return err
	default:
		start := r.i
		for r.i < len(r.in) && !strings.ContainsRune(" \t\n\r,]}", rune(r.in[r.i])) {
			r.i++
		}
		if r.i == start {
			return errNotJSON
		}
		r.out = append(r.out, r.in[start:r.i]...)
		return nil
	}
}

// object copies an object, respelling its keys where they are field names.
func (r *respeller) object(depth int, names bool, kindOf func(name string) string) error {
	r.out = append(r.out, '{')
	r.i++
	r.space()
	if r.i < len(r.in) && r.in[r.i] == '}' {
		r.out = append(r.out, '}')
		r.i++
		return nil
	}
	for {
		r.space()
		if r.i >= len(r.in) || r.in[r.i] != '"' {
			return errNotJSON
		}
		at := len(r.out)
		raw, err := r.str()
		if err != nil {
			return err
		}
		// No field goose knows has a name near this long, so a longer one is
		// left as written, and so is its value.
		var name string
		if len(raw) <= maxName && json.Unmarshal(raw, &name) != nil {
			return errNotJSON
		}
		if names && name != "" {
			if n := jsonName(name); n != name {
				quoted, _ := json.Marshal(n)
				r.out = append(r.out[:at], quoted...)
				name, r.changed = n, true
			}
		}
		r.space()
		if r.i >= len(r.in) || r.in[r.i] != ':' {
			return errNotJSON
		}
		r.out = append(r.out, ':')
		r.i++
		if err := r.value(kindOf(name), depth+1); err != nil {
			return err
		}
		r.space()
		if r.i >= len(r.in) {
			return errNotJSON
		}
		switch r.in[r.i] {
		case ',':
			r.out = append(r.out, ',')
			r.i++
		case '}':
			r.out = append(r.out, '}')
			r.i++
			return nil
		default:
			return errNotJSON
		}
	}
}

// list copies a list, reading each item as the kind named.
func (r *respeller) list(item string, depth int) error {
	r.out = append(r.out, '[')
	r.i++
	r.space()
	if r.i < len(r.in) && r.in[r.i] == ']' {
		r.out = append(r.out, ']')
		r.i++
		return nil
	}
	for {
		if err := r.value(item, depth+1); err != nil {
			return err
		}
		r.space()
		if r.i >= len(r.in) {
			return errNotJSON
		}
		switch r.in[r.i] {
		case ',':
			r.out = append(r.out, ',')
			r.i++
		case ']':
			r.out = append(r.out, ']')
			r.i++
			return nil
		default:
			return errNotJSON
		}
	}
}

// str copies a string and returns it as written, quotes and all.
func (r *respeller) str() ([]byte, error) {
	start := r.i
	r.i++
	for r.i < len(r.in) {
		switch r.in[r.i] {
		case '\\':
			r.i += 2
		case '"':
			r.i++
			raw := r.in[start:r.i]
			r.out = append(r.out, raw...)
			return raw, nil
		default:
			r.i++
		}
	}
	return nil, errNotJSON
}

// jsonName is a proto field name as its JSON name spells it: each letter after
// an underscore in capitals, and the underscores gone.
func jsonName(s string) string {
	if !strings.Contains(s, "_") || strings.HasPrefix(s, "_") {
		return s
	}
	var b strings.Builder
	up := false
	for _, r := range s {
		if r == '_' {
			up = true
			continue
		}
		if up {
			r = unicode.ToUpper(r)
			up = false
		}
		b.WriteRune(r)
	}
	return b.String()
}

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package geminiapi

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode"
)

// Gemini's API reads a field by its proto name as well as by its JSON one,
// generation_config as generationConfig, and its own documentation writes a
// request both ways. jsonNames spells the JSON way every field whose place in
// a request goose knows, so that what reads the request reads one spelling;
// what a client wrote inside a value that is its own, such as a call's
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
// way, and says whether any was spelled otherwise.
func jsonNames(body []byte) ([]byte, bool) {
	if bytes.IndexByte(body, '_') < 0 {
		return body, false
	}
	return respell(body, "request")
}

// respell spells the fields of raw, a value of the kind named, the JSON way,
// and says whether any was spelled otherwise. A value that is not what its
// kind says is left as it is, for the decoder to refuse or read as it would.
func respell(raw json.RawMessage, kind string) (json.RawMessage, bool) {
	switch {
	case strings.HasSuffix(kind, "[]"):
		var list []json.RawMessage
		if json.Unmarshal(raw, &list) != nil {
			return raw, false
		}
		changed := false
		for i, v := range list {
			var c bool
			list[i], c = respell(v, strings.TrimSuffix(kind, "[]"))
			changed = changed || c
		}
		if !changed {
			return raw, false
		}
		var b bytes.Buffer
		b.WriteByte('[')
		for i, v := range list {
			if i > 0 {
				b.WriteByte(',')
			}
			b.Write(v)
		}
		b.WriteByte(']')
		return b.Bytes(), true
	case strings.HasSuffix(kind, "{}"):
		return respellObject(raw, func(string) string { return strings.TrimSuffix(kind, "{}") }, false)
	}
	fields := shapes[kind]
	return respellObject(raw, func(name string) string { return fields[name] }, true)
}

type entry struct {
	key   string
	value json.RawMessage
}

// respellObject respells an object's values by the kind of each, and its keys
// too where they are field names, keeping them in the order written: where
// one field is spelled twice, the later spelling is the one read.
func respellObject(raw json.RawMessage, kindOf func(name string) string, names bool) (json.RawMessage, bool) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return raw, false
	}
	var entries []entry
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return raw, false
		}
		key, _ := tok.(string)
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return raw, false
		}
		entries = append(entries, entry{key, v})
	}
	changed := false
	for i, e := range entries {
		name := e.key
		if names {
			if n := jsonName(e.key); n != e.key && !spelled(entries, n) {
				name, changed = n, true
			}
		}
		if kind := kindOf(name); kind != "" {
			var c bool
			entries[i].value, c = respell(e.value, kind)
			changed = changed || c
		}
		entries[i].key = name
	}
	if !changed {
		return raw, false
	}
	var b bytes.Buffer
	b.WriteByte('{')
	for i, e := range entries {
		if i > 0 {
			b.WriteByte(',')
		}
		k, _ := json.Marshal(e.key)
		b.Write(k)
		b.WriteByte(':')
		b.Write(e.value)
	}
	b.WriteByte('}')
	return b.Bytes(), true
}

// spelled says the object already spells name, in any case, so a spelling
// respelt to it would be read in its place or beside it.
func spelled(entries []entry, name string) bool {
	for _, e := range entries {
		if strings.EqualFold(e.key, name) {
			return true
		}
	}
	return false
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

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package llm

import (
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strings"
)

type PartKind string

const (
	KindText       PartKind = "text"
	KindThinking   PartKind = "thinking"
	KindToolUse    PartKind = "tool_use"
	KindToolResult PartKind = "tool_result"
	KindImage      PartKind = "image"
	KindFile       PartKind = "file"
	KindRefusal    PartKind = "refusal"
	KindRaw        PartKind = "raw"
)

type Part interface {
	Kind() PartKind
	part()
}

// Family names the vendors whose signatures verify one another's. Anthropic
// documents its signatures as good on its own API, on Bedrock and on Vertex
// alike, so Claude on any of them is one family; OpenAI and Azure OpenAI are
// another, and Gemini on its own API or on Vertex a third. A signature minted
// by one family is refused by the others, whatever it is attached to.
type Family string

const (
	FamilyAnthropic Family = "anthropic"
	FamilyOpenAI    Family = "openai"
	FamilyGoogle    Family = "google"
)

type Text struct {
	Text string
	// Signature is Gemini's. It signs the reasoning behind the part it arrived
	// on, which is text or a call as often as a thought, and a replayed turn
	// that has lost it is refused. A text part may carry nothing else.
	Signature string
	// Signer is the family that minted Signature. Empty says nobody recorded
	// it, and such a signature is left for the backend to judge.
	Signer Family
	// Extra is what the vendor ExtraFrom names wrote beside the text that goose
	// does not model, such as Anthropic's citations, kept as written so a
	// client or backend on that vendor's wire is handed it whole. In a stream,
	// a field whose value is a list gathers the lists its deltas carry.
	Extra     map[string]json.RawMessage
	ExtraFrom string
}

type Thinking struct {
	// ID is the backend's own name for the block, where it gives one, so a
	// client on that backend's wire is handed the item it was issued.
	ID        string
	Text      string
	Signature string
	Signer    Family
	// Redacted is the block exactly as the backend spelled it. It is opaque and
	// a client hands it straight back, so nothing re-spells it on the way
	// through; a backend whose own wire spells it differently converts at its
	// own edge.
	Redacted []byte
}

type ToolUse struct {
	ID        string
	Name      string
	Args      json.RawMessage
	Index     *int
	Signature string
	Signer    Family
}

type ToolResult struct {
	ID      string
	Name    string
	Content []Part
	IsError bool
}

type Image struct {
	ID      string
	MIME    string
	Data    []byte
	URL     string
	Detail  string
	Prompt  string
	Index   *int
	Partial bool
	// Signature is Gemini's, on an image it generated: an edit of that image
	// on the next turn is refused without it.
	Signature string
	Signer    Family
}

// File is a document, a recording, a video or anything else a turn carries
// that is not an image: its bytes or where to fetch it, and the media type that
// says which. A file only one vendor can name, such as one it stores for its
// own callers, stays a Raw part on that vendor's wire.
type File struct {
	MIME string
	Data []byte
	URL  string
	// Name is the file's name or title, on a wire that has a field for one.
	Name string
	// Signature is Gemini's, as on an Image.
	Signature string
	Signer    Family
	// Extra is what the vendor ExtraFrom wrote beside the file that goose does
	// not model, such as whether a document may be cited, for that vendor's
	// wire to write back.
	Extra     map[string]json.RawMessage
	ExtraFrom string
}

type Refusal struct {
	Text string
}

type Raw struct {
	Vendor string
	Type   string
	JSON   json.RawMessage
}

func (*Text) Kind() PartKind       { return KindText }
func (*Thinking) Kind() PartKind   { return KindThinking }
func (*ToolUse) Kind() PartKind    { return KindToolUse }
func (*ToolResult) Kind() PartKind { return KindToolResult }
func (*Image) Kind() PartKind      { return KindImage }
func (*File) Kind() PartKind       { return KindFile }
func (*Refusal) Kind() PartKind    { return KindRefusal }
func (*Raw) Kind() PartKind        { return KindRaw }

func (*Text) part()       {}
func (*Thinking) part()   {}
func (*ToolUse) part()    {}
func (*ToolResult) part() {}
func (*Image) part()      {}
func (*File) part()       {}
func (*Refusal) part()    {}
func (*Raw) part()        {}

// MediaType is the image's media type as a backend reads one: lower case,
// without parameters, and jpeg however the caller spelled it. Where the
// caller's wire had no field for one, the bytes say what they are if they say
// anything; empty is a type nobody can tell.
func (i *Image) MediaType() string {
	switch mime := mediaType(i.MIME, i.Data); mime {
	case "image/jpg", "image/pjpeg":
		return "image/jpeg"
	default:
		return mime
	}
}

// MediaType is the file's media type as a backend reads one, as an image's is.
func (f *File) MediaType() string { return mediaType(f.MIME, f.Data) }

func mediaType(mime string, data []byte) string {
	mime, _, _ = strings.Cut(mime, ";")
	mime = strings.ToLower(strings.TrimSpace(mime))
	// A type that says only "bytes" says no more than none, and the bytes may.
	if (mime == "" || mime == "application/octet-stream") && len(data) > 0 {
		mime, _, _ = strings.Cut(http.DetectContentType(data), ";")
	}
	if mime == "application/octet-stream" {
		return ""
	}
	return mime
}

// IsImage says a media type is an image's, which travels as an Image rather
// than a File.
func IsImage(mime string) bool {
	mime, _, _ = strings.Cut(mime, ";")
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(mime)), "image/")
}

func TextOf(parts []Part) string {
	var b []byte
	for _, p := range parts {
		if t, ok := p.(*Text); ok {
			b = append(b, t.Text...)
		}
	}
	return string(b)
}

func RefusalOf(parts []Part) string {
	for _, p := range parts {
		if r, ok := p.(*Refusal); ok && r.Text != "" {
			return r.Text
		}
	}
	return ""
}

func ToolUses(parts []Part) []*ToolUse {
	var out []*ToolUse
	for _, p := range parts {
		if t, ok := p.(*ToolUse); ok {
			out = append(out, t)
		}
	}
	return out
}

func HasKind(parts []Part, k PartKind) bool {
	for _, p := range parts {
		if p.Kind() == k {
			return true
		}
	}
	return false
}

func clonePart(p Part) Part {
	switch v := p.(type) {
	case *Text:
		c := *v
		c.Extra = cloneExtra(v.Extra)
		return &c
	case *Thinking:
		c := *v
		c.Redacted = append([]byte(nil), v.Redacted...)
		return &c
	case *ToolUse:
		c := *v
		c.Args = append(json.RawMessage(nil), v.Args...)
		if v.Index != nil {
			i := *v.Index
			c.Index = &i
		}
		return &c
	case *ToolResult:
		c := *v
		c.Content = CloneParts(v.Content)
		return &c
	case *Image:
		c := *v
		c.Data = append([]byte(nil), v.Data...)
		if v.Index != nil {
			i := *v.Index
			c.Index = &i
		}
		return &c
	case *File:
		c := *v
		c.Data = append([]byte(nil), v.Data...)
		c.Extra = cloneExtra(v.Extra)
		return &c
	case *Refusal:
		c := *v
		return &c
	case *Raw:
		c := *v
		c.JSON = append(json.RawMessage(nil), v.JSON...)
		return &c
	default:
		return p
	}
}

func CloneParts(parts []Part) []Part {
	if parts == nil {
		return nil
	}
	out := make([]Part, len(parts))
	for i, p := range parts {
		out[i] = clonePart(p)
	}
	return out
}

func dropCode(k PartKind) string {
	switch k {
	case KindImage:
		return DropImage
	case KindFile:
		return DropFile
	case KindThinking:
		return DropThinking
	case KindToolUse:
		return DropToolCall
	case KindToolResult:
		return DropToolResult
	default:
		return DropUnknownBlock
	}
}

// TextOnly is the texts among parts, for a field that holds nothing else, and
// what the rest were, said as Flattened says it.
func TextOnly(parts []Part, provider, detail string) ([]Part, Diagnostics) {
	var texts []Part
	for _, p := range parts {
		if p.Kind() == KindText {
			texts = append(texts, p)
		}
	}
	return texts, notText(parts, provider, detail)
}

// Flattened names what flattening parts into one text loses: every part that
// is not a text, and what a vendor wrote beside a text, which goes as its
// words alone.
func Flattened(parts []Part, provider, detail string) Diagnostics {
	beside := map[string]json.RawMessage{}
	for _, p := range parts {
		if t, ok := p.(*Text); ok {
			maps.Copy(beside, t.Extra)
		}
	}
	out := notText(parts, provider, detail)
	if len(beside) > 0 {
		out = append(out, Diagnostic{
			Code: DropExtraField, Class: ClassContent, Stage: StageRequest,
			Severity: SeverityLoss, Provider: provider, Field: ExtraFields(beside),
			Detail: "this field takes a text as its words alone, so what was written beside it did not travel",
		})
	}
	return out
}

func notText(parts []Part, provider, detail string) Diagnostics {
	var out Diagnostics
	seen := map[PartKind]bool{}
	for _, p := range parts {
		k := p.Kind()
		if k == KindText || seen[k] {
			continue
		}
		seen[k] = true
		out = append(out, Diagnostic{
			Code: dropCode(k), Class: ClassContent, Stage: StageRequest,
			Severity: SeverityLoss, Provider: provider, Field: string(k), Detail: detail,
		})
	}
	return out
}

func cloneExtra(m map[string]json.RawMessage) map[string]json.RawMessage {
	if m == nil {
		return nil
	}
	c := make(map[string]json.RawMessage, len(m))
	for k, v := range m {
		c[k] = append(json.RawMessage(nil), v...)
	}
	return c
}

// ExtraFields names the fields carried beside a text, in order, as a
// diagnostic's Field does. A long list is cut short and says how much it left
// out, since the names are a backend's to choose.
func ExtraFields(m map[string]json.RawMessage) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var b strings.Builder
	for i, k := range keys {
		if b.Len()+len(k)+1 > maxExtraNames {
			fmt.Fprintf(&b, "… and %d more", len(keys)-i)
			break
		}
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(k)
	}
	return b.String()
}

const maxExtraNames = 120

// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"cmp"
	"encoding/json"
	"maps"
	"slices"
	"sort"

	"github.com/leelsey/goose/llm"
)

const DefaultMaxBuffer = 32 << 20

type Folder struct {
	max      int
	spent    int
	crowded  bool
	recorder llm.Recorder

	choices map[int]*choice
	order   []int

	stop  llm.StopReason
	block *llm.Block
	err   *llm.Error
	diags llm.Diagnostics
	// own is what the folder noted itself, apart from what the frames it was
	// given carried.
	own   llm.Diagnostics
	extra map[string]json.RawMessage
	// replaced are the fields beside a text whose value a later delta's
	// replaced, named once the answer is read.
	replaced map[string]json.RawMessage
	// unfinishedSaid says the stream folded already said it ended without a
	// finish reason, so the folder does not say so again.
	unfinishedSaid bool
}

type FoldOptions struct {
	MaxBufferBytes int
	Recorder       llm.Recorder
}

type choice struct {
	parts    []llm.Part
	tools    map[int]*llm.ToolUse
	current  int
	nextTool int
	images   map[string]*llm.Image
	openImg  *llm.Image
	role     llm.Role
	stop     llm.StopReason
	stopSeq  string
	full     bool

	run     []byte
	runPart llm.Part

	// unsigned are where the thinking awaiting its signature sits, latest
	// last, so a signature finds the one it closes without reading back.
	unsigned []int
}

// A long answer arrives as thousands of small deltas. Adding each to the part's
// string re-allocates and copies everything before it, so the text is gathered
// in one buffer and written back once, when the answer is read.
func (c *choice) appendTo(p llm.Part, text string) {
	if c.runPart != p {
		c.flush()
		c.runPart = p
		c.run = append(c.run[:0], textOf(p)...)
	}
	c.run = append(c.run, text...)
}

func (c *choice) flush() {
	if c.runPart == nil {
		return
	}
	switch v := c.runPart.(type) {
	case *llm.Text:
		v.Text = string(c.run)
	case *llm.Refusal:
		v.Text = string(c.run)
	case *llm.Thinking:
		v.Text = string(c.run)
	}
	c.runPart, c.run = nil, c.run[:0]
}

func textOf(p llm.Part) string {
	switch v := p.(type) {
	case *llm.Text:
		return v.Text
	case *llm.Refusal:
		return v.Text
	case *llm.Thinking:
		return v.Text
	}
	return ""
}

func NewFolder(opts FoldOptions) *Folder {
	if opts.MaxBufferBytes <= 0 {
		opts.MaxBufferBytes = DefaultMaxBuffer
	}
	return &Folder{max: opts.MaxBufferBytes, recorder: opts.Recorder, choices: map[int]*choice{}}
}

// note keeps what the folder found itself in one place: the recorder it was
// handed, which holds everything else noted of the attempt, or failing one the
// answer. A caller reads the two together, so a note kept in both was read
// twice.
func (f *Folder) note(d llm.Diagnostic) {
	if f.recorder != nil {
		f.recorder.Note(d)
		return
	}
	f.diags = f.diags.Add(d)
	f.own = f.own.Add(d)
}

func (f *Folder) Add(fr *llm.Frame) {
	if fr == nil {
		return
	}
	if fr.Err != nil && f.err == nil {
		f.err = fr.Err
	}
	if len(fr.Diagnostics) > 0 {
		f.diags = f.diags.Add(fr.Diagnostics...)
	}
	if fr.Block != nil {
		f.block = fr.Block
	}
	if len(fr.Extra) > 0 && f.extra == nil {
		f.extra = fr.Extra
	}
	if fr.Block != nil && len(fr.Delta) == 0 && fr.Choice == nil {
		if fr.Stop != llm.StopNone {
			f.stop = fr.Stop
		}
		return
	}
	if fr.Stop == llm.StopNone && len(fr.Delta) == 0 && fr.Role == "" {
		return
	}

	c := f.choice(fr.ChoiceIndex())
	if c == nil {
		if !f.crowded {
			f.crowded = true
			f.note(llm.Diagnostic{
				Code: llm.DropCandidate, Class: llm.ClassContent, Stage: llm.StageResponse,
				Severity: llm.SeverityLoss,
				Detail:   "the backend named more candidates than one answer can hold, so the rest were dropped",
			})
		}
		return
	}
	if fr.Role != "" {
		c.role = fr.Role
	}
	for _, p := range fr.Delta {
		f.merge(c, p)
	}
	if fr.Stop != llm.StopNone {
		c.stop = fr.Stop
		if fr.StopSequence != "" {
			c.stopSeq = fr.StopSequence
		}
	}
}

// The candidate index is the upstream's to choose, and every distinct one costs
// a choice that lives as long as the answer. This sits above the most any
// backend advertises it will serve (128, provider/openai), so a request goose
// accepted is always foldable; past it the upstream is naming candidates
// nobody asked for.
const maxChoices = 256

// choice returns nil once the cap is reached, because there is no honest place
// to put a candidate goose cannot hold: folding it into another one would splice
// two answers together and overwrite the first one's finish reason.
func (f *Folder) choice(i int) *choice {
	c, ok := f.choices[i]
	if !ok {
		if len(f.choices) >= maxChoices {
			return nil
		}
		c = &choice{tools: map[int]*llm.ToolUse{}, images: map[string]*llm.Image{}, current: -1, role: llm.RoleAssistant}
		f.choices[i] = c
		f.order = append(f.order, i)
	}
	return c
}

// The budget is for the whole answer. Charging it per candidate would let an
// upstream that names candidates freely hold max bytes for each of them.
func (f *Folder) grow(c *choice, n int, what string) bool {
	// Once this candidate is full, saying so again for every delta that
	// follows costs more to hold than the text it refused.
	if c.full {
		return false
	}
	if f.spent+n > f.max {
		c.full = true
		f.note(llm.Diagnostic{
			Code: llm.WireBufferFull, Class: llm.ClassContent, Stage: llm.StageResponse,
			Severity: llm.SeverityLoss, Field: what,
			Detail: "accumulated response exceeded the buffer limit",
		})
		return false
	}
	f.spent += n
	return true
}

func (f *Folder) merge(c *choice, p llm.Part) {
	switch v := p.(type) {
	case *llm.Text:
		f.mergeText(c, v)

	case *llm.Thinking:
		f.mergeThinking(c, v)

	case *llm.Refusal:
		if v.Text == "" || !f.grow(c, len(v.Text), "refusal") {
			return
		}
		if last, ok := lastOf[*llm.Refusal](c.parts); ok {
			c.appendTo(last, v.Text)
			return
		}
		c.parts = append(c.parts, &llm.Refusal{Text: v.Text})

	case *llm.ToolUse:
		f.mergeTool(c, v)

	case *llm.Image:
		f.mergeImage(c, v)

	case *llm.File:
		// A file arrives whole, so there is nothing to gather it with.
		if f.grow(c, len(v.Data), "file") {
			c.parts = append(c.parts, v)
		}

	case *llm.ToolResult:
		c.parts = append(c.parts, v)

	case *llm.Raw:
		// A block carried as written is held to the buffer as a text is.
		if f.grow(c, len(v.JSON), "block") {
			c.parts = append(c.parts, v)
		}
	}
}

func (f *Folder) mergeThinking(c *choice, v *llm.Thinking) {
	if len(v.Redacted) > 0 {
		c.parts = append(c.parts, &llm.Thinking{Redacted: append([]byte(nil), v.Redacted...)})
		return
	}
	if v.Text != "" {
		if !f.grow(c, len(v.Text), "thinking") {
			return
		}
		if last, ok := lastOf[*llm.Thinking](c.parts); ok && last.Signature == "" && len(last.Redacted) == 0 && sameItem(last, v) {
			last.ID = cmp.Or(last.ID, v.ID)
			c.appendTo(last, v.Text)
		} else {
			c.unsigned = append(c.unsigned, len(c.parts))
			c.parts = append(c.parts, &llm.Thinking{ID: v.ID, Text: v.Text})
		}
	}
	if v.Signature == "" || !f.grow(c, len(v.Signature), "thinking") {
		return
	}
	if n := len(c.unsigned); n > 0 {
		if t := c.parts[c.unsigned[n-1]].(*llm.Thinking); sameItem(t, v) {
			c.unsigned = c.unsigned[:n-1]
			t.ID = cmp.Or(t.ID, v.ID)
			t.Signature, t.Signer = v.Signature, v.Signer
			return
		}
	}
	c.parts = append(c.parts, &llm.Thinking{ID: v.ID, Signature: v.Signature, Signer: v.Signer})
}

// sameItem says whether a delta continues a thinking part. A backend that names
// its reasoning items names each delta's, and one that does not leaves it to
// the order they arrive in.
func sameItem(t, v *llm.Thinking) bool {
	return t.ID == "" || v.ID == "" || t.ID == v.ID
}

func (f *Folder) mergeTool(c *choice, v *llm.ToolUse) {
	var idx int
	switch {
	case v.Index != nil:
		idx = *v.Index
		if idx >= c.nextTool {
			c.nextTool = idx + 1
		}
	case v.ID != "" && c.current >= 0 && c.tools[c.current] != nil && c.tools[c.current].ID == v.ID:
		idx = c.current
	case v.ID != "" || v.Name != "":
		idx = c.nextTool
		c.nextTool++
	case c.current >= 0:
		idx = c.current
	default:
		idx = c.nextTool
		c.nextTool++
	}
	c.current = idx

	t, ok := c.tools[idx]
	if !ok {
		i := idx
		t = &llm.ToolUse{Index: &i}
		c.tools[idx] = t
		c.parts = append(c.parts, t)
	}
	if v.ID != "" {
		t.ID = v.ID
	}
	if v.Name != "" {
		t.Name = v.Name
	}
	if len(v.Args) > 0 && f.grow(c, len(v.Args), "tool_arguments") {
		t.Args = append(t.Args, v.Args...)
	}
}

func (f *Folder) mergeImage(c *choice, v *llm.Image) {
	key := v.ID
	var img *llm.Image
	switch {
	case key != "":
		img = c.images[key]
	case c.openImg != nil:
		img = c.openImg
	}
	if img == nil {
		img = &llm.Image{ID: v.ID, MIME: v.MIME, URL: v.URL, Detail: v.Detail, Prompt: v.Prompt, Index: v.Index}
		c.parts = append(c.parts, img)
		if key != "" {
			c.images[key] = img
		}
		c.openImg = img
	}
	if n := len(v.Data) - len(img.Data); len(v.Data) > 0 && (n <= 0 || f.grow(c, n, "image")) {
		img.Data = append(img.Data[:0:0], v.Data...)
	}
	if v.MIME != "" {
		img.MIME = v.MIME
	}
	if v.Prompt != "" {
		img.Prompt = v.Prompt
	}
	if !v.Partial {
		img.Partial = false
		if c.openImg == img {
			c.openImg = nil
		}
		return
	}
	img.Partial = true
}

func (f *Folder) Response(meta llm.StreamMeta, usage llm.Usage) *llm.Response {
	resp := &llm.Response{
		ID:        meta.ID,
		Provider:  meta.Provider,
		Model:     meta.Model,
		Requested: meta.Requested,
		Created:   meta.Created,
		Session:   meta.Session,
		Usage:     usage,
		Stop:      f.stop,
		Block:     f.block,
		Extra:     f.extra,
	}
	if resp.Extra == nil {
		resp.Extra = meta.Extra
	}
	if len(f.order) == 0 && f.stop == llm.StopNone && f.block == nil && f.err == nil && !f.unfinishedSaid {
		f.note(llm.Diagnostic{
			Code: llm.WireNoFinish, Class: llm.ClassTransport, Stage: llm.StageResponse,
			Severity: llm.SeverityLoss, Provider: meta.Provider,
			Detail: "stream delivered no content and no finish reason",
		})
	}
	if len(f.replaced) > 0 {
		d := Replaced(slices.Collect(maps.Keys(f.replaced)), llm.StageResponse)
		d.Provider = meta.Provider
		f.note(d)
	}
	sort.Ints(f.order)
	for _, i := range f.order {
		c := f.choices[i]
		c.flush()
		stop := c.stop
		if stop == llm.StopNone {
			stop = llm.StopUnknown
			if !f.unfinishedSaid {
				f.note(llm.Diagnostic{
					Code: llm.WireNoFinish, Class: llm.ClassTransport, Stage: llm.StageResponse,
					Severity: llm.SeverityLoss, Provider: meta.Provider,
					Detail: "stream ended without a finish reason",
				})
			}
		}
		role := c.role
		if role == "" {
			role = llm.RoleAssistant
		}
		resp.Choices = append(resp.Choices, llm.Choice{
			Index:        i,
			Message:      llm.Message{Role: role, Content: c.parts},
			Stop:         stop,
			StopSequence: c.stopSeq,
		})
	}
	resp.Diagnostics = append(resp.Diagnostics, f.diags...)
	return resp
}

func (f *Folder) Err() *llm.Error { return f.err }

func Fold(s *llm.Stream, opts FoldOptions) (*llm.Response, error) {
	f := NewFolder(opts)
	for fr := range s.Frames() {
		f.Add(fr)
	}
	f.unfinishedSaid = s.Diagnostics().Has(llm.WireNoFinish)
	resp := f.Response(s.Meta(), s.Usage())
	resp.Whole = s.Whole()
	// The stream keeps every frame's notes as well as its own, so the answer
	// takes those and what the folder noted itself. The folder's copy of the
	// frames' notes as well counted each of them twice.
	resp.Diagnostics = append(append(llm.Diagnostics(nil), f.own...), s.Diagnostics()...)
	resp.Attempts = append(resp.Attempts, s.Attempts()...)
	err := s.Err()
	if err == nil && f.Err() != nil {
		err = f.Err()
	}
	if cerr := s.Close(); err == nil && cerr != nil {
		err = cerr
	}
	resp.Usage = s.Usage()
	return resp, err
}

// mergeText gathers a text's deltas into one part, with what each carries
// beside its text: a signature, which arrives on the last delta of the text it
// signs and so closes it, and the fields a vendor wrote beside it, whose lists
// grow by what each delta adds.
func (f *Folder) mergeText(c *choice, v *llm.Text) {
	extra := 0
	for _, raw := range v.Extra {
		extra += len(raw)
	}
	if v.Text == "" && v.Signature == "" && extra == 0 || !f.grow(c, len(v.Text)+extra, "text") {
		return
	}
	last, ok := lastOf[*llm.Text](c.parts)
	if !ok || last.Signature != "" ||
		len(v.Extra) > 0 && len(last.Extra) > 0 && v.ExtraFrom != last.ExtraFrom {
		last = &llm.Text{}
		c.parts = append(c.parts, last)
	}
	if v.Text != "" {
		c.appendTo(last, v.Text)
	}
	if v.Signature != "" {
		last.Signature, last.Signer = v.Signature, v.Signer
	}
	if len(v.Extra) > 0 {
		last.ExtraFrom = v.ExtraFrom
		var lost []string
		last.Extra, lost = GatherExtra(last.Extra, v.Extra)
		for _, k := range lost {
			if f.replaced == nil {
				f.replaced = map[string]json.RawMessage{}
			}
			f.replaced[k] = nil
		}
	}
}

func lastOf[T llm.Part](parts []llm.Part) (T, bool) {
	var zero T
	if len(parts) == 0 {
		return zero, false
	}
	v, ok := parts[len(parts)-1].(T)
	return v, ok
}

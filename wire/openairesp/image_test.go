// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package openairesp

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/wire"
)

func TestAGeneratedImageIsRendered(t *testing.T) {
	out, diags, err := New(Options{}).EncodeResponse(&llm.Response{
		Model: "gpt-image-1",
		Choices: []llm.Choice{{Message: llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{
			&llm.Image{ID: "ig_1", MIME: "image/png", Data: []byte{1, 2, 3}, Prompt: "a goose, rewritten"},
		}}, Stop: llm.StopEnd}},
	}, wire.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if diags.Has(llm.DropImage) {
		t.Fatalf("the image was dropped: %v", diags.Codes())
	}
	body := string(out.Body)
	for _, want := range []string{
		`"type":"image_generation_call"`,
		`"result":"` + base64.StdEncoding.EncodeToString([]byte{1, 2, 3}) + `"`,
		`"output_format":"png"`,
		`"revised_prompt":"a goose, rewritten"`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("body is missing %s:\n%s", want, body)
		}
	}
}

func TestAStreamedImageIsAnnouncedAndCompleted(t *testing.T) {
	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "gpt-image-1"}, []*llm.Frame{
		{Delta: []llm.Part{&llm.Image{ID: "ig_1", MIME: "image/png", Data: []byte{9}, Partial: true}}},
		{Delta: []llm.Part{&llm.Image{ID: "ig_1", MIME: "image/png", Data: []byte{9, 9}, Prompt: "rewritten"}}},
		{Stop: llm.StopEnd},
	})
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var w wire.BufferWriter
	if _, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{}, &w); err != nil {
		t.Fatal(err)
	}
	body := w.Body.String()
	for _, want := range []string{
		"response.image_generation_call.in_progress",
		"response.image_generation_call.partial_image",
		"response.image_generation_call.completed",
		`"partial_image_index":0`,
		`"result":"` + base64.StdEncoding.EncodeToString([]byte{9, 9}) + `"`,
		`"revised_prompt":"rewritten"`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("stream is missing %s:\n%s", want, body)
		}
	}
	last := lastEvent(t, body, "response.completed")
	if !strings.Contains(last, `"type":"image_generation_call"`) {
		t.Errorf("terminal response omits the image:\n%s", last)
	}
}

// An image given only by its address, as Gemini's file data is, has no bytes
// for an image_generation_call to carry. It was written as one with an empty
// result, or streamed as nothing at all, and neither said so.
func TestAnImageWithoutItsBytesIsNamedLost(t *testing.T) {
	img := &llm.Image{MIME: "image/png", URL: "https://files.test/cat.png"}

	out, diags, err := New(Options{}).EncodeResponse(&llm.Response{Model: "m", Choices: []llm.Choice{{
		Message: llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{&llm.Text{Text: "here"}, img}}, Stop: llm.StopEnd,
	}}}, wire.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !diags.Has(llm.DropImage) {
		t.Errorf("unary diagnostics = %v: the image was lost and nothing said so", diags.Codes())
	}
	if body := string(out.Body); strings.Contains(body, "image_generation_call") || !strings.Contains(body, `"text":"here"`) {
		t.Errorf("unary body = %s: an image with no bytes is no generated image, and the text still goes", body)
	}

	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, []*llm.Frame{
		{Delta: []llm.Part{&llm.Text{Text: "here"}}},
		{Delta: []llm.Part{img}},
		{Stop: llm.StopEnd},
	})
	var w wire.BufferWriter
	sdiags, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{Stream: true}, &w)
	if err != nil {
		t.Fatal(err)
	}
	if !sdiags.Has(llm.DropImage) {
		t.Errorf("stream diagnostics = %v: the image was lost and nothing said so", sdiags.Codes())
	}
	if body := w.Body.String(); strings.Contains(body, "image_generation_call") || !strings.Contains(body, "response.completed") {
		t.Errorf("stream = %s", body)
	}
}

func lastEvent(t *testing.T, body, name string) string {
	t.Helper()
	var found string
	for _, line := range strings.Split(body, "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		var probe struct {
			Type string `json:"type"`
		}
		if json.Unmarshal([]byte(data), &probe) == nil && probe.Type == name {
			found = data
		}
	}
	if found == "" {
		t.Fatalf("no %s event in:\n%s", name, body)
	}
	return found
}

func TestTwoGeneratedImagesAreTwoItems(t *testing.T) {
	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "gpt-image-1"}, []*llm.Frame{
		{Delta: []llm.Part{&llm.Image{ID: "ig_1", MIME: "image/png", Data: []byte{1}}}},
		{Delta: []llm.Part{&llm.Image{ID: "ig_2", MIME: "image/png", Data: []byte{2}}}},
		{Stop: llm.StopEnd},
	})
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var w wire.BufferWriter
	if _, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{}, &w); err != nil {
		t.Fatal(err)
	}
	last := lastEvent(t, w.Body.String(), "response.completed")
	var env struct {
		Response struct {
			Output []struct {
				Type   string `json:"type"`
				ID     string `json:"id"`
				Result string `json:"result"`
			} `json:"output"`
		} `json:"response"`
	}
	if err := json.Unmarshal([]byte(last), &env); err != nil {
		t.Fatal(err)
	}
	var images []string
	for _, it := range env.Response.Output {
		if it.Type == "image_generation_call" {
			images = append(images, it.ID+":"+it.Result)
		}
	}
	if len(images) != 2 {
		t.Fatalf("images = %v", images)
	}
	if images[0] != "ig_1:"+base64.StdEncoding.EncodeToString([]byte{1}) ||
		images[1] != "ig_2:"+base64.StdEncoding.EncodeToString([]byte{2}) {
		t.Fatalf("images = %v", images)
	}
}

func TestSequenceNumbersStartAtZeroAndDoNotSkip(t *testing.T) {
	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, []*llm.Frame{
		{Delta: []llm.Part{&llm.Text{Text: "hi"}}},
		{Stop: llm.StopEnd},
	})
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var w wire.BufferWriter
	if _, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{}, &w); err != nil {
		t.Fatal(err)
	}
	want := 0
	for _, line := range strings.Split(w.Body.String(), "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		var ev struct {
			Sequence *int `json:"sequence_number"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil || ev.Sequence == nil {
			continue
		}
		if *ev.Sequence != want {
			t.Fatalf("sequence_number = %d, want %d\n%s", *ev.Sequence, want, w.Body.String())
		}
		want++
	}
	if want == 0 {
		t.Fatal("no numbered events")
	}
}

func TestAnAnswerThatOutgrowsTheBudgetIsReportedIncomplete(t *testing.T) {
	long := strings.Repeat("x", 64)
	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, []*llm.Frame{
		{Delta: []llm.Part{&llm.Text{Text: long}}},
		{Delta: []llm.Part{&llm.Text{Text: long}}},
		{Stop: llm.StopEnd},
	})
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var w wire.BufferWriter
	diags, err := New(Options{MaxBuffer: 80}).EncodeStream(context.Background(), s, wire.Options{}, &w)
	if err != nil {
		t.Fatal(err)
	}
	body := w.Body.String()
	if strings.Count(body, long) < 2 {
		t.Errorf("a delta was withheld:\n%s", body)
	}
	if !strings.Contains(body, "response.incomplete") {
		t.Errorf("the terminal event did not say the object is short:\n%s", body)
	}
	if !strings.Contains(body, `"reason":"max_output_tokens"`) {
		t.Errorf("no reason on the terminal event:\n%s", body)
	}
	if !diags.Has(llm.WireBufferFull) {
		t.Errorf("diagnostics = %v", diags.Codes())
	}
}

func TestAnImageIsNotChargedToTheTextBudget(t *testing.T) {
	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, []*llm.Frame{
		{Delta: []llm.Part{&llm.Image{ID: "ig_1", MIME: "image/png", Data: make([]byte, 4096)}}},
		{Delta: []llm.Part{&llm.Text{Text: "small"}}},
		{Stop: llm.StopEnd},
	})
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var w wire.BufferWriter
	diags, err := New(Options{MaxBuffer: 64}).EncodeStream(context.Background(), s, wire.Options{}, &w)
	if err != nil {
		t.Fatal(err)
	}
	if diags.Has(llm.WireBufferFull) {
		t.Errorf("the picture spent the allowance the text is rebuilt from")
	}
	if !strings.Contains(w.Body.String(), "response.completed") {
		t.Errorf("the answer was reported short:\n%s", w.Body.String())
	}
}

func TestAFailedGenerationIsNotCompleted(t *testing.T) {
	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, []*llm.Frame{
		{Delta: []llm.Part{&llm.Text{Text: "half"}}},
		{Stop: llm.StopError, TurnEnd: true},
	})
	if err := s.Prime(); err != nil {
		t.Fatal(err)
	}
	var w wire.BufferWriter
	if _, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{}, &w); err != nil {
		t.Fatal(err)
	}
	body := w.Body.String()
	if strings.Contains(body, "response.completed") {
		t.Errorf("a failed generation was delivered as an answer:\n%s", body)
	}
	if !strings.Contains(body, "response.failed") {
		t.Errorf("the failure was not named:\n%s", body)
	}
}

// What did not fit is a loss whatever the answer stopped on, and a strict
// caller is refused it rather than told after the stream has closed.
func TestAnAnswerThatOutgrowsTheBudgetIsALossWhateverItStoppedOn(t *testing.T) {
	long := strings.Repeat("x", 64)
	for _, strict := range []bool{false, true} {
		s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, []*llm.Frame{
			{Delta: []llm.Part{&llm.Text{Text: long}}},
			{Delta: []llm.Part{&llm.Text{Text: long}}},
			{Stop: llm.StopLength},
		})
		s.Enforce(llm.LossPolicy{Strict: strict}, llm.Renders{})
		if err := s.Prime(); err != nil {
			t.Fatal(err)
		}
		var w wire.BufferWriter
		diags, err := New(Options{MaxBuffer: 80}).EncodeStream(context.Background(), s, wire.Options{}, &w)
		if !diags.Has(llm.WireBufferFull) {
			t.Fatalf("strict=%v: diagnostics = %v: a stream stopped for length lost what did not fit without a word", strict, diags.Codes())
		}
		if refused := err != nil || strings.Contains(w.Body.String(), `"type":"error"`) || strings.Contains(w.Body.String(), "response.failed"); refused != strict {
			t.Fatalf("strict=%v: refused = %v (err = %v):\n%s", strict, refused, err, w.Body.String())
		}
	}
}

// Fields beside a text gather as the text does, and are charged as it is.
func TestFieldsBesideAStreamedTextGatherAndAreCharged(t *testing.T) {
	frames := func(probs string) []*llm.Frame {
		return []*llm.Frame{
			{Delta: []llm.Part{&llm.Text{Text: "Alpha", Extra: map[string]json.RawMessage{"logprobs": json.RawMessage(`[{"token":"Alpha"}]`)}, ExtraFrom: Name}}},
			{Delta: []llm.Part{&llm.Text{Text: "Bravo", Extra: map[string]json.RawMessage{"logprobs": json.RawMessage(probs)}, ExtraFrom: Name}}},
			{Stop: llm.StopEnd},
		}
	}
	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, frames(`[{"token":"Bravo"}]`))
	_ = s.Prime()
	var w wire.BufferWriter
	if _, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{}, &w); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(w.Body.String(), `"logprobs":[{"token":"Alpha"},{"token":"Bravo"}]`) {
		t.Fatalf("the first text's logprobs were replaced by the second's:\n%s", w.Body.String())
	}
	s = llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, frames(`[`+strings.Repeat(`{"token":"x"},`, 40)+`{"token":"y"}]`))
	_ = s.Prime()
	w = wire.BufferWriter{}
	diags, _ := New(Options{MaxBuffer: 64}).EncodeStream(context.Background(), s, wire.Options{}, &w)
	if !diags.Has(llm.WireBufferFull) {
		t.Fatalf("diagnostics = %v: fields past the budget were held without being charged", diags.Codes())
	}
}

// Texts written as one part keep one value of a field each wrote beside it,
// and the values that did not travel are named.
func TestFieldsStreamedTextsWroteDifferentlyAreNamed(t *testing.T) {
	for _, c := range []struct {
		a, b string
		lost bool
	}{{`"a"`, `"b"`, true}, {`"a"`, `"a"`, false}} {
		s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, []*llm.Frame{
			{Delta: []llm.Part{&llm.Text{Text: "Alpha", Extra: map[string]json.RawMessage{"seed": json.RawMessage(c.a)}, ExtraFrom: Name}}},
			{Delta: []llm.Part{&llm.Text{Text: "Bravo", Extra: map[string]json.RawMessage{"seed": json.RawMessage(c.b)}, ExtraFrom: Name}}},
			{Stop: llm.StopEnd},
		})
		_ = s.Prime()
		var w wire.BufferWriter
		diags, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{}, &w)
		if err != nil || diags.Has(llm.DropExtraField) != c.lost {
			t.Fatalf("%s then %s: diagnostics = %v (%v)", c.a, c.b, diags.Codes(), err)
		}
	}
}

// A field whose earlier value a text would replace is weighed before the text
// is written, so a policy that will not take the loss is not served the text.
func TestAFieldATextWouldReplaceIsWeighedBeforeTheText(t *testing.T) {
	s := llm.StaticStream(llm.StreamMeta{ID: "resp_1", Model: "m"}, []*llm.Frame{
		{Delta: []llm.Part{&llm.Text{Text: "Alpha", Extra: map[string]json.RawMessage{"seed": json.RawMessage(`"a"`)}, ExtraFrom: Name}}},
		{Delta: []llm.Part{&llm.Text{Text: "Bravo", Extra: map[string]json.RawMessage{"seed": json.RawMessage(`"b"`)}, ExtraFrom: Name}}},
		{Stop: llm.StopEnd},
	})
	_ = s.Prime()
	s.Enforce(llm.LossPolicy{Deny: []string{llm.DropExtraField}}, llm.Renders{})
	var w wire.BufferWriter
	_, err := New(Options{}).EncodeStream(context.Background(), s, wire.Options{}, &w)
	if err == nil || strings.Contains(w.Body.String(), "Bravo") {
		t.Fatalf("err = %v: the text was written before the loss it carried was weighed:\n%s", err, w.Body.String())
	}
}

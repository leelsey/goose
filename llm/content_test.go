// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package llm

import (
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestAnImagesMediaTypeIsSpelledAsABackendReadsIt(t *testing.T) {
	png := []byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
	pdf := []byte("%PDF-1.4\n1 0 obj<<>>endobj\n")
	for name, c := range map[string]struct {
		img  Image
		want string
	}{
		"as sent":            {Image{MIME: "image/webp"}, "image/webp"},
		"upper case":         {Image{MIME: "IMAGE/PNG"}, "image/png"},
		"with parameters":    {Image{MIME: "image/png; charset=binary"}, "image/png"},
		"jpg":                {Image{MIME: "image/jpg"}, "image/jpeg"},
		"progressive jpeg":   {Image{MIME: "image/pjpeg"}, "image/jpeg"},
		"not an image":       {Image{MIME: "application/pdf", Data: png}, "application/pdf"},
		"sniffed image":      {Image{Data: png}, "image/png"},
		"sniffed document":   {Image{Data: pdf}, "application/pdf"},
		"nothing to sniff":   {Image{URL: "https://leelsey.com/a"}, ""},
		"bytes nobody knows": {Image{Data: []byte{0, 1, 2, 3}}, ""},
		"declared unknown":   {Image{MIME: "application/octet-stream"}, ""},
		"declared as bytes":  {Image{MIME: "application/octet-stream", Data: png}, "image/png"},
	} {
		if got := c.img.MediaType(); got != c.want {
			t.Errorf("%s: MediaType() = %q, want %q", name, got, c.want)
		}
	}
}

func TestAFileTypeIsReadByItsFamilyOrByAnyType(t *testing.T) {
	for _, c := range []struct {
		types []string
		mime  string
		reads bool
	}{
		{[]string{"application/pdf"}, "application/pdf", true},
		{[]string{"audio/*"}, "audio/wav", true},
		{[]string{"audio/*"}, "video/mp4", false},
		{[]string{"*/*"}, "application/x-python", true},
		{[]string{"*/*"}, "", false},
		{nil, "application/pdf", false},
	} {
		if got := (Capabilities{FileTypes: c.types}).TakesFile(c.mime); got != c.reads {
			t.Errorf("%v reads %q = %v", c.types, c.mime, got)
		}
	}
}

func TestARepeatedDiagnosticStandsForTheOneItRepeats(t *testing.T) {
	var d Diagnostics
	for range 5 {
		d = d.Add(Diagnostic{Code: DropExtraField, Field: "bar,foo", Count: 2})
	}
	d = d.Add(Diagnostic{Code: DropUnknownBlock})
	if len(d) != 2 || d[0].Count != 2 {
		t.Fatalf("diagnostics = %+v: two fields repeated are still two fields", d)
	}
}

// However many distinct diagnostics a backend makes a stream gather, the list
// holds so many and one of each kind past them, which a policy weighs as it
// would the rest.
func TestDiagnosticsABackendNamesWithoutEndAreBounded(t *testing.T) {
	var d Diagnostics
	for i := range 100000 {
		d = d.Add(Diagnostic{Code: DropUnknownBlock, Class: ClassContent, Severity: SeverityLoss, Field: strconv.Itoa(i)})
	}
	d = d.Add(Diagnostic{Code: DropUnknownBlock, Class: ClassContent, Severity: SeverityInfo, Field: "x"})
	if len(d) != maxDiagnostics+1 || d[len(d)-1].Severity != SeverityInfo {
		t.Fatalf("held %d: a backend grew the list as far as it liked, or a new kind was not kept", len(d))
	}
	if (LossPolicy{Strict: true}).Check(d) == nil {
		t.Fatal("what was held past the bound no longer read as the loss it was")
	}
	var noted Diagnostics
	for i := range 100000 {
		noted.Note(Diagnostic{Code: DropUnknownBlock, Field: strconv.Itoa(i)})
	}
	if len(noted) != maxDiagnostics {
		t.Fatalf("noted %d: a call's notes grew as far as they were given", len(noted))
	}
}

// What a diagnostic names or says is held to so much, however long a client or
// a backend made it, cut where a character begins.
func TestADiagnosticsTextIsHeldToSoMuch(t *testing.T) {
	long := Diagnostic{Code: DropExtraField, Field: strings.Repeat("é", 1<<20), Detail: strings.Repeat("x", 1<<20), Model: strings.Repeat("m", 1<<20)}
	d := Diagnostics(nil).Add(long)
	if len(d[0].Field) > maxText+len("…") || len(d[0].Detail) > maxText+len("…") || len(d[0].Model) > maxText+len("…") || !utf8.ValidString(d[0].Field) {
		t.Fatalf("held %d and %d bytes: the text was kept as long as it came", len(d[0].Field), len(d[0].Detail))
	}
	if !d.Holds(long) {
		t.Fatal("the list does not hold what it was given")
	}
}

// An attempt's refusals are held as Add holds them, however many a stream
// notes that its policy will not take, and still refuse it.
func TestAnAttemptsRefusalsAreHeldOnlySoFar(t *testing.T) {
	a := &Attempt{Policy: LossPolicy{Deny: []string{DropExtraField}}}
	for i := range 100000 {
		a.Note(Diagnostic{Code: DropExtraField, Field: strconv.Itoa(i)})
	}
	if len(a.refused) > maxDiagnostics+1 || a.Check() == nil {
		t.Fatalf("held %d refusals (check = %v)", len(a.refused), a.Check())
	}
}

// A refusal's message and the ledger's account of a failure are held to so
// much, however long a client or a backend made the words in them.
func TestARefusalAndAReasonAreHeldToSoMuch(t *testing.T) {
	long := strings.Repeat("x", 1<<20)
	err := LossPolicy{Strict: true}.Check(Diagnostics{{Code: DropImage, Class: ClassContent, Severity: SeverityLoss, Detail: long}})
	if e := AsError(err); e == nil || len(e.Message) > 2*maxText || len(e.Diagnostics[0].Detail) > maxText+len("…") {
		t.Fatalf("refusal of %d bytes: the client's words were kept whole", len(AsError(err).Message))
	}
	if r := (&Error{Message: long}).Reason(false); len(r) > maxText+len("…") {
		t.Fatalf("reason of %d bytes: the backend's words were kept whole", len(r))
	}
}

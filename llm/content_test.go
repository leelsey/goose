// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package llm

import (
	"strconv"
	"testing"
	"time"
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

func TestARepeatedDiagnosticAddsItsCountToTheOneItRepeats(t *testing.T) {
	var d Diagnostics
	for range 5 {
		d = d.Add(Diagnostic{Code: DropSignature, Count: 1})
	}
	d = d.Add(Diagnostic{Code: DropUnknownBlock})
	d = d.Add(Diagnostic{Code: DropUnknownBlock})
	if len(d) != 2 || d[0].Count != 5 || d[1].Count != 0 {
		t.Fatalf("diagnostics = %+v: five losses of one kind are one diagnostic counting five", d)
	}
}

// However many distinct diagnostics a stream gathers, adding one costs the same.
func TestAddingADiagnosticCostsTheSameHoweverManyThereAre(t *testing.T) {
	var d Diagnostics
	start := time.Now()
	for i := range 100000 {
		d = d.Add(Diagnostic{Code: DropUnknownBlock, Field: strconv.Itoa(i)})
	}
	if took := time.Since(start); took > 2*time.Second || len(d) != 100000 {
		t.Fatalf("took %v for %d: each add read every one before it", took, len(d))
	}
}

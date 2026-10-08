// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"strings"

	"github.com/leelsey/goose/llm"
)

// PartType is the type a part goes with: as it was written where that names
// the type it was read as, since its parameters, such as an audio clip's rate,
// are what the other end plays it by, and the type it was read as where it
// names none or only bytes.
func PartType(written, read string) string {
	if base, _, _ := strings.Cut(written, ";"); strings.EqualFold(strings.TrimSpace(base), read) {
		return written
	}
	return read
}

// ImageNameLost says a file that travels as the image its bytes show went
// without its name, which no image on any wire has a field for.
func ImageNameLost(format string) llm.Diagnostic {
	return llm.Diagnostic{
		Code: llm.DropExtraField, Class: llm.ClassContent, Stage: llm.StageDecode,
		Severity: llm.SeverityInfo, Format: format, Field: "filename",
		Detail: "a file whose bytes are an image travels as one, and an image has no name on any wire, so it went without its name",
	}
}

// ImageBytes says bytes sent as a file are an image, by the type they were
// given or, where that says only that they are bytes, by what they show, and so
// travel as one: every wire has a part for an image, and a backend that reads
// images may read no other file.
func ImageBytes(mime string, data []byte) bool {
	return llm.IsImage((&llm.File{MIME: mime, Data: data}).MediaType())
}

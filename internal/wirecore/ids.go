// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"strconv"
	"unicode/utf8"
)

// maxID is the longest id every backend takes back: OpenAI's chat completions
// refuses a tool call id over forty bytes.
const maxID = 40

type IDMinter struct {
	seen map[string]int
	mark string
}

func NewIDMinter() *IDMinter { return &IDMinter{seen: map[string]int{}} }

// NewAnswerIDMinter mints the ids of the calls in one answer from a backend
// that names none. A client hands back the calls of every answer in its
// conversation together, so each answer's ids carry a mark of their own rather
// than counting from nought again, where a backend that takes ids would see
// two calls under one.
func NewAnswerIDMinter() *IDMinter {
	b := make([]byte, 4)
	_, _ = rand.Read(b)
	return &IDMinter{seen: map[string]int{}, mark: hex.EncodeToString(b)}
}

func (m *IDMinter) Next(name string) string {
	if m.seen == nil {
		m.seen = map[string]int{}
	}
	n := m.seen[name]
	m.seen[name] = n + 1
	tail := "_" + strconv.Itoa(n)
	if m.mark != "" {
		tail += "_" + m.mark
	}
	return "call_" + fitted(name, maxID-len("call_")-len(tail)) + tail
}

// fitted is name where it fits in room, and otherwise its start with a digest
// of the whole in place of the rest, so two long names that start alike still
// mint apart.
func fitted(name string, room int) string {
	if len(name) <= room {
		return name
	}
	sum := sha256.Sum256([]byte(name))
	digest := hex.EncodeToString(sum[:4])
	keep := max(room-len(digest), 0)
	for keep > 0 && !utf8.RuneStart(name[keep]) {
		keep--
	}
	return name[:keep] + digest
}

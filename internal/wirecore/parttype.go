// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package wirecore

import "strings"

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

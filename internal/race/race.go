// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

//go:build race

// Package race says whether the race detector is built in, for a test that
// measures what something costs: under the detector, the cost is the
// detector's.
package race

const Enabled = true

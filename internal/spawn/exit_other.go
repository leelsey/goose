// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

//go:build !windows && !linux && !darwin

package spawn

import "errors"

func waitExited(int) error { return errors.ErrUnsupported }

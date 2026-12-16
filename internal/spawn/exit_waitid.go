// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

//go:build linux || darwin

package spawn

import (
	"encoding/binary"
	"runtime"
	"syscall"
	"time"
	"unsafe"
)

const (
	pPID      = 1
	cldExited = 1
	cldDumped = 3
)

// waitExited blocks until the process has exited, without reaping it. Linux
// reports nothing else under WEXITED, and where si_code sits differs by
// architecture there, so it is not read. Darwin also reports a process that
// has only stopped, which is waited out.
func waitExited(pid int) error {
	for {
		var info [128]byte
		_, _, errno := syscall.Syscall6(syscall.SYS_WAITID, pPID, uintptr(pid),
			uintptr(unsafe.Pointer(&info)), syscall.WEXITED|syscall.WNOWAIT, 0, 0)
		switch {
		case errno == syscall.EINTR:
			continue
		case errno != 0:
			return errno
		case runtime.GOOS == "linux":
			return nil
		}
		// si_code follows si_signo and si_errno on Darwin.
		if code := int32(binary.NativeEndian.Uint32(info[8:])); code >= cldExited && code <= cldDumped {
			return nil
		}
		time.Sleep(50 * time.Millisecond)
	}
}

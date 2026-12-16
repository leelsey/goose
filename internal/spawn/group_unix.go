// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

//go:build !windows

package spawn

import (
	"errors"
	"os/exec"
	"syscall"
)

func setProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

// group is the child and everything it started. The group carries the
// grandchildren — an agent CLI's own helpers — which a signal to the child
// alone never reaches, so the group is what is signalled. It is signalled only
// before the child is reaped: its pid is then the host's to hand out again, and
// a signal sent to it could land on a stranger.
type group struct{ cmd *exec.Cmd }

func newGroup(cmd *exec.Cmd) *group { return &group{cmd: cmd} }

func (g *group) interrupt() { g.signal(syscall.SIGINT) }

func (g *group) kill() { g.signal(syscall.SIGKILL) }

func (g *group) signal(sig syscall.Signal) {
	if err := syscall.Kill(-g.cmd.Process.Pid, sig); err != nil {
		_ = g.cmd.Process.Signal(sig)
	}
}

// exited waits for the child to exit, leaving it to be reaped.
func (g *group) exited() error { return waitExited(g.cmd.Process.Pid) }

func (g *group) release() {}

func isSignalled(err error) bool {
	var exit *exec.ExitError
	if !errors.As(err, &exit) {
		return false
	}
	status, ok := exit.Sys().(syscall.WaitStatus)
	return ok && status.Signaled()
}

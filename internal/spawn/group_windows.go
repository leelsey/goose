// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

//go:build windows

package spawn

import (
	"errors"
	"os/exec"
	"syscall"
)

const processSetQuota = 0x0100

var (
	kernel32        = syscall.NewLazyDLL("kernel32.dll")
	createJobObject = kernel32.NewProc("CreateJobObjectW")
	assignToJob     = kernel32.NewProc("AssignProcessToJobObject")
	terminateJob    = kernel32.NewProc("TerminateJobObject")
)

func setProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP}
}

// group is the child and what it starts, held in a job object so that what it
// leaves behind is ended with it. One that could not be put in a job is ended
// alone. What it starts before it is put in one is not in it.
type group struct {
	cmd  *exec.Cmd
	proc syscall.Handle
	job  syscall.Handle
}

func newGroup(cmd *exec.Cmd) *group {
	g := &group{cmd: cmd}
	const access = syscall.SYNCHRONIZE | syscall.PROCESS_TERMINATE | processSetQuota
	proc, err := syscall.OpenProcess(access, false, uint32(cmd.Process.Pid))
	if err != nil {
		return g
	}
	g.proc = proc
	job, _, _ := createJobObject.Call(0, 0)
	if job == 0 {
		return g
	}
	if ok, _, _ := assignToJob.Call(job, uintptr(proc)); ok == 0 {
		_ = syscall.CloseHandle(syscall.Handle(job))
		return g
	}
	g.job = syscall.Handle(job)
	return g
}

func (g *group) interrupt() { _ = g.cmd.Process.Kill() }

func (g *group) kill() {
	if g.job != 0 {
		if ok, _, _ := terminateJob.Call(uintptr(g.job), 1); ok != 0 {
			return
		}
	}
	_ = g.cmd.Process.Kill()
}

func (g *group) exited() error {
	if g.proc == 0 {
		return errors.ErrUnsupported
	}
	_, err := syscall.WaitForSingleObject(g.proc, syscall.INFINITE)
	return err
}

func (g *group) release() {
	if g.job != 0 {
		_ = syscall.CloseHandle(g.job)
	}
	if g.proc != 0 {
		_ = syscall.CloseHandle(g.proc)
	}
}

func isSignalled(error) bool { return false }

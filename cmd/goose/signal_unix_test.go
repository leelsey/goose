// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

//go:build unix

package main

import (
	"os"
	"os/exec"
	"syscall"
	"testing"
)

func needsSignal(*testing.T) {}

func raiseTerm(t *testing.T) {
	t.Helper()
	if err := syscall.Kill(syscall.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
}

func raiseHup(t *testing.T) {
	t.Helper()
	if err := syscall.Kill(syscall.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatal(err)
	}
}

// A goose whose reader has gone writes into a closed pipe and carries on to
// close what it started, rather than being ended by the write.
func TestAClosedPipeDoesNotEndGoose(t *testing.T) {
	if os.Getenv("GOOSE_TEST_MAIN") == "1" {
		os.Args = []string{"goose", "-version"}
		main()
		return
	}
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	r.Close()
	defer w.Close()
	cmd := exec.Command(os.Args[0], "-test.run=^TestAClosedPipeDoesNotEndGoose$")
	cmd.Env = append(os.Environ(), "GOOSE_TEST_MAIN=1")
	cmd.Stdout, cmd.Stderr = w, w
	_ = cmd.Run()
	if status, ok := cmd.ProcessState.Sys().(syscall.WaitStatus); !ok || status.Signaled() {
		t.Fatalf("goose ended by %v writing to a pipe nobody reads", status.Signal())
	}
}

// What goose starts, a tool server or an agent CLI, is ended by a broken pipe
// as it would be anywhere, whatever goose itself does with one.
func TestWhatGooseStartsKeepsTheDefaultBrokenPipe(t *testing.T) {
	if os.Getenv("GOOSE_TEST_CHILD") == "1" {
		os.Args = []string{"goose", "-version"}
		main()
		if out, _ := exec.Command("sh", "-c", "kill -PIPE $$; echo survived").Output(); len(out) > 0 {
			os.Exit(3)
		}
		return
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestWhatGooseStartsKeepsTheDefaultBrokenPipe$")
	cmd.Env = append(os.Environ(), "GOOSE_TEST_CHILD=1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v: %s: a child of goose started with a broken pipe ignored", err, out)
	}
}

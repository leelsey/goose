// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

//go:build unix

package main

import (
	"bufio"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"syscall"
	"testing"
	"time"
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

// goose mcp started to ignore a hang-up, as nohup starts it, keeps ignoring
// one, and still stops when told to. It runs as a process of its own, since
// what a process ignores it cannot take back.
func TestGooseMCPStartedUnderNohupIgnoresAHangUp(t *testing.T) {
	if cfg := os.Getenv("GOOSE_TEST_NOHUP"); cfg != "" {
		signal.Ignore(syscall.SIGHUP)
		os.Args = []string{"goose", "mcp", "-c", cfg}
		main()
		return
	}
	cfg := filepath.Join(t.TempDir(), "goose.toml")
	if err := os.WriteFile(cfg, []byte("[[provider]]\nid = \"cli\"\nkind = \"claude\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestGooseMCPStartedUnderNohupIgnoresAHangUp$")
	cmd.Env = append(os.Environ(), "GOOSE_TEST_NOHUP="+cfg)
	// Held open, so it serves until it is told to stop.
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer stdin.Close()
	stderr, err := cmd.StderrPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	// It says what it serves once it is listening for what stops it.
	if _, err := bufio.NewReader(stderr).ReadString('\n'); err != nil {
		t.Fatal(err)
	}
	go func() { _, _ = io.Copy(io.Discard, stderr) }()
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	_ = cmd.Process.Signal(syscall.SIGHUP)
	select {
	case err := <-done:
		t.Fatalf("exited (%v) on a hang-up it was started to ignore", err)
	case <-time.After(500 * time.Millisecond):
	}
	_ = cmd.Process.Signal(syscall.SIGTERM)
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("goose mcp did not stop when told to")
	}
}

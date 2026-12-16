// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package spawn

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestVaultDirectoryIsPrivate(t *testing.T) {
	v, err := OpenVault(t.TempDir(), "goose-test-")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	info, err := os.Stat(v.Dir())
	if err != nil {
		t.Fatal(err)
	}
	if perm := info.Mode().Perm(); perm != 0o700 {
		t.Fatalf("mode = %o: a directory holding system prompts must not be readable by anyone else", perm)
	}
}

func TestVaultFileIsPrivateAndMemoised(t *testing.T) {
	v, err := OpenVault(t.TempDir(), "goose-test-")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()

	first, err := v.File("system", "be brief")
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(first)
	if err != nil {
		t.Fatal(err)
	}
	if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("mode = %o: the prompt must not be world-readable", perm)
	}
	body, err := os.ReadFile(first)
	if err != nil || string(body) != "be brief" {
		t.Fatalf("content = %q, err = %v", body, err)
	}

	second, err := v.File("system", "be brief")
	if err != nil {
		t.Fatal(err)
	}
	if second != first {
		t.Fatalf("%s != %s: the same prompt must map to one file", second, first)
	}
	other, err := v.File("system", "be verbose")
	if err != nil {
		t.Fatal(err)
	}
	if other == first {
		t.Fatal("two prompts must not share a file")
	}
}

func TestVaultReplacesAnythingItDidNotWrite(t *testing.T) {
	v, err := OpenVault(t.TempDir(), "goose-test-")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()

	content := "be brief"
	predicted := filepath.Join(v.Dir(), "system-"+shortHash(content)+".txt")
	victim := filepath.Join(t.TempDir(), "victim.txt")
	if err := os.WriteFile(victim, []byte("original"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(victim, predicted); err != nil {
		t.Fatal(err)
	}

	path, err := v.File("system", content)
	if err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(path)
	if err != nil || string(body) != content {
		t.Fatalf("the child would have read %q, not the operator's prompt", body)
	}
	if got, _ := os.ReadFile(victim); string(got) != "original" {
		t.Fatalf("victim = %q: the write followed a link out of the vault", got)
	}
	if info, err := os.Lstat(path); err != nil || !info.Mode().IsRegular() {
		t.Fatalf("lstat = %v, %v: the planted link survived", info, err)
	}
}

func TestVaultCloseRemovesEverything(t *testing.T) {
	v, err := OpenVault(t.TempDir(), "goose-test-")
	if err != nil {
		t.Fatal(err)
	}
	dir := v.Dir()
	if _, err := v.File("system", "be brief"); err != nil {
		t.Fatal(err)
	}
	if err := v.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("stat = %v: a prompt must not outlive the provider that wrote it", err)
	}
	if err := v.Close(); err != nil {
		t.Fatalf("closing twice = %v", err)
	}
}

// A file goes once the last of those it was handed to is done with it, and not
// before.
func TestVaultFileGoesWithItsLastHolder(t *testing.T) {
	v, err := OpenVault(t.TempDir(), "goose-test-")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	first, err := v.File("system", "be brief")
	if err != nil {
		t.Fatal(err)
	}
	second, err := v.File("system", "be brief")
	if err != nil {
		t.Fatal(err)
	}
	if err := v.Release(first); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(second); err != nil {
		t.Fatalf("stat = %v: the file went while it was still held", err)
	}
	if err := v.Release(second); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(second); !os.IsNotExist(err) {
		t.Fatalf("stat = %v: the file outlived the last that held it", err)
	}
	if err := v.Release(second); err != nil {
		t.Fatalf("releasing what is no longer held = %v", err)
	}
}

func TestScrubEnvWithholdsEverythingNotAllowed(t *testing.T) {
	env := []string{"HOME=/home/x", "GOOSE_PROXY_KEY=secret", "PATH=/bin", "MALFORMED"}
	out := ScrubEnv(env, []string{"HOME", "PATH"}, map[string]string{"EXTRA": "1"})
	joined := strings.Join(out, " ")
	if strings.Contains(joined, "secret") {
		t.Fatalf("env = %v: a spawned agent received this proxy's own key", out)
	}
	if strings.Contains(joined, "MALFORMED") {
		t.Fatalf("env = %v: an entry with no separator is not a variable", out)
	}
	for _, want := range []string{"HOME=/home/x", "PATH=/bin", "EXTRA=1"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("env = %v: missing %s", out, want)
		}
	}
}

func TestRingKeepsTheLastBytes(t *testing.T) {
	r := newRing(8)
	if got := string(r.Bytes()); got != "" {
		t.Fatalf("empty ring = %q", got)
	}
	r.Write([]byte("abc"))
	if got := string(r.Bytes()); got != "abc" {
		t.Fatalf("short write = %q", got)
	}
	r.Write([]byte("defghij"))
	if got := string(r.Bytes()); got != "cdefghij" {
		t.Fatalf("wrapped write = %q, want the last eight bytes", got)
	}
	r.Write([]byte("0123456789"))
	if got := string(r.Bytes()); got != "23456789" {
		t.Fatalf("oversized write = %q, want the tail", got)
	}
}

func TestProcessDeliversStdinAndReapsCleanly(t *testing.T) {
	p, err := Start(context.Background(), Options{
		Binary: "/bin/sh", Args: []string{"-c", "cat; echo done >&2"},
		Stdin: []byte("hello from stdin"),
	})
	if err != nil {
		t.Fatal(err)
	}
	out, err := io.ReadAll(p.Stdout())
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != "hello from stdin" {
		t.Fatalf("stdout = %q", out)
	}
	if err := p.Wait(); err != nil {
		t.Fatal(err)
	}
	if p.Stderr() != "done" {
		t.Fatalf("stderr = %q", p.Stderr())
	}
	if code := p.ExitCode(); code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if err := p.Wait(); err != nil {
		t.Fatalf("waiting twice = %v", err)
	}
}

func TestCancelledProcessIsNotOrphaned(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	p, err := Start(ctx, Options{
		Binary: "/bin/sh", Args: []string{"-c", "sleep 30"}, Grace: 200 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	done := make(chan struct{})
	go func() { _ = p.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("a cancelled child outlived its grace period")
	}
}

func TestCloseEndsARunningChild(t *testing.T) {
	p, err := Start(context.Background(), Options{
		Binary: "/bin/sh", Args: []string{"-c", "sleep 30"}, Grace: 200 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- p.Close() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("close = %v: a signalled child is not a failure", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not end the child")
	}
}

func TestStartRefusesWithoutABinary(t *testing.T) {
	if _, err := Start(context.Background(), Options{}); err == nil {
		t.Fatal("a spawn with no binary must fail rather than guess")
	}
}

func TestClosedVaultRefusesRatherThanFallingBackToTheWorkingDirectory(t *testing.T) {
	v, err := OpenVault(t.TempDir(), "goose-test-")
	if err != nil {
		t.Fatal(err)
	}
	if err := v.Close(); err != nil {
		t.Fatal(err)
	}
	path, err := v.File("system", "be brief")
	if err == nil {
		t.Fatalf("wrote %s after the vault was closed", path)
	}
	if _, err := os.Stat("system-" + shortHash("be brief") + ".txt"); err == nil {
		t.Fatal("a system prompt was left in the working directory")
	}
}

func TestAScrubThatMatchedNothingIsEmptyNotInherited(t *testing.T) {
	env := ScrubEnv([]string{"GOOSE_PROXY_KEY=secret", "ANTHROPIC_API_KEY=sk"}, []string{"PATH"}, nil)
	if env == nil {
		t.Fatal("a scrub that matched nothing returned nil, which exec reads as inherit")
	}
	if len(env) != 0 {
		t.Fatalf("env = %v", env)
	}
}

func TestAChildWithNoEnvironmentInheritsNone(t *testing.T) {
	t.Setenv("GOOSE_TEST_SECRET", "leaked")
	dir := t.TempDir()
	script := filepath.Join(dir, "env.sh")
	if err := os.WriteFile(script, []byte("#!/bin/sh\nenv\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	p, err := Start(context.Background(), Options{Binary: script, Grace: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	out, _ := io.ReadAll(p.Stdout())
	_ = p.Close()
	if strings.Contains(string(out), "GOOSE_TEST_SECRET") {
		t.Fatalf("the child inherited this process's environment:\n%s", out)
	}
}

func TestRingKeepsAWriteThatLandsOnTheBoundary(t *testing.T) {
	r := newRing(8)
	if _, err := r.Write([]byte("abcde")); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Write([]byte("fgh")); err != nil {
		t.Fatal(err)
	}
	if got := string(r.Bytes()); got != "abcdefgh" {
		t.Fatalf("tail = %q: filling the buffer exactly is still filling it", got)
	}
}

func TestRingKeepsTheTailOnceItWraps(t *testing.T) {
	r := newRing(8)
	if _, err := r.Write([]byte("abcdefgh")); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Write([]byte("ij")); err != nil {
		t.Fatal(err)
	}
	if got := string(r.Bytes()); got != "cdefghij" {
		t.Fatalf("tail = %q", got)
	}
}

func TestAChildThatIgnoresTheHintIsKilled(t *testing.T) {
	p, err := StartPiped(context.Background(), Options{
		Binary: "/bin/sh",
		Args:   []string{"-c", "trap '' INT; while :; do sleep 1; done"},
		Grace:  300 * time.Millisecond,
	})
	if err != nil {
		t.Skipf("no shell to spawn: %v", err)
	}
	time.Sleep(100 * time.Millisecond)

	// Without a bound here this blocks for as long as the child cares to live,
	// and exec's own watchdog does not run for the context such a child is
	// started with.
	start := time.Now()
	done := make(chan struct{})
	go func() { _ = p.Close(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("a server that traps the signal and stays up held shutdown open")
	}
	if took := time.Since(start); took > 3*time.Second {
		t.Fatalf("close took %v: the grace period is what bounds this", took)
	}
}

// What a child started ends with it however the child ends, cancelled, closed
// or on its own, though it ignores the hint, as whatever a non-interactive
// shell runs in the background does.
func TestWhatAChildStartedEndsWithIt(t *testing.T) {
	for _, how := range []string{"cancelled", "closed", "exited"} {
		t.Run(how, func(t *testing.T) {
			pidfile := filepath.Join(t.TempDir(), "pid")
			script := "sleep 30 >/dev/null 2>&1 & echo $! > " + pidfile + "; echo up"
			if how != "exited" {
				script += "; sleep 30"
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			p, err := Start(ctx, Options{Binary: "/bin/sh", Args: []string{"-c", script}, Grace: 200 * time.Millisecond})
			if err != nil {
				t.Skipf("no shell to spawn: %v", err)
			}
			if _, err := io.ReadFull(p.Stdout(), make([]byte, 3)); err != nil {
				t.Fatal(err)
			}
			pid := startedPid(t, pidfile)
			time.Sleep(200 * time.Millisecond)
			switch how {
			case "cancelled":
				cancel()
				_, _ = io.ReadAll(p.Stdout())
				_ = p.Wait()
			case "closed":
				_ = p.Close()
			case "exited":
				_, _ = io.ReadAll(p.Stdout())
				if err := p.Wait(); err != nil {
					t.Fatalf("wait = %v: a child that exited cleanly is no failure", err)
				}
			}
			if running(pid, 2*time.Second) {
				t.Fatalf("what the child started, %d, outlived it", pid)
			}
		})
	}
}

// A child its context asked to stop was cut short, whatever it exits with, as
// exec reports it: one that exits 0 on SIGINT has not finished.
func TestAChildItsContextStoppedIsCutShortThoughItExitsCleanly(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	p, err := Start(ctx, Options{
		Binary: "/bin/sh", Args: []string{"-c", "trap 'exit 0' INT; echo up; while :; do sleep 0.05; done"},
		Grace: 2 * time.Second,
	})
	if err != nil {
		t.Skipf("no shell to spawn: %v", err)
	}
	if _, err := io.ReadFull(p.Stdout(), make([]byte, 3)); err != nil {
		t.Fatal(err)
	}
	cancel()
	_, _ = io.ReadAll(p.Stdout())
	if err := p.Wait(); !errors.Is(err, context.Canceled) || p.ExitCode() != 0 {
		t.Fatalf("wait = %v, exit %d: a child its context stopped was cut short", err, p.ExitCode())
	}
}

// A launcher may exit and leave the server it started on its pipes. Started to
// linger, that server serves until the child is closed, and ends with it then,
// though it ignores the hint.
func TestWhatALingeringChildLeftServesUntilItIsClosed(t *testing.T) {
	pidfile := filepath.Join(t.TempDir(), "pid")
	p, err := StartPiped(context.Background(), Options{
		Binary: "/bin/sh", Args: []string{"-c", "exec 3<&0; cat <&3 & echo $! > " + pidfile + "; exit 0"},
		Grace: 300 * time.Millisecond, Lingers: true,
	})
	if err != nil {
		t.Skipf("no shell to spawn: %v", err)
	}
	var pid int
	for deadline := time.Now().Add(5 * time.Second); pid == 0 && time.Now().Before(deadline); time.Sleep(20 * time.Millisecond) {
		if b, err := os.ReadFile(pidfile); err == nil && strings.HasSuffix(string(b), "\n") {
			pid = startedPid(t, pidfile)
		}
	}
	time.Sleep(300 * time.Millisecond)
	if _, err := p.Write([]byte("ping\n")); err != nil {
		t.Fatal(err)
	}
	got := make([]byte, 5)
	if _, err := io.ReadFull(p.Stdout(), got); err != nil || string(got) != "ping\n" {
		t.Fatalf("read %q, %v: the server the launcher left stopped serving", got, err)
	}
	_ = p.Close()
	if running(pid, 2*time.Second) {
		t.Fatalf("the server the launcher left, %d, outlived Close", pid)
	}
}

// A lingering child whose output has ended has nothing left serving on it, so
// closing it does not wait out the grace.
func TestALingeringChildWhoseOutputEndedClosesAtOnce(t *testing.T) {
	p, err := StartPiped(context.Background(), Options{
		Binary: "/bin/sh", Args: []string{"-c", "exit 0"}, Grace: 3 * time.Second, Lingers: true,
	})
	if err != nil {
		t.Skipf("no shell to spawn: %v", err)
	}
	_, _ = io.ReadAll(p.Stdout())
	start := time.Now()
	if err := p.Close(); err != nil {
		t.Fatal(err)
	}
	if took := time.Since(start); took > time.Second {
		t.Fatalf("close took %v", took)
	}
}

// A server a launcher left that stops when it is asked to says so by ending its
// output, and closing it does not wait out the grace for that: its output is
// left open for its reader to see it end.
func TestALingeringServerThatStopsOnTheHintClosesAtOnce(t *testing.T) {
	if os.Getenv("GOOSE_SPAWN_SERVE") == "1" {
		stop := make(chan os.Signal, 1)
		signal.Notify(stop, os.Interrupt)
		fmt.Println("serving")
		<-stop
		os.Exit(0)
	}
	if runtime.GOOS == "windows" {
		t.Skip("the hint is a signal to the group")
	}
	exe, err := os.Executable()
	if err != nil {
		t.Skip(err)
	}
	p, err := StartPiped(context.Background(), Options{
		Binary: "/bin/sh",
		Args:   []string{"-c", `"$0" -test.run='^TestALingeringServerThatStopsOnTheHintClosesAtOnce$' & exit 0`, exe},
		// A server built with the race detector otherwise sleeps a second as it exits.
		Env:   []string{"GOOSE_SPAWN_SERVE=1", "GORACE=atexit_sleep_ms=0"},
		Grace: 10 * time.Second, Lingers: true,
	})
	if err != nil {
		t.Skipf("no shell to spawn: %v", err)
	}
	out := bufio.NewReader(p.Stdout())
	if line, err := out.ReadString('\n'); err != nil || line != "serving\n" {
		t.Fatalf("read %q, %v: the server the launcher left never served", line, err)
	}
	go func() { _, _ = io.Copy(io.Discard, out) }()
	start := time.Now()
	if err := p.Close(); err != nil {
		t.Fatal(err)
	}
	if took := time.Since(start); took > 5*time.Second {
		t.Fatalf("close took %v: a server that stopped on the hint was waited on for the grace", took)
	}
}

// A child that exited cleanly has not failed for what something it left out of
// reach of its group, in a group of its own, still holds of its output.
func TestACleanExitIsNoFailureForWhatEscapedItsGroup(t *testing.T) {
	pidfile := filepath.Join(t.TempDir(), "pid")
	p, err := Start(context.Background(), Options{
		Binary: "/bin/sh", Args: []string{"-c", "set -m; sleep 30 >/dev/null & echo $! > " + pidfile},
		Grace: 200 * time.Millisecond,
	})
	if err != nil {
		t.Skipf("no shell to spawn: %v", err)
	}
	_, _ = io.ReadAll(p.Stdout())
	startedPid(t, pidfile)
	if err := p.Wait(); err != nil {
		t.Fatalf("wait = %v: the child exited cleanly", err)
	}
}

func startedPid(t *testing.T, pidfile string) int {
	t.Helper()
	b, err := os.ReadFile(pidfile)
	if err != nil {
		t.Fatal(err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = exec.Command("kill", "-9", strconv.Itoa(pid)).Run() })
	return pid
}

// running says pid is still there once wait has passed.
func running(pid int, wait time.Duration) bool {
	for deadline := time.Now().Add(wait); time.Now().Before(deadline); time.Sleep(50 * time.Millisecond) {
		if exec.Command("kill", "-0", strconv.Itoa(pid)).Run() != nil {
			return false
		}
	}
	return true
}

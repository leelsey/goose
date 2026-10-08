// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package main

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// ollamaNamed is a backend that answers every chat with its own name.
func ollamaNamed(t *testing.T, name string) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"` + name + `"},"done":true,"done_reason":"stop","prompt_eval_count":1,"eval_count":1}`))
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func TestAHangUpServesTheFileAgainWithoutDroppingTheListener(t *testing.T) {
	needsSignal(t)
	port := freePort(t)
	first, second := ollamaNamed(t, "first"), ollamaNamed(t, "second")
	config := func(base string, port int) string {
		return `
formats = ["openai"]
[server]
host = "127.0.0.1"
port = ` + strconv.Itoa(port) + `
[[provider]]
id = "local"
kind = "ollama"
base_url = "` + base + `"
`
	}
	path := writeConfig(t, config(first, port))
	dir := t.TempDir()
	out, _ := os.Create(filepath.Join(dir, "out"))
	errf, _ := os.Create(filepath.Join(dir, "err"))
	defer out.Close()
	defer errf.Close()

	done := make(chan error, 1)
	go func() { done <- run([]string{"-c", path}, out, errf) }()
	base := "http://127.0.0.1:" + strconv.Itoa(port)
	waitFor(t, base+"/health")

	answer := func() string {
		resp, err := http.Post(base+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"who?"}]}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return string(b)
	}
	logged := func(want string) {
		t.Helper()
		deadline := time.Now().Add(10 * time.Second)
		for time.Now().Before(deadline) {
			b, _ := os.ReadFile(filepath.Join(dir, "err"))
			if strings.Contains(string(b), want) {
				return
			}
			time.Sleep(20 * time.Millisecond)
		}
		b, _ := os.ReadFile(filepath.Join(dir, "err"))
		t.Fatalf("stderr never said %q:\n%s", want, b)
	}
	if got := answer(); !strings.Contains(got, "first") {
		t.Fatalf("answer = %s", got)
	}

	// A file that does not build leaves the running one serving.
	if err := os.WriteFile(path, []byte("[server]\nport = \"eleven\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	raiseHup(t)
	logged("was not reloaded")
	if got := answer(); !strings.Contains(got, "first") {
		t.Fatalf("answer = %s: a broken file replaced the working one", got)
	}

	// Nor does one that moves the listener, which takes a restart.
	if err := os.WriteFile(path, []byte(config(second, freePort(t))), 0o600); err != nil {
		t.Fatal(err)
	}
	raiseHup(t)
	logged("server.port changed, which takes a restart")
	if got := answer(); !strings.Contains(got, "first") {
		t.Fatalf("answer = %s", got)
	}

	if err := os.WriteFile(path, []byte(config(second, port)), 0o600); err != nil {
		t.Fatal(err)
	}
	raiseHup(t)
	logged("configuration reloaded")
	if got := answer(); !strings.Contains(got, "second") {
		t.Fatalf("answer = %s: the file was read again and not served", got)
	}

	raiseTerm(t)
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("goose did not stop")
	}
}

// A call the replaced configuration took on is answered by it, and only then
// is it closed.
func TestAReplacedConfigurationFinishesWhatItStarted(t *testing.T) {
	release := make(chan struct{})
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		<-release
		_, _ = w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"old"},"done":true,"done_reason":"stop","prompt_eval_count":1,"eval_count":1}`))
	}))
	t.Cleanup(slow.Close)
	build := func(base string) *generation {
		cfg, _, err := load(writeConfig(t, `
formats = ["openai"]
[server]
host = "127.0.0.1"
port = 11234
[[provider]]
id = "local"
kind = "ollama"
base_url = "`+base+`"
`))
		if err != nil {
			t.Fatal(err)
		}
		g, err := assemble(cfg, flags{}, discard(), nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	cur := &current{}
	old := build(slow.URL)
	cur.gen.Store(old)
	front := httptest.NewServer(cur)
	t.Cleanup(front.Close)

	answered := make(chan string, 1)
	go func() {
		resp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			answered <- err.Error()
			return
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		answered <- strconv.Itoa(resp.StatusCode) + " " + string(b)
	}()
	for old.calls.running() == 0 {
		time.Sleep(5 * time.Millisecond)
	}

	cur.gen.Swap(build(ollamaNamed(t, "new")))
	retired := make(chan struct{})
	go func() { old.retire(10*time.Second, discard()); close(retired) }()
	select {
	case <-retired:
		t.Fatal("the replaced configuration was closed under a call it was still answering")
	case <-time.After(100 * time.Millisecond):
	}
	close(release)
	if got := <-answered; !strings.HasPrefix(got, "200 ") || !strings.Contains(got, "old") {
		t.Fatalf("the call in flight got %s", got)
	}
	select {
	case <-retired:
	case <-time.After(10 * time.Second):
		t.Fatal("the replaced configuration was never closed")
	}
	cur.gen.Load().close()
}

func discard() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

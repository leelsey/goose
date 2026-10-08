// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package main

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/mcp"
	"github.com/leelsey/goose/provider/ollama"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/openaichat"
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

// A hang-up that arrives while the tool servers are still connecting is
// answered once the proxy serves, rather than ending it.
func TestAHangUpWhileStartingIsAnsweredOnceServing(t *testing.T) {
	needsSignal(t)
	remote := mcp.NewManager()
	if err := remote.Serve("slow", mcp.Tool{Definition: llm.Tool{Name: "noop"}, Call: func(context.Context, json.RawMessage) (*mcp.Result, error) {
		return &mcp.Result{}, nil
	}}); err != nil {
		t.Fatal(err)
	}
	reached, gate := make(chan struct{}), make(chan struct{})
	var once sync.Once
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		once.Do(func() { close(reached) })
		<-gate
		remote.Handler().ServeHTTP(w, r)
	}))
	t.Cleanup(slow.Close)
	t.Cleanup(func() { remote.Close() })

	port := freePort(t)
	path := writeConfig(t, `
formats = ["openai"]
[server]
host = "127.0.0.1"
port = `+strconv.Itoa(port)+`
[[provider]]
id = "local"
kind = "ollama"
base_url = "`+ollamaNamed(t, "x")+`"
[[mcp]]
name = "slow"
url = "`+slow.URL+`"
`)
	dir := t.TempDir()
	out, _ := os.Create(filepath.Join(dir, "out"))
	errf, _ := os.Create(filepath.Join(dir, "err"))
	defer out.Close()
	defer errf.Close()
	done := make(chan error, 1)
	go func() { done <- run([]string{"-c", path}, out, errf) }()
	<-reached
	raiseHup(t)
	close(gate)
	waitFor(t, "http://127.0.0.1:"+strconv.Itoa(port)+"/health")
	deadline := time.Now().Add(10 * time.Second)
	for b, _ := os.ReadFile(filepath.Join(dir, "err")); !strings.Contains(string(b), "configuration reloaded"); b, _ = os.ReadFile(filepath.Join(dir, "err")) {
		if time.Now().After(deadline) {
			t.Fatalf("the hang-up was never answered:\n%s", b)
		}
		time.Sleep(20 * time.Millisecond)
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

// A stop that arrives while the tool servers are still connecting ends the
// start, rather than killing goose with whatever had connected still running.
func TestAStopWhileStartingEndsTheStart(t *testing.T) {
	for _, mode := range [][]string{nil, {"mcp"}} {
		stopWhileStarting(t, mode)
	}
}

func stopWhileStarting(t *testing.T, mode []string) {
	t.Helper()
	needsSignal(t)
	reached, gone := make(chan struct{}), make(chan struct{})
	var once sync.Once
	hung := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		once.Do(func() { close(reached) })
		select {
		case <-r.Context().Done():
		case <-gone:
		}
	}))
	t.Cleanup(hung.Close)
	t.Cleanup(func() { close(gone) })
	path := writeConfig(t, `
formats = ["openai"]
[server]
host = "127.0.0.1"
port = `+strconv.Itoa(freePort(t))+`
[[provider]]
id = "local"
kind = "ollama"
base_url = "`+ollamaNamed(t, "x")+`"
[[mcp]]
name = "hung"
url = "`+hung.URL+`"
timeout = "60s"
`)
	dir := t.TempDir()
	out, _ := os.Create(filepath.Join(dir, "out"))
	errf, _ := os.Create(filepath.Join(dir, "err"))
	defer out.Close()
	defer errf.Close()
	done := make(chan error, 1)
	go func() { done <- run(append(mode, "-c", path), out, errf) }()
	<-reached
	raiseTerm(t)
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("run returned %v: a stop asked for is not a failure", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("goose waited on its tool servers before it would stop")
	}
}

// A stop that arrives while a reload is still connecting its tool servers is
// not kept waiting on them.
func TestAStopDuringAReloadIsNotKeptWaiting(t *testing.T) {
	needsSignal(t)
	remote := mcp.NewManager()
	if err := remote.Serve("slow", mcp.Tool{Definition: llm.Tool{Name: "noop"}, Call: func(context.Context, json.RawMessage) (*mcp.Result, error) {
		return &mcp.Result{}, nil
	}}); err != nil {
		t.Fatal(err)
	}
	var hanging atomic.Bool
	reached, gate := make(chan struct{}), make(chan struct{})
	var once sync.Once
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hanging.Load() {
			once.Do(func() { close(reached) })
			select {
			case <-gate:
			case <-r.Context().Done():
			}
			return
		}
		remote.Handler().ServeHTTP(w, r)
	}))
	t.Cleanup(slow.Close)
	t.Cleanup(func() { close(gate) })
	t.Cleanup(func() { remote.Close() })

	port := freePort(t)
	path := writeConfig(t, `
formats = ["openai"]
[server]
host = "127.0.0.1"
port = `+strconv.Itoa(port)+`
[[provider]]
id = "local"
kind = "ollama"
base_url = "`+ollamaNamed(t, "x")+`"
[[mcp]]
name = "slow"
url = "`+slow.URL+`"
timeout = "60s"
`)
	dir := t.TempDir()
	out, _ := os.Create(filepath.Join(dir, "out"))
	errf, _ := os.Create(filepath.Join(dir, "err"))
	defer out.Close()
	defer errf.Close()
	done := make(chan error, 1)
	go func() { done <- run([]string{"-c", path}, out, errf) }()
	waitFor(t, "http://127.0.0.1:"+strconv.Itoa(port)+"/health")

	hanging.Store(true)
	raiseHup(t)
	<-reached
	raiseTerm(t)
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("goose waited on a reload's tool servers before it would stop")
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
		g, err := assemble(context.Background(), cfg, flags{}, discard(), nil, nil)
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
	go func() { old.retire(10*time.Second, nil, discard()); close(retired) }()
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

// A request that goes on only waiting, as a tool server's notification stream
// does, gives its build back once it says so, so a reload closes the build it
// replaced rather than keeping it for as long as the client listens.
func TestAWaitingStreamDoesNotHoldTheBuildItReached(t *testing.T) {
	c, err := goose.New(goose.WithProvider(mustOllama(t)))
	if err != nil {
		t.Fatal(err)
	}
	started, done := make(chan struct{}), make(chan struct{})
	listen := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		httpcore.Release(r.Context())
		close(started)
		<-done
	})
	srv, err := httpx.New(c, httpx.Options{Codecs: []wire.Codec{openaichat.New(openaichat.Options{})}, MCP: listen})
	if err != nil {
		t.Fatal(err)
	}
	g := &generation{client: c, srv: srv, calls: &inflight{}}
	cur := &current{}
	cur.gen.Store(g)
	front := httptest.NewServer(cur)
	t.Cleanup(front.Close)
	// Let go before the server is closed, which waits for the handler.
	t.Cleanup(func() { close(done) })
	go func() {
		resp, err := http.Post(front.URL+"/mcp", "application/json", strings.NewReader(`{}`))
		if err == nil {
			resp.Body.Close()
		}
	}()
	<-started
	retired := make(chan struct{})
	go func() { g.retire(10*time.Second, nil, discard()); close(retired) }()
	select {
	case <-retired:
	case <-time.After(5 * time.Second):
		t.Fatal("a stream that only waits held the replaced build open")
	}
}

// A call goose's own tools take over HTTP was counted when its request was let
// in, and is not turned away once a reload has begun retiring that build.
func TestAToolCallLetInIsNotTurnedAwayByARetiringBuild(t *testing.T) {
	cfg, _, err := load(writeConfig(t, `
formats = ["openai"]
[server]
host = "127.0.0.1"
port = 11234
mcp_tools = true
[[provider]]
id = "local"
kind = "ollama"
base_url = "`+ollamaNamed(t, "x")+`"
`))
	if err != nil {
		t.Fatal(err)
	}
	g, err := assemble(context.Background(), cfg, flags{}, discard(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(g.close)
	if !g.calls.enter() {
		t.Fatal("the request was not let in")
	}
	defer g.calls.leave()
	g.calls.drain(0)
	res, err := g.tools.Call(g.calls.admit(context.Background()), "models", json.RawMessage(`{}`))
	if err != nil || res.IsError {
		t.Fatalf("result = %+v, err = %v: a call already let in was turned away", res, err)
	}
}

// closing is a backend that says when it was closed.
type closing struct {
	llm.Provider
	closed atomic.Bool
}

func (c *closing) Close(context.Context) error { c.closed.Store(true); return nil }

// A build a reload replaced that is still waiting on a call when the process
// ends is closed before it does, so what it holds does not outlive goose.
func TestABuildStillRetiringIsClosedAtExit(t *testing.T) {
	p := &closing{Provider: mustOllama(t)}
	c, err := goose.New(goose.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	g := &generation{client: c, calls: &inflight{}}
	if !g.calls.enter() {
		t.Fatal("the call was not let in")
	}
	serving := &closing{Provider: mustOllama(t)}
	sc, err := goose.New(goose.WithProvider(serving))
	if err != nil {
		t.Fatal(err)
	}
	cur := &current{}
	cur.gen.Store(&generation{client: sc, calls: &inflight{}})
	cur.retire(g, discard())
	done := make(chan struct{})
	go func() { cur.close(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("exit waited on a retiring build's call for as long as it is given")
	}
	if !p.closed.Load() || !serving.closed.Load() {
		t.Fatalf("replaced closed = %v, serving closed = %v: a build was left open as the process ended", p.closed.Load(), serving.closed.Load())
	}
}

func mustOllama(t *testing.T) llm.Provider {
	t.Helper()
	p, err := ollama.New(ollama.Options{ID: "local", BaseURL: ollamaNamed(t, "x")})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

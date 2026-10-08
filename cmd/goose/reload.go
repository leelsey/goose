// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package main

import (
	"context"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"reflect"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/httpx"
	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/mcp"
	"github.com/leelsey/goose/usage"
)

// retireWithin bounds how long a configuration a reload replaced keeps its
// backends' connections and its tool servers for the calls it took on. It is
// the longest an answer is given to be written.
const retireWithin = 60 * time.Minute

// generation is one build of what the configuration describes: the client, its
// tool servers and the handler in front of them. A reload builds the next one
// beside it and retires this one once its calls are done; the listener, the
// ledger and the metrics outlive every one of them.
type generation struct {
	client *goose.Client
	tools  *mcp.Manager
	srv    *httpx.Server
	calls  *inflight
}

// assemble builds what cfg describes. ctx bounds connecting its tool servers
// and nothing after: what it connects lives as long as the build.
func assemble(ctx context.Context, cfg *Config, f flags, logger *slog.Logger, sinks []usage.Sink, metrics *httpx.Metrics) (*generation, error) {
	g := &generation{calls: &inflight{}}
	if !f.check {
		tools, err := connectTools(ctx, cfg)
		if err != nil {
			return nil, err
		}
		if tools == nil && (f.stdio || cfg.Server.MCPTools) {
			tools = newToolManager()
		}
		g.tools = tools
	}
	if g.tools != nil {
		g.tools.Watch(context.Background(), 0, func(err error) {
			logger.Warn("tool list refresh failed", "error", err.Error())
		})
	}
	client, err := build(cfg, logger, sinks, g.tools)
	if err != nil {
		g.close()
		return nil, err
	}
	g.client = client
	if g.tools != nil && (f.stdio || cfg.Server.MCPTools) {
		own := gooseTools(client, cfg, logger)
		// The listener logs every request under -v, a call to /mcp among
		// them; goose mcp has no listener, so its own tools say it instead.
		if f.stdio && f.verbose {
			own = logged(own, logger)
		}
		// A call is counted for as long as it runs, which over HTTP can be
		// past the request that carried it; a request already let in is not
		// turned away by a build being replaced.
		own = g.calls.tools(own)
		if err := g.tools.Serve("goose", own...); err != nil {
			g.close()
			return nil, err
		}
	}
	if f.stdio {
		return g, nil
	}
	codecs, err := buildCodecs(cfg.Formats)
	if err != nil {
		g.close()
		return nil, err
	}
	g.srv, err = httpx.New(client, httpx.Options{
		Codecs:          codecs,
		APIKey:          cfg.Server.APIKey,
		Keys:            serverKeys(cfg.Server.Keys),
		CORS:            cfg.Server.CORS,
		CORSOrigin:      cfg.Server.CORSOrigin,
		Host:            cfg.Server.Host,
		MaxBody:         int64(cfg.Server.MaxBodyMB) << 20,
		Logger:          logger,
		LogRequests:     f.verbose,
		Passthrough:     cfg.Server.Passthrough,
		MCP:             mcpHandler(g.tools),
		MaxConcurrent:   cfg.Server.MaxConcurrent,
		MaxPerMinute:    cfg.Server.MaxPerMinute,
		ForwardedHeader: cfg.Server.ForwardedHeader,
		Metrics:         metrics,
		RedactUpstream:  cfg.Server.RedactUpstream,
	})
	if err != nil {
		g.close()
		return nil, err
	}
	return g, nil
}

func (g *generation) close() {
	if g.client != nil {
		_ = g.client.Close(context.Background())
	}
	if g.tools != nil {
		_ = g.tools.Close()
	}
}

// retire closes a generation a reload replaced once the calls it took on are
// done, once within has passed, or once stop is closed.
func (g *generation) retire(within time.Duration, stop <-chan struct{}, logger *slog.Logger) {
	if !g.calls.drainOr(within, stop) {
		logger.Warn("the configuration a reload replaced was closed with calls still running", "waited", within)
	}
	g.close()
}

// current is the generation serving now. A request is held by the one it
// reached until it is answered, so the one a reload replaces is never closed
// under it.
type current struct {
	gen atomic.Pointer[generation]

	// retiring are the generations a reload replaced that are still waiting
	// on their calls; ending tells them the process is going.
	retiring sync.WaitGroup
	once     sync.Once
	ending   chan struct{}
}

func (c *current) end() chan struct{} {
	c.once.Do(func() { c.ending = make(chan struct{}) })
	return c.ending
}

// retire closes a generation a reload replaced once its calls are done.
func (c *current) retire(g *generation, logger *slog.Logger) {
	c.retiring.Add(1)
	go func() {
		defer c.retiring.Done()
		g.retire(retireWithin, c.end(), logger)
	}()
}

// close closes what serves now and what a reload replaced, as the process
// ends.
func (c *current) close() {
	c.finish()
	c.gen.Load().close()
}

// finish closes every generation a reload replaced that is still waiting on
// its calls and waits until it has: the process is ending, and what they hold,
// a tool server's processes or a file a backend wrote its prompt to, must not
// outlive it. The calls they waited on were given their time by the shutdown.
func (c *current) finish() {
	close(c.end())
	c.retiring.Wait()
}

func (c *current) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	for {
		g := c.gen.Load()
		if g.calls.enter() {
			// A request that goes on only waiting, as a tool server's
			// notification stream does, gives its build back once it says
			// so, or a reload would keep the build it replaced for as long
			// as the client listens.
			var once sync.Once
			leave := func() { once.Do(g.calls.leave) }
			defer leave()
			g.srv.Handler().ServeHTTP(w, r.WithContext(httpcore.WithRelease(g.calls.admit(r.Context()), leave)))
			return
		}
		// Only a generation already replaced turns a call away, so the one
		// that replaced it is there to be read.
		if c.gen.Load() == g {
			http.Error(w, "goose is reloading", http.StatusServiceUnavailable)
			return
		}
	}
}

// reload reads the configuration again and, where it builds, serves it in place
// of the one running. What the listener itself was started with, and the
// ledger and the metrics that outlive every build, take a restart to change.
// ctx ends with the process, and a reload still connecting its tool servers
// then gives up rather than keep a stop waiting.
func reload(ctx context.Context, f flags, running *Config, logger *slog.Logger, sinks []usage.Sink, metrics *httpx.Metrics, cur *current) (*Config, error) {
	cfg, origin, err := load(f.config)
	if err != nil {
		return nil, err
	}
	if err := apply(cfg, f); err != nil {
		return nil, err
	}
	if len(cfg.Providers) == 0 {
		return nil, fmt.Errorf("no providers configured")
	}
	if err := cfg.validate(true); err != nil {
		return nil, err
	}
	if fixed := restartOnly(running, cfg); fixed != "" {
		return nil, fmt.Errorf("%s changed, which takes a restart", fixed)
	}
	notes, err := cfg.resolveSecrets(os.Getenv, true)
	if err != nil {
		return nil, err
	}
	for _, note := range notes {
		logger.Warn(note)
	}
	addr := net.JoinHostPort(cfg.Server.Host, strconv.Itoa(cfg.Server.Port))
	if !cfg.Server.guarded() && !httpx.Loopback(cfg.Server.Host) {
		return nil, fmt.Errorf("refusing to serve %s without an API key", addr)
	}
	if servesTools(cfg) && !cfg.Server.guarded() && !httpx.Loopback(cfg.Server.Host) {
		return nil, fmt.Errorf("refusing to serve tool servers on %s without an API key", addr)
	}
	g, err := assemble(ctx, cfg, f, logger, sinks, metrics)
	if err != nil {
		return nil, err
	}
	cur.retire(cur.gen.Swap(g), logger)
	logger.Info("configuration reloaded", "from", origin, "routes", len(g.srv.Routes()))
	return cfg, nil
}

// restartOnly names the first setting a reload cannot change, or is empty
// where none of them did.
func restartOnly(was, now *Config) string {
	for _, s := range []struct {
		name     string
		was, now any
	}{
		{"server.host", was.Server.Host, now.Server.Host},
		{"server.port", was.Server.Port, now.Server.Port},
		{"server.tls_cert", was.Server.TLSCert, now.Server.TLSCert},
		{"server.tls_key", was.Server.TLSKey, now.Server.TLSKey},
		{"server.metrics", was.Server.Metrics, now.Server.Metrics},
		{"[usage]", was.Usage, now.Usage},
	} {
		if !reflect.DeepEqual(s.was, s.now) {
			return s.name
		}
	}
	return ""
}

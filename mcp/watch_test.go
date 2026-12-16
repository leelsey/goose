// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/leelsey/goose/llm"
)

// A tool server the refresh is starting again when the manager closes is not
// left running: closing waits out the refresh, which stops the one it started.
func TestClosingStopsATServerTheRefreshIsStartingAgain(t *testing.T) {
	dir := t.TempDir()
	pid, seen := filepath.Join(dir, "pid"), filepath.Join(dir, "seen")
	script := `if [ -e "$SEEN" ]; then echo $$ > "$PID"; sleep 30; exit 0; fi
touch "$SEEN"
listed=
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":"\{0,1\}\([^,"}]*\)"\{0,1\}.*/\1/p')
  case "$line" in
    *notifications/initialized*) ;;
    *server/discover*) printf '{"jsonrpc":"2.0","id":"%s","error":{"code":-32601,"message":"unknown method"}}\n' "$id" ;;
    *initialize*) printf '{"jsonrpc":"2.0","id":"%s","result":{"protocolVersion":"2025-06-18","serverInfo":{"name":"s"}}}\n' "$id" ;;
    *tools/list*)
      [ -n "$listed" ] && exit 0
      listed=1
      printf '{"jsonrpc":"2.0","id":"%s","result":{"tools":[]}}\n' "$id" ;;
  esac
done`
	m := NewManager()
	cfg := ServerConfig{Name: "s", Command: "sh", Args: []string{"-c", script}, Env: append(os.Environ(), "PID="+pid, "SEEN="+seen)}
	if err := m.Add(context.Background(), cfg, nil); err != nil {
		t.Fatal(err)
	}
	// The refresh gives itself as long as it waits between refreshes, longer
	// than this waits for the server to be gone once the manager is closed.
	m.Watch(context.Background(), 3*time.Second, nil)
	var started int
	for deadline := time.Now().Add(10 * time.Second); started == 0; time.Sleep(20 * time.Millisecond) {
		if raw, err := os.ReadFile(pid); err == nil {
			started, _ = strconv.Atoi(strings.TrimSpace(string(raw)))
		}
		if time.Now().After(deadline) {
			t.Fatal("the refresh never started the server again")
		}
	}
	_ = m.Close()
	for deadline := time.Now().Add(time.Second); syscall.Kill(started, 0) == nil; time.Sleep(20 * time.Millisecond) {
		if time.Now().After(deadline) {
			_ = syscall.Kill(started, syscall.SIGKILL)
			t.Fatalf("server %d outlived the manager that started it", started)
		}
	}
}

// A server still connecting when the manager closes is not left running: the
// manager has already closed what it held, so the server is closed instead of
// added, and whoever added it is told.
func TestAServerAddedAsTheManagerClosesDoesNotOutliveIt(t *testing.T) {
	pid := filepath.Join(t.TempDir(), "pid")
	script := `echo $$ > "$PID"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":"\{0,1\}\([^,"}]*\)"\{0,1\}.*/\1/p')
  case "$line" in
    *notifications/initialized*) ;;
    *server/discover*) sleep 1; printf '{"jsonrpc":"2.0","id":"%s","error":{"code":-32601,"message":"unknown method"}}\n' "$id" ;;
    *initialize*) printf '{"jsonrpc":"2.0","id":"%s","result":{"protocolVersion":"2025-06-18","serverInfo":{"name":"s"}}}\n' "$id" ;;
    *tools/list*) printf '{"jsonrpc":"2.0","id":"%s","result":{"tools":[]}}\n' "$id" ;;
  esac
done`
	m := NewManager()
	added := make(chan error, 1)
	go func() {
		added <- m.Add(context.Background(), ServerConfig{
			Name: "late", Command: "sh", Args: []string{"-c", script}, Env: append(os.Environ(), "PID="+pid),
		}, nil)
	}()
	var started int
	for deadline := time.Now().Add(5 * time.Second); started == 0; time.Sleep(10 * time.Millisecond) {
		if raw, err := os.ReadFile(pid); err == nil {
			started, _ = strconv.Atoi(strings.TrimSpace(string(raw)))
		}
		if time.Now().After(deadline) {
			t.Fatal("the server was never started")
		}
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if err := <-added; err == nil {
		t.Fatal("a server was added to a manager that had closed")
	}
	if got := m.Servers(); len(got) != 0 {
		t.Fatalf("servers = %+v: a manager that has closed holds a server", got)
	}
	for deadline := time.Now().Add(5 * time.Second); syscall.Kill(started, 0) == nil; time.Sleep(20 * time.Millisecond) {
		if time.Now().After(deadline) {
			_ = syscall.Kill(started, syscall.SIGKILL)
			t.Fatalf("server %d outlived the manager that started it", started)
		}
	}
}

// Watching and closing may meet in any order, and closing from what a watch
// is told of a failed refresh returns.
func TestWatchingAndClosingMeetInAnyOrder(t *testing.T) {
	for range 50 {
		m := NewManager()
		done := make(chan struct{})
		go func() { m.Watch(context.Background(), time.Millisecond, nil); close(done) }()
		_ = m.Close()
		m.Watch(context.Background(), time.Millisecond, nil)
		<-done
	}
	closed := make(chan struct{})
	m := NewManager()
	m.sources = append(m.sources, failing{})
	m.Watch(context.Background(), 10*time.Millisecond, func(error) {
		_ = m.Close()
		select {
		case <-closed:
		default:
			close(closed)
		}
	})
	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Fatal("closing from a watch's report of a failed refresh never returned")
	}
}

// failing is a tool server whose every listing fails.
type failing struct{}

func (failing) Name() string                              { return "failing" }
func (failing) Info() ServerInfo                          { return ServerInfo{} }
func (failing) Cached() []llm.Tool                        { return nil }
func (failing) Raw(string) json.RawMessage                { return nil }
func (failing) Refused() []string                         { return nil }
func (failing) Truncated() bool                           { return false }
func (failing) Close() error                              { return nil }
func (failing) Tools(context.Context) ([]llm.Tool, error) { return nil, errors.New("gone") }
func (failing) Call(context.Context, string, json.RawMessage) (*Result, error) {
	return nil, errors.New("gone")
}

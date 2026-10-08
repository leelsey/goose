// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package mcp

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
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

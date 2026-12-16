// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"sync"
	"time"
)

func (m *Manager) dispatch(ctx context.Context, req *request, seen mirrored) (any, *rpcError) {
	if agreement, ok := readMeta(req.Params); ok {
		return m.modern(ctx, req, agreement, seen)
	}
	return m.legacy(ctx, req.Method, req.Params, !seen.Present)
}

func (m *Manager) modern(ctx context.Context, req *request, agreement meta, seen mirrored) (any, *rpcError) {
	params, rerr := checkModern(req, agreement, seen)
	if rerr != nil {
		return nil, rerr
	}

	switch req.Method {
	case "server/discover":
		return m.answer(map[string]any{
			"supportedVersions": modernSpoken,
			"capabilities":      m.capabilities(true),
		}), nil

	case "tools/list":
		return m.answer(map[string]any{"tools": m.toolList(seen.Present)}), nil

	case "tools/call":
		// Arguments nobody could read are arguments the mirror check cannot
		// vouch for, and waving them through is the one answer it must not give.
		expected, err := paramHeaders(m.schemaOf(params.Name), params.Arguments)
		if err != nil {
			if errors.Is(err, errNotAnObject) {
				return nil, &rpcError{Code: -32602, status: 400, Message: errNotAnObject.Error()}
			}
			// The tool's own schema is what could not be read, which is not
			// something the caller can put right or needs the detail of. Where
			// nothing is mirrored there is nothing to check it against, and a
			// tool from a server that mirrors nothing is callable whatever its
			// annotations ask for.
			if seen.Present {
				return nil, &rpcError{
					Code: -32603, status: 500,
					Message: "this tool's schema cannot be checked against what was sent",
				}
			}
		}
		if bad := seen.checkParams(expected); bad != nil {
			return nil, bad
		}
		result, rerr := m.callTool(ctx, params.Name, params.Arguments)
		if rerr != nil {
			return nil, rerr
		}
		return m.answer(result), nil

	case "ping":
		return m.answer(map[string]any{}), nil

	default:
		return nil, &rpcError{Code: -32601, Message: "unknown method " + tame(req.Method), status: 404}
	}
}

type modernParams struct {
	Name          string          `json:"name"`
	Arguments     json.RawMessage `json:"arguments"`
	Cursor        string          `json:"cursor"`
	Notifications filter          `json:"notifications"`
}

func checkModern(req *request, agreement meta, seen mirrored) (modernParams, *rpcError) {
	var params modernParams
	if len(agreement.Caps) == 0 {
		return params, &rpcError{
			Code: -32602, Message: "io.modelcontextprotocol/clientCapabilities is required on every request",
			status: 400,
		}
	}
	if !speaksModern(agreement.Version) {
		return params, unsupportedVersion(agreement.Version)
	}
	if len(req.Params) > 0 {
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return params, &rpcError{Code: -32602, Message: "the parameters could not be read", status: 400}
		}
	}
	named := ""
	if req.Method == "tools/call" {
		named = params.Name
	}
	if err := seen.check(agreement.Version, req.Method, named); err != nil {
		return params, err
	}
	return params, nil
}

func (m *Manager) listens(req *request, seen mirrored) (filter, *rpcError, bool) {
	agreement, ok := readMeta(req.Params)
	if !ok || req.Method != "subscriptions/listen" || req.ID == nil {
		return filter{}, nil, false
	}
	params, rerr := checkModern(req, agreement, seen)
	if rerr != nil {
		return filter{}, rerr, true
	}
	return params.Notifications, nil, true
}

func (m *Manager) legacy(ctx context.Context, method string, params json.RawMessage, canNotify bool) (any, *rpcError) {
	switch method {
	case "initialize":
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		_ = json.Unmarshal(params, &p)
		return map[string]any{
			"protocolVersion": agreed(p.ProtocolVersion),
			"capabilities":    m.capabilities(canNotify),
			"serverInfo":      implementation(m.Version),
		}, nil

	case "tools/list":
		return map[string]any{"tools": m.toolList(false)}, nil

	case "tools/call":
		var p struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal(params, &p); err != nil {
			return nil, &rpcError{Code: -32602, Message: "the parameters could not be read"}
		}
		result, err := m.callTool(ctx, p.Name, p.Arguments)
		if err != nil {
			return nil, err
		}
		return result, nil

	case "ping":
		return map[string]any{}, nil

	default:
		return nil, &rpcError{Code: -32601, Message: "unknown method " + tame(method)}
	}
}

func (m *Manager) capabilities(canNotify bool) map[string]any {
	tools := map[string]any{}
	if canNotify {
		tools["listChanged"] = true
	}
	return map[string]any{"tools": tools}
}

func (m *Manager) schemaOf(name string) json.RawMessage {
	m.mu.RLock()
	e, ok := m.index[name]
	m.mu.RUnlock()
	if !ok {
		return nil
	}
	for _, t := range e.src.Cached() {
		if t.Name == e.tool {
			return t.Schema
		}
	}
	return nil
}

// toolList is the catalogue as served. A client that mirrors reads the
// annotations to know what to send, and every call it makes to a tool whose
// annotations goose cannot read is refused, so that client is not offered it.
func (m *Manager) toolList(mirrors bool) []map[string]any {
	tools := m.Tools()
	out := make([]map[string]any, 0, len(tools))
	for _, t := range tools {
		if mirrors {
			if _, err := annotated(t.Schema); err != nil {
				continue
			}
		}
		if entry := m.rawTool(t.Name); entry != nil {
			out = append(out, entry)
			continue
		}
		schema := t.Schema
		if len(schema) == 0 {
			schema = json.RawMessage(`{"type":"object","properties":{}}`)
		}
		entry := map[string]any{
			"name": t.Name, "description": t.Description, "inputSchema": schema,
		}
		if len(t.OutputSchema) > 0 {
			entry["outputSchema"] = t.OutputSchema
		}
		out = append(out, entry)
	}
	return out
}

func (m *Manager) rawTool(name string) map[string]any {
	m.mu.RLock()
	e, ok := m.index[name]
	m.mu.RUnlock()
	if !ok {
		return nil
	}
	raw := e.src.Raw(e.tool)
	if len(raw) == 0 {
		return nil
	}
	// Read with its numbers as written, which a float would round past 2^53.
	var entry map[string]any
	if readExact(raw, &entry) != nil {
		return nil
	}
	entry["name"] = name
	if schema, ok := entry["inputSchema"]; !ok || schema == nil {
		entry["inputSchema"] = json.RawMessage(`{"type":"object","properties":{}}`)
	}
	return entry
}

func (m *Manager) callTool(ctx context.Context, name string, args json.RawMessage) (map[string]any, *rpcError) {
	result, err := m.Call(ctx, name, args)
	if err != nil {
		// Only a remote server's words arrive already held to a line. A tool
		// registered here, a transport failing below one, and the name the
		// caller chose are all somebody else's text too, so the whole line is
		// held once here rather than trusted to have been held earlier. The
		// code stays goose's: a tool server saying "no such method" does not
		// mean this proxy has none, and a tool that ran and failed is not the
		// caller having named one that is not there.
		code := -32603
		if errors.Is(err, errNoSuchTool) {
			code = -32602
		}
		return nil, &rpcError{Code: code, Message: tameTo(err.Error(), maxAccount)}
	}
	out := map[string]any{
		"content": encodeContent(result.Content),
		"isError": result.IsError,
	}
	if len(result.Structured) > 0 {
		out["structuredContent"] = result.Structured
	}
	return out, nil
}

var spoken = []string{"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}

func agreed(asked string) string {
	if slices.Contains(spoken, asked) {
		return asked
	}
	return protocolVersion
}

const grace = 2 * time.Second

func (m *Manager) ServeStdio(ctx context.Context, in io.Reader, out io.Writer) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	// mu orders the writes, and errMu what one that failed left: a write a
	// client stopped reading blocks under mu, and a stop must not wait on it.
	var (
		mu, errMu sync.Mutex
		writeErr  error
	)
	failed := func() error {
		errMu.Lock()
		defer errMu.Unlock()
		return writeErr
	}
	send := func(frame map[string]any) {
		mu.Lock()
		defer mu.Unlock()
		if failed() != nil || ctx.Err() != nil {
			return
		}
		if err := json.NewEncoder(out).Encode(frame); err != nil {
			errMu.Lock()
			writeErr = err
			errMu.Unlock()
			cancel()
		}
	}

	var readErr error
	frames := make(chan []byte)
	go func() {
		defer close(frames)
		lines := &pipeLines{r: bufio.NewReaderSize(in, 64<<10), max: maxRPCBody}
		for {
			// A line past the ceiling goes on as nil, which no line read whole is.
			frame, err := lines.next()
			if err != nil {
				if !errors.Is(err, io.EOF) {
					readErr = err
				}
				return
			}
			select {
			case frames <- frame:
			case <-ctx.Done():
				return
			}
		}
	}()

	// unarm is written by whichever request goroutine arms the subscription and
	// read by this one when it returns. sync.Once orders Do against Do, not
	// against a plain read, and a read that misses it leaves the subscriber in
	// m.streams for the life of the process.
	var (
		armLegacy sync.Once
		unarmMu   sync.Mutex
		unarm     = func() {}
	)
	defer func() {
		unarmMu.Lock()
		fn := unarm
		unarmMu.Unlock()
		fn()
	}()
	pushLegacy := func() {
		armLegacy.Do(func() {
			s := m.subscribe(nil, filter{Tools: true})
			unarmMu.Lock()
			unarm = func() { m.unsubscribe(s) }
			unarmMu.Unlock()
			go func() {
				for {
					select {
					case <-ctx.Done():
						return
					case frame := <-s.frames:
						if params, ok := frame["params"].(map[string]any); ok {
							delete(params, "_meta")
						}
						send(frame)
					}
				}
			}()
		})
	}

	inFlight := &running{calls: map[string]context.CancelFunc{}}
	var wg sync.WaitGroup
	defer func() { cancel() }()
	// Whoever called this reads what a call leaves behind as it ends, a billed
	// call's row among it, once this returns. So it does not return while a
	// call is still settling, for as long as grace allows.
	settle := func() bool {
		settled := make(chan struct{})
		go func() { wg.Wait(); close(settled) }()
		select {
		case <-settled:
			return true
		case <-time.After(grace):
			return false
		}
	}
	for {
		select {
		case <-ctx.Done():
			settle()
			return failed()
		case frame, open := <-frames:
			if !open {
				if !settle() {
					cancel()
					settle()
				}
				if err := failed(); err != nil {
					return err
				}
				return readErr
			}
			if frame == nil {
				send(map[string]any{
					"jsonrpc": jsonrpcVersion, "id": nil,
					"error": map[string]any{"code": -32600, "message": "the request is larger than this server accepts"},
				})
				continue
			}
			var req request
			if err := readExact(frame, &req); err != nil {
				send(map[string]any{
					"jsonrpc": jsonrpcVersion, "id": nil,
					"error": map[string]any{"code": -32700, "message": "the request is not valid JSON"},
				})
				continue
			}
			if req.ID == nil {
				if req.Method == "notifications/cancelled" {
					inFlight.cancel(cancelledID(req.Params))
				}
				continue
			}
			wg.Add(1)
			// Registered before the next frame is read, so that a cancellation
			// right behind the request finds it.
			within, done := inFlight.start(ctx, fmt.Sprint(req.ID))
			go func(req request, within context.Context) {
				defer wg.Done()
				defer done()
				answer := map[string]any{"jsonrpc": jsonrpcVersion, "id": req.ID}
				if want, rerr, ok := m.listens(&req, mirrored{}); ok {
					if rerr != nil {
						answer["error"] = map[string]any{"code": rerr.Code, "message": rerr.Message}
						send(answer)
						return
					}
					m.stream(within, req.ID, want, send)
					if ctx.Err() == nil {
						answer["result"] = m.closed(req.ID)
						send(answer)
					}
					return
				}
				if _, modern := readMeta(req.Params); !modern && req.Method == "initialize" {
					pushLegacy()
				}
				if token := requestToken(req.Params); token != nil && req.Method == "tools/call" {
					within = WithProgress(within, func(p Progress) {
						send(progressFrame(token, p))
					})
				}
				result, rerr := m.dispatch(within, &req, mirrored{})
				if within.Err() != nil && ctx.Err() == nil {
					return
				}
				if rerr != nil {
					refusal := map[string]any{"code": rerr.Code, "message": rerr.Message}
					if len(rerr.Data) > 0 {
						refusal["data"] = rerr.Data
					}
					answer["error"] = refusal
				} else {
					answer["result"] = result
				}
				send(answer)
			}(req, within)
		}
	}
}

// pipeLines reads a client's frames, one to a line. A line past the ceiling is
// read to its end and passed over rather than ending the session: the frames
// behind it are still the client's, and the calls in flight are still running.
type pipeLines struct {
	r   *bufio.Reader
	max int
}

// next returns the next line with anything on it, nil for one past the
// ceiling, and io.EOF once the input has ended.
func (l *pipeLines) next() ([]byte, error) {
	for {
		var buf []byte
		over := false
		var err error
		for {
			var chunk []byte
			chunk, err = l.r.ReadSlice('\n')
			if !over {
				buf = append(buf, chunk...)
				// Measured on all that has been read, so a CR and LF either side
				// of a read boundary are still the terminator and not the line.
				if len(lineOf(buf)) > l.max {
					over, buf = true, nil
				}
			}
			if !errors.Is(err, bufio.ErrBufferFull) {
				break
			}
		}
		if err != nil && !errors.Is(err, io.EOF) {
			return nil, err
		}
		if over {
			return nil, nil
		}
		if line := lineOf(buf); len(line) > 0 {
			return line, nil
		}
		if err != nil {
			return nil, io.EOF
		}
	}
}

func lineOf(b []byte) []byte {
	return bytes.TrimSuffix(bytes.TrimSuffix(b, []byte("\n")), []byte("\r"))
}

type running struct {
	mu    sync.Mutex
	calls map[string]context.CancelFunc
}

func (r *running) start(ctx context.Context, id string) (context.Context, func()) {
	within, cancel := context.WithCancel(ctx)
	r.mu.Lock()
	r.calls[id] = cancel
	r.mu.Unlock()
	return within, func() {
		r.mu.Lock()
		delete(r.calls, id)
		r.mu.Unlock()
		cancel()
	}
}

func (r *running) cancel(id string) {
	if id == "" {
		return
	}
	r.mu.Lock()
	cancel := r.calls[id]
	r.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func cancelledID(params json.RawMessage) string {
	if len(params) == 0 {
		return ""
	}
	var body struct {
		RequestID json.RawMessage `json:"requestId"`
	}
	if json.Unmarshal(params, &body) != nil || len(body.RequestID) == 0 {
		return ""
	}
	var id any
	if readExact(body.RequestID, &id) != nil {
		return ""
	}
	return fmt.Sprint(id)
}

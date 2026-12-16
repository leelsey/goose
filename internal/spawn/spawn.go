// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

// Package spawn runs a child process and owns its lifetime.
package spawn

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	DefaultGrace = 3 * time.Second
	stderrTail   = 16 << 10
)

type Options struct {
	Binary string
	Args   []string
	Dir    string
	// Env is the child's whole environment, never inherited; nil is empty.
	Env   []string
	Stdin []byte
	Grace time.Duration
	// Lingers lets what the child starts outlive it until it is asked to stop:
	// a launcher may exit and leave the server it started on its pipes. The
	// group is then ended once that server's output has ended, or the child
	// is closed or its context ends.
	Lingers bool
}

type Process struct {
	cmd     *exec.Cmd
	group   *group
	stdout  *output
	stdin   io.WriteCloser
	stderr  *ring
	lingers bool

	grace time.Duration
	// stop asks the child to stop; settled says it has exited and what it
	// started has been ended with it, so it may be reaped; reaped says it has
	// been.
	stop    chan struct{}
	halt    sync.Once
	settled chan struct{}
	reaped  chan struct{}

	once sync.Once
	err  error

	// interrupted is the context's error where its ending asked the child to
	// stop before it exited, so that a child that then exits cleanly reads as
	// cut short rather than finished. reaping says Wait has begun, after which
	// the child's pid may name somebody else's group.
	mu          sync.Mutex
	interrupted error
	reaping     bool
}

// output is the child's output, which says when its group has stopped writing
// to it: a read that meets its end, not one cut short by Close.
type output struct {
	io.ReadCloser
	once  sync.Once
	ended chan struct{}
}

func (o *output) Read(b []byte) (int, error) {
	n, err := o.ReadCloser.Read(b)
	if err == io.EOF {
		o.once.Do(func() { close(o.ended) })
	}
	return n, err
}

func StartPiped(ctx context.Context, o Options) (*Process, error) {
	return start(ctx, o, true)
}

func Start(ctx context.Context, o Options) (*Process, error) {
	return start(ctx, o, false)
}

func (p *Process) Write(b []byte) (int, error) {
	if p.stdin == nil {
		return 0, errors.New("spawn: process has no open stdin")
	}
	return p.stdin.Write(b)
}

func start(ctx context.Context, o Options, piped bool) (*Process, error) {
	if o.Binary == "" {
		return nil, errors.New("spawn: no binary")
	}
	if o.Grace <= 0 {
		o.Grace = DefaultGrace
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("spawn %s: %w", o.Binary, err)
	}
	// The context is watched here rather than by exec, whose own ending
	// reaches the child alone and never what it started.
	cmd := exec.Command(o.Binary, o.Args...)
	cmd.Dir = o.Dir
	cmd.Env = o.Env
	if cmd.Env == nil {
		cmd.Env = []string{}
	}
	setProcessGroup(cmd)
	cmd.WaitDelay = o.Grace

	var stdin io.WriteCloser
	switch {
	case piped:
		var err error
		if stdin, err = cmd.StdinPipe(); err != nil {
			return nil, err
		}
	case len(o.Stdin) > 0:
		cmd.Stdin = bytes.NewReader(o.Stdin)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	errBuf := newRing(stderrTail)
	cmd.Stderr = errBuf

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("spawn %s: %w", o.Binary, err)
	}
	p := &Process{
		cmd: cmd, group: newGroup(cmd), stderr: errBuf, grace: o.Grace, lingers: o.Lingers,
		stdout: &output{ReadCloser: stdout, ended: make(chan struct{})}, stdin: stdin,
		stop: make(chan struct{}), settled: make(chan struct{}), reaped: make(chan struct{}),
	}
	go p.watch(ctx)
	return p, nil
}

// watch ends what the child started once the child has exited, or once it has
// been asked to stop and given its grace, and only then lets it be reaped:
// until it is, its pid names its group and no other.
func (p *Process) watch(ctx context.Context) {
	exited := make(chan error, 1)
	go func() { exited <- p.group.exited() }()
	select {
	case err := <-exited:
		if err != nil {
			p.watchAlone(ctx)
			return
		}
		if p.lingers {
			p.linger(ctx.Done())
		}
	case <-ctx.Done():
		p.interrupt(ctx.Err())
		p.end(exited)
	case <-p.stop:
		p.end(exited)
	}
	p.group.kill()
	close(p.settled)
}

func (p *Process) interrupt(err error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.interrupted = err
}

// linger keeps a child that has exited unreaped, so that its pid still names
// its group, for as long as what it started may still be serving on its
// output, and asks that to stop, with its grace, once the child is closed.
func (p *Process) linger(done <-chan struct{}) {
	select {
	case <-p.stdout.ended:
		return
	case <-done:
	case <-p.stop:
	}
	p.group.interrupt()
	select {
	case <-p.stdout.ended:
	case <-time.After(p.grace):
	}
}

func (p *Process) end(exited <-chan error) {
	p.group.interrupt()
	select {
	case <-exited:
	case <-time.After(p.grace):
		p.group.kill()
		<-exited
	}
}

// watchAlone is watch where the child's exit cannot be seen short of reaping
// it. The group is signalled only until Wait begins, and the child alone
// after, through the handle reaping it keeps.
func (p *Process) watchAlone(ctx context.Context) {
	close(p.settled)
	select {
	case <-ctx.Done():
		p.interrupt(ctx.Err())
	case <-p.stop:
	case <-p.reaped:
		return
	}
	p.signal(p.group.interrupt, func() error { return p.cmd.Process.Signal(os.Interrupt) })
	select {
	case <-p.reaped:
	case <-time.After(p.grace):
		p.signal(p.group.kill, p.cmd.Process.Kill)
	}
}

func (p *Process) signal(group func(), child func() error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.reaping {
		group()
		return
	}
	if child() != nil {
		_ = p.cmd.Process.Kill()
	}
}

func (p *Process) Stdout() io.Reader { return p.stdout }

func (p *Process) Stderr() string { return strings.TrimSpace(string(p.stderr.Bytes())) }

func (p *Process) Wait() error {
	p.once.Do(func() {
		<-p.settled
		p.mu.Lock()
		p.reaping = true
		p.mu.Unlock()
		err := p.cmd.Wait()
		p.mu.Lock()
		interrupted := p.interrupted
		p.mu.Unlock()
		switch {
		// A child that exited cleanly has not failed for what something it
		// left out of reach of its group still held of its output, but one
		// its context had asked to stop was cut short, whatever it exited
		// with, as exec reports it.
		case err != nil && !(errors.Is(err, exec.ErrWaitDelay) && p.cmd.ProcessState.Success()):
			p.err = err
		case interrupted != nil:
			p.err = interrupted
		}
		p.group.release()
		close(p.reaped)
	})
	return p.err
}

// Close asks the child to stop and waits for it, killing it, and everything it
// started, once the grace has passed.
func (p *Process) Close() error {
	if p.stdin != nil {
		_ = p.stdin.Close()
	}
	p.halt.Do(func() { close(p.stop) })
	// What a child that exited left serving says it has stopped by ending its
	// output, which a read this cut short would never see. Wait closes the
	// output once the child is reaped.
	if !p.lingers {
		_ = p.stdout.Close()
	}
	err := p.Wait()
	if err != nil && isSignalled(err) {
		return nil
	}
	return err
}

func (p *Process) ExitCode() int {
	if p.cmd.ProcessState == nil {
		return -1
	}
	return p.cmd.ProcessState.ExitCode()
}

type Vault struct {
	dir string
	mu  sync.Mutex
	// uses counts the holders of each file File handed out and Release has
	// not yet taken back.
	uses map[string]int
}

func OpenVault(parent, prefix string) (*Vault, error) {
	dir, err := os.MkdirTemp(parent, prefix)
	if err != nil {
		return nil, err
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		_ = os.RemoveAll(dir)
		return nil, err
	}
	return &Vault{dir: dir, uses: map[string]int{}}, nil
}

func (v *Vault) Dir() string { return v.dir }

func (v *Vault) File(prefix, content string) (string, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.dir == "" {
		return "", errors.New("spawn: the vault is closed")
	}
	name := filepath.Join(v.dir, prefix+"-"+shortHash(content)+".txt")
	if info, err := os.Lstat(name); err == nil {
		if info.Mode().IsRegular() && info.Size() == int64(len(content)) {
			v.uses[name]++
			return name, nil
		}
		if err := os.Remove(name); err != nil {
			return "", err
		}
	}
	f, err := os.OpenFile(name, os.O_CREATE|os.O_EXCL|os.O_WRONLY|openNoFollow, 0o600)
	if err != nil {
		return "", err
	}
	defer f.Close()
	if _, err := f.WriteString(content); err != nil {
		return "", err
	}
	v.uses[name]++
	return name, nil
}

// Release takes back a file File handed out, and removes it once nobody else
// it was handed to still holds it.
func (v *Vault) Release(name string) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.uses[name] > 1 {
		v.uses[name]--
		return nil
	}
	if _, held := v.uses[name]; !held || v.dir == "" {
		return nil
	}
	delete(v.uses, name)
	if err := os.Remove(name); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	return nil
}

func (v *Vault) Close() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.dir == "" {
		return nil
	}
	dir := v.dir
	v.dir, v.uses = "", map[string]int{}
	return os.RemoveAll(dir)
}

func ScrubEnv(environ []string, allow []string, extra map[string]string) []string {
	allowed := make(map[string]bool, len(allow))
	for _, name := range allow {
		allowed[name] = true
	}
	out := make([]string, 0, len(allow)+len(extra))
	for _, kv := range environ {
		name, _, ok := strings.Cut(kv, "=")
		if ok && allowed[name] {
			out = append(out, kv)
		}
	}
	for k, v := range extra {
		out = append(out, k+"="+v)
	}
	return out
}

type ring struct {
	mu   sync.Mutex
	buf  []byte
	size int
	full bool
	pos  int
}

func newRing(size int) *ring { return &ring{buf: make([]byte, size), size: size} }

func (r *ring) Write(p []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	n := len(p)
	if n >= r.size {
		copy(r.buf, p[n-r.size:])
		r.pos, r.full = 0, true
		return n, nil
	}
	written := copy(r.buf[r.pos:], p)
	if written < n {
		copy(r.buf, p[written:])
	}
	// Reaching the end fills the buffer just as wrapping past it does.
	if r.pos+n >= r.size {
		r.full = true
	}
	r.pos = (r.pos + n) % r.size
	return n, nil
}

func (r *ring) Bytes() []byte {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.full {
		return append([]byte(nil), r.buf[:r.pos]...)
	}
	out := make([]byte, 0, r.size)
	out = append(out, r.buf[r.pos:]...)
	return append(out, r.buf[:r.pos]...)
}

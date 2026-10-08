// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpx

import (
	"net/http"
	"strings"
)

// cleanHeaders keeps a value a backend chose, such as its answer's id or the
// service tier inside the usage, from breaking the answer it rides on: a
// control character has no place in a header, and a client that meets one
// drops the whole response. Trailers are set after the body, so they are
// cleaned once the handler is done.
func cleanHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cw := &cleanWriter{ResponseWriter: w}
		// A writer that cannot flush must still read as one that cannot.
		if f, ok := w.(http.Flusher); ok {
			next.ServeHTTP(&cleanFlusher{cleanWriter: cw, f: f}, r)
		} else {
			next.ServeHTTP(cw, r)
		}
		clean(w.Header())
	})
}

type cleanWriter struct {
	http.ResponseWriter
	sent bool
}

func (c *cleanWriter) before() {
	if !c.sent {
		c.sent = true
		clean(c.Header())
	}
}

func (c *cleanWriter) WriteHeader(status int) {
	c.before()
	c.ResponseWriter.WriteHeader(status)
}

func (c *cleanWriter) Write(p []byte) (int, error) {
	c.before()
	return c.ResponseWriter.Write(p)
}

func (c *cleanWriter) Unwrap() http.ResponseWriter { return c.ResponseWriter }

type cleanFlusher struct {
	*cleanWriter
	f http.Flusher
}

func (c *cleanFlusher) Flush() {
	c.before()
	c.f.Flush()
}

func clean(h http.Header) {
	for _, vs := range h {
		for i, v := range vs {
			if strings.IndexFunc(v, control) >= 0 {
				vs[i] = strings.Map(func(r rune) rune {
					if control(r) {
						return -1
					}
					return r
				}, v)
			}
		}
	}
}

// control is a character a header value may not hold: any below a space but
// the tab, and DEL.
func control(r rune) bool { return r < ' ' && r != '\t' || r == 0x7f }

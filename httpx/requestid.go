// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpx

import (
	"crypto/rand"
	"net/http"

	"github.com/leelsey/goose/usage"
)

// RequestIDHeader names a request on its way in and on its answer, so that a
// line of the log, a row of the ledger and a client's own record of the call
// can be matched. It is not sent upstream.
const RequestIDHeader = "X-Request-Id"

// UpstreamRequestIDHeader carries the backend's own id for a forwarded call,
// which its support asks for.
const UpstreamRequestIDHeader = "X-Upstream-Request-Id"

const maxRequestID = 128

// identify gives a request its id: the one a client or a proxy in front sent,
// where it is one a log line can carry as it is, or a fresh one.
func (s *Server) identify(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := r.Header.Get(RequestIDHeader)
		if !requestID(id) {
			id = rand.Text()
		}
		w.Header().Set(RequestIDHeader, id)
		next.ServeHTTP(w, r.WithContext(usage.WithRequest(r.Context(), id)))
	})
}

// requestID says an id is one to keep: letters, digits and . _ : - only,
// since it goes into a log line and a ledger row as it was written.
func requestID(id string) bool {
	if id == "" || len(id) > maxRequestID {
		return false
	}
	for _, r := range id {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == ':' || r == '-') {
			return false
		}
	}
	return true
}

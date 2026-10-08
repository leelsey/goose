// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpx

import (
	"crypto/sha256"
	"crypto/subtle"
	"net/http"
	"time"

	"github.com/leelsey/goose/llm"
)

// Key is a key the proxy accepts beside Options.APIKey, under a name the
// ledger and the metrics carry, so a proxy shared by several callers can tell
// them apart and turn one away without turning away the rest. MaxPerMinute,
// where set, is this key's own allowance in place of the proxy's.
type Key struct {
	Name         string
	Secret       string
	MaxPerMinute int
}

// proxyKey is a key as the proxy holds it: its digest rather than the key, so
// that comparing a credential with it takes the same time however much of it
// matches.
type proxyKey struct {
	name string
	sum  [sha256.Size]byte
	rate *limiter
}

const maxKeyName = 64

func proxyKeys(o Options, now func() time.Time) ([]proxyKey, error) {
	var keys []proxyKey
	if o.APIKey != "" {
		keys = append(keys, proxyKey{sum: sha256.Sum256([]byte(o.APIKey))})
	}
	names := map[string]bool{}
	for _, k := range o.Keys {
		switch {
		case !keyName(k.Name):
			return nil, llm.Errorf(llm.KindInvalidRequest,
				"a key's name is letters, digits, '.', '_' or '-', up to %d of them, and %q is not", maxKeyName, k.Name)
		case names[k.Name]:
			return nil, llm.Errorf(llm.KindInvalidRequest, "two keys are named %q", k.Name)
		case k.Secret == "":
			return nil, llm.Errorf(llm.KindInvalidRequest, "the key named %q is empty", k.Name)
		case k.MaxPerMinute < 0:
			return nil, llm.Errorf(llm.KindInvalidRequest, "the key named %q has a negative allowance", k.Name)
		}
		names[k.Name] = true
		sum := sha256.Sum256([]byte(k.Secret))
		for _, held := range keys {
			if held.sum == sum {
				return nil, llm.Errorf(llm.KindInvalidRequest, "the key named %q is the same as another, so nothing could tell their callers apart", k.Name)
			}
		}
		keys = append(keys, proxyKey{name: k.Name, sum: sum, rate: newLimiter(k.MaxPerMinute, now)})
	}
	return keys, nil
}

func keyName(s string) bool {
	if s == "" || len(s) > maxKeyName {
		return false
	}
	for _, r := range s {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-') {
			return false
		}
	}
	return true
}

func (s *Server) guarded() bool { return len(s.keys) > 0 }

// match is the proxy's key a credential is. Every key is compared, so the time
// it takes does not say which one matched either.
func (s *Server) match(credential string) (*proxyKey, bool) {
	sum := sha256.Sum256([]byte(credential))
	found := -1
	for i := range s.keys {
		if subtle.ConstantTimeCompare(sum[:], s.keys[i].sum[:]) == 1 {
			found = i
		}
	}
	if found < 0 {
		return nil, false
	}
	return &s.keys[found], true
}

// proven is the proxy key a request proves, of every credential it presents.
func (s *Server) proven(r *http.Request) (*proxyKey, bool) {
	var key *proxyKey
	for _, credential := range presentedAll(r) {
		if k, ok := s.match(credential); ok && key == nil {
			key = k
		}
	}
	return key, key != nil
}

// keyLimited says some key has an allowance of its own.
func (s *Server) keyLimited() bool {
	for _, k := range s.keys {
		if k.rate != nil {
			return true
		}
	}
	return false
}

// operatorOnly keeps what every caller's use adds up to, such as the metrics,
// from a caller who holds only a named key: one tenant of a shared proxy is not
// told the others' names or what they spent. The shared key is the operator's.
func (s *Server) operatorOnly(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		operator, named := false, false
		for _, credential := range presentedAll(r) {
			if k, ok := s.match(credential); ok {
				operator = operator || k.name == ""
				named = named || k.name != ""
			}
		}
		if named && !operator {
			s.refuse(w, r, llm.Errorf(llm.KindPermission, "this is the operator's, and a named key is a caller's"))
			return
		}
		next.ServeHTTP(w, r)
	})
}

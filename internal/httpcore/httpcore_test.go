// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpcore

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/leelsey/goose/llm"
)

func TestDiscardedRetriesAreBooked(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if calls < 3 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte("overloaded"))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	var booked []llm.Attempted
	a := &llm.Attempt{
		Provider: "stub", Model: "m", Request: &llm.Request{Model: "asked"},
		Book: func(rec llm.Attempted) { booked = append(booked, rec) },
	}
	c := &Caller{Provider: "stub", HTTP: srv.Client(), MaxRetries: 3, Backoff: time.Millisecond}
	resp, err := c.Do(context.Background(), Request{URL: srv.URL, OnDiscard: BookDiscards(a)})
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	if calls != 3 {
		t.Fatalf("calls = %d", calls)
	}
	if len(booked) != 2 {
		t.Fatalf("booked %d rows, want one per delivered attempt that was thrown away", len(booked))
	}
	for _, rec := range booked {
		if !rec.Sent || rec.Outcome != llm.OutcomeDiscarded || rec.Status != 503 {
			t.Fatalf("row = %+v", rec)
		}
		if rec.Provider != "stub" || rec.Requested != "asked" {
			t.Fatalf("row = %+v: a row nothing can attribute is no use", rec)
		}
	}
}

func TestUnsentFailuresAreNotBooked(t *testing.T) {
	var booked int
	a := &llm.Attempt{Provider: "stub", Book: func(llm.Attempted) { booked++ }}
	c := &Caller{Provider: "stub", MaxRetries: 2, Backoff: time.Millisecond}
	_, err := c.Do(context.Background(), Request{
		URL: "http://127.0.0.1:1", OnDiscard: BookDiscards(a),
		Sign: func(context.Context, *http.Request, []byte) error { return context.Canceled },
	})
	if err == nil {
		t.Fatal("signing failed, so nothing should have been sent")
	}
	if booked != 0 {
		t.Fatal("a request that never left the process was booked as billed")
	}
}

func TestADeadlineThatEndsWhileSigningIsATimeout(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	c := &Caller{Provider: "stub"}
	_, err := c.Do(ctx, Request{
		URL: "http://127.0.0.1:1",
		Sign: func(ctx context.Context, _ *http.Request, _ []byte) error {
			<-ctx.Done()
			return ctx.Err()
		},
	})
	e := llm.AsError(err)
	if e == nil || e.Kind != llm.KindTimeout {
		t.Fatalf("err = %+v: a credential still on its way when time ran out is not a refused key", e)
	}
	if e.Sent {
		t.Fatal("nothing left the process, so nothing was billed")
	}
}

func TestRequestLimitRefusesBeforeAnythingIsSent(t *testing.T) {
	var reached bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reached = true
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c := &Caller{Provider: "p", HTTP: srv.Client()}
	_, err := c.Do(context.Background(), Request{
		URL: srv.URL, Body: make([]byte, 64), Limits: llm.Limits{MaxRequestBytes: 16},
	})
	e := llm.AsError(err)
	if e == nil || e.Code != llm.PolicyBodyTooLarge {
		t.Fatalf("err = %v, want %s", err, llm.PolicyBodyTooLarge)
	}
	if e.Sent {
		t.Fatal("nothing left the process, so nothing was billed")
	}
	if reached {
		t.Fatal("the request must not reach the backend")
	}
}

func TestResponseLimitStopsAnUpstreamThatKeepsSending(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write(make([]byte, 1<<16))
	}))
	defer srv.Close()

	c := &Caller{Provider: "p", HTTP: srv.Client()}
	resp, err := c.Do(context.Background(), Request{URL: srv.URL, Limits: llm.Limits{MaxResponseBytes: 128}})
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, err = io.ReadAll(resp.Body)
	if e := llm.AsError(err); e == nil || e.Code != llm.PolicyBodyTooLarge {
		t.Fatalf("err = %v, want %s", err, llm.PolicyBodyTooLarge)
	}
}

func TestResponseLimitPassesABodyThatExactlyFitsIt(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write(make([]byte, 128))
	}))
	defer srv.Close()

	c := &Caller{Provider: "p", HTTP: srv.Client()}
	resp, err := c.Do(context.Background(), Request{URL: srv.URL, Limits: llm.Limits{MaxResponseBytes: 128}})
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read = %v: a body that fills the allowance is not over it", err)
	}
	if len(b) != 128 {
		t.Fatalf("read %d bytes", len(b))
	}
}

func TestBackoffIsDithered(t *testing.T) {
	seen := map[time.Duration]bool{}
	for range 64 {
		seen[wait(time.Second, 2, 0)] = true
	}
	if len(seen) < 8 {
		t.Fatalf("%d distinct waits: a convoy retries in lockstep", len(seen))
	}
	for d := range seen {
		if d > 4*time.Second {
			t.Fatalf("wait = %s: the jitter must stay inside the window", d)
		}
	}
}

func TestRetryAfterIsHonouredAndBounded(t *testing.T) {
	if d := wait(time.Second, 0, 2*time.Second); d < 2*time.Second || d > 2*time.Second+200*time.Millisecond {
		t.Fatalf("wait = %s: the upstream named two seconds", d)
	}
	if d := wait(time.Second, 0, time.Hour); d > maxBackoff+maxBackoff/10 {
		t.Fatalf("wait = %s: an hour is not a wait a proxy takes", d)
	}
}

func TestClientKeepsConnectionsToOneUpstream(t *testing.T) {
	tr, ok := NewClient(time.Minute).Transport.(*http.Transport)
	if !ok {
		t.Fatal("transport is not an *http.Transport")
	}
	if tr.MaxIdleConnsPerHost < IdleConnsPerHost {
		t.Fatalf("MaxIdleConnsPerHost = %d: a proxy talks to few hosts and many callers", tr.MaxIdleConnsPerHost)
	}
}

func TestAPassthroughCarriesNoCredentialItWasGiven(t *testing.T) {
	src := http.Header{
		"Authorization":       {"Bearer client"},
		"X-Api-Key":           {"anthropic-key"},
		"X-Goog-Api-Key":      {"google-key"},
		"Api-Key":             {"azure-key"},
		"X-Goog-User-Project": {"someone"},
		"Openai-Organization": {"org-caller"},
		"Openai-Project":      {"proj-caller"},
		"Cookie":              {"session=1"},
		"Host":                {"proxy.example"},
		"Content-Length":      {"12"},
		"Content-Type":        {"application/json"},
		"Anthropic-Version":   {"2023-06-01"},
		"Connection":          {"keep-alive"},
	}
	dst := http.Header{}
	ForwardPassthrough(dst, src)

	for _, gone := range []string{
		"Authorization", "X-Api-Key", "X-Goog-Api-Key", "Api-Key",
		"X-Goog-User-Project", "OpenAI-Organization", "OpenAI-Project",
		"Cookie", "Host", "Content-Length", "Connection",
	} {
		if dst.Get(gone) != "" {
			t.Errorf("%s reached the backend", gone)
		}
	}
	for _, kept := range []string{"Content-Type", "Anthropic-Version"} {
		if dst.Get(kept) == "" {
			t.Errorf("%s belongs to the message and was dropped", kept)
		}
	}
}

// The gate takes a key in the query, and a backend handed one there keeps it in
// its logs with the rest of the address.
func TestAPassthroughQueryCarriesNoCredential(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"", ""},
		{"alt=sse&n=1", "alt=sse&n=1"},
		{"key=GATE&alt=sse", "alt=sse"},
		{"KEY=GATE", ""},
		{"api_key=a&api-key=b&access_token=c&limit=2", "limit=2"},
		{"n=1&key=a&key=b", "n=1"},
	} {
		got, err := PassQuery("p", tc.in)
		if err != nil {
			t.Fatalf("PassQuery(%q) = %v", tc.in, err)
		}
		if got != tc.want {
			t.Errorf("PassQuery(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if _, err := PassQuery("p", "key=GATE;alt=sse"); llm.AsError(err).Kind != llm.KindInvalidRequest {
		t.Fatalf("err = %v: a query nobody can read may carry a key nobody can find", err)
	}
}

func TestAConfiguredHeaderIsTheOperators(t *testing.T) {
	dst := http.Header{"X-Gateway-Auth": {"from-the-caller"}, "X-Trace": {"t"}}
	Overlay(dst, http.Header{"X-Gateway-Auth": {"gw-secret"}, "X-Extra": {"a", "b"}})
	if got := dst.Values("X-Gateway-Auth"); len(got) != 1 || got[0] != "gw-secret" {
		t.Fatalf("X-Gateway-Auth = %q: the operator set it for this backend", got)
	}
	if len(dst.Values("X-Extra")) != 2 || dst.Get("X-Trace") != "t" {
		t.Fatalf("header = %+v", dst)
	}
}

func TestARefusalIsReadForWhatItsStatusDoesNotSay(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"key not valid"}}`))
	}))
	defer srv.Close()

	c := &Caller{Provider: "p", HTTP: srv.Client(), Refine: func(e *llm.Error) {
		if strings.Contains(e.Body, "key not valid") {
			e.Kind = llm.KindAuth
		}
	}}
	_, err := c.Do(context.Background(), Request{URL: srv.URL})
	if e := llm.AsError(err); e.Kind != llm.KindAuth || e.Status != http.StatusBadRequest {
		t.Fatalf("err = %+v", e)
	}
}

func TestAnErrorKeepsNoMoreOfAnInBandBodyThanOfARefusal(t *testing.T) {
	if got := ErrorBody(make([]byte, errBodyCap*2)); len(got) != errBodyCap {
		t.Fatalf("kept %d bytes, want %d", len(got), errBodyCap)
	}
}

// A backend that could not be reached was sent nothing, so nothing it might
// have billed is left out of the ledger; one that was reached may have been.
func TestARequestThatNeverConnectedWasNotSent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	url := srv.URL
	srv.Close()
	_, err := (&Caller{Provider: "p"}).Do(context.Background(), Request{URL: url, Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || e.Kind != llm.KindTransport || e.Sent {
		t.Fatalf("err = %+v: a connection refused carried nothing", e)
	}
	hung := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if h, ok := w.(http.Hijacker); ok {
			c, _, _ := h.Hijack()
			_ = c.Close()
		}
	}))
	defer hung.Close()
	_, err = (&Caller{Provider: "p"}).Do(context.Background(), Request{URL: hung.URL, Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || !e.Sent {
		t.Fatalf("err = %+v: a request that reached the backend may have been billed", e)
	}
}

// A connection that was never made carried nothing, whether a deadline or the
// caller leaving ended the dial or the wait before trying again.
func TestARequestEndedBeforeItConnectedWasNotSent(t *testing.T) {
	hanging := &http.Client{Transport: &http.Transport{DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
		<-ctx.Done()
		return nil, &net.OpError{Op: "dial", Net: network, Err: ctx.Err()}
	}}}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err := (&Caller{Provider: "p", HTTP: hanging}).Do(ctx, Request{URL: "http://leelsey.com/", Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || e.Kind != llm.KindTimeout || e.Sent {
		t.Fatalf("err = %+v: a dial the deadline ended carried nothing", e)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	url := srv.URL
	srv.Close()
	ctx, cancel = context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err = (&Caller{Provider: "p", MaxRetries: 3, Backoff: time.Second}).Do(ctx, Request{URL: url, Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || e.Sent {
		t.Fatalf("err = %+v: the wait after a refused connection ended, and nothing had been sent", e)
	}
}

// A request Go's transport never sought a connection for, the caller having
// gone already or a header it would not send, carried nothing.
func TestARequestNeverOfferedToTheBackendWasNotSent(t *testing.T) {
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hits++ }))
	defer srv.Close()
	gone, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := (&Caller{Provider: "p"}).Do(gone, Request{URL: srv.URL, Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || e.Sent {
		t.Fatalf("err = %+v: a caller gone before anything was sent", e)
	}
	_, err = (&Caller{Provider: "p", HTTP: NewClient(0)}).Do(context.Background(), Request{URL: srv.URL, Body: []byte(`{}`), Header: http.Header{"X-Key": {"sk\nbad"}}})
	if e := llm.AsError(err); e == nil || e.Sent || hits != 0 {
		t.Fatalf("err = %+v, hits = %d: a header Go would not send went nowhere", e, hits)
	}
}

// failing is a transport an embedder wrote that says nothing of its
// connections.
type failing struct{}

func (failing) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, errors.New("reset by peer")
}

// A transport that says nothing of whether it wrote the request may have, so
// what it failed after is taken to have been sent.
func TestATransportThatSaysNothingIsTakenToHaveSent(t *testing.T) {
	_, err := (&Caller{Provider: "p", HTTP: &http.Client{Transport: failing{}}}).Do(context.Background(), Request{URL: "http://leelsey.com/", Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || !e.Sent {
		t.Fatalf("err = %+v: what may have been billed was booked as not sent", e)
	}
}

// A client that names no transport uses whatever the default is, which may be
// one that says nothing of its connections.
func TestADefaultTransportReplacedIsReadAsWhatItIs(t *testing.T) {
	was := http.DefaultTransport
	http.DefaultTransport = failing{}
	defer func() { http.DefaultTransport = was }()
	_, err := (&Caller{Provider: "p", HTTP: &http.Client{}}).Do(context.Background(), Request{URL: "http://leelsey.com/", Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || !e.Sent {
		t.Fatalf("err = %+v: what a transport that says nothing may have sent was booked as not sent", e)
	}
}

// A caller that leaves while a retry waits was sent what the attempt before
// the wait was.
func TestACallerGoneDuringTheWaitKeepsWhatWasSent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusServiceUnavailable) }))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	_, err := (&Caller{Provider: "p", HTTP: NewClient(0), MaxRetries: 3, Backoff: time.Minute}).Do(ctx, Request{URL: srv.URL, Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || !e.Sent {
		t.Fatalf("err = %+v: what was sent before the wait was booked as not sent", e)
	}
}

// wrapping is a transport an embedder wrote around Go's own, which says
// through it what Go's did with the request.
type wrapping struct{ http.RoundTripper }

// A transport that wraps Go's own says whether the request was written, so
// one that failed once connected, before it was, is not taken to have sent it.
func TestAWrappedTransportSaysWhatItsOwnDid(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	defer srv.Close()
	// A TLS handshake with a server that speaks none fails after connecting.
	tls := strings.Replace(srv.URL, "http://", "https://", 1)
	_, err := (&Caller{Provider: "p", HTTP: &http.Client{Transport: wrapping{NewClient(0).Transport}}}).Do(context.Background(), Request{URL: tls, Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || e.Sent {
		t.Fatalf("err = %+v: a request Go's transport never wrote was booked as sent", e)
	}
}

// A caller gone before the request was made sent nothing, whatever the
// transport would have said of it.
func TestARequestForACallerAlreadyGoneWasNotSent(t *testing.T) {
	gone, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := (&Caller{Provider: "p", HTTP: &http.Client{Transport: failing{}}}).Do(gone, Request{URL: "http://leelsey.com/", Body: []byte(`{}`)})
	if e := llm.AsError(err); e == nil || e.Sent {
		t.Fatalf("err = %+v: nothing was made for a caller already gone", e)
	}
}

// A redirect to another origin is not followed: Go keeps back Authorization
// from another host, but not a vendor's own key header, nor the body on a 307.
func TestARedirectOffTheOriginTakesNoKeyWithIt(t *testing.T) {
	reached := false
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reached = true
	}))
	defer other.Close()
	// The same server by another name is another origin to the client.
	elsewhere := strings.Replace(other.URL, "127.0.0.1", "localhost", 1)
	calls := 0
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		http.Redirect(w, r, elsewhere+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	defer first.Close()

	c := &Caller{Provider: "p", HTTP: NewClient(0), MaxRetries: 2, Backoff: time.Millisecond}
	_, err := c.Do(context.Background(), Request{
		URL: first.URL + "/v1/messages", Body: []byte(`{"prompt":"secret"}`),
		Header: http.Header{"X-Api-Key": {"sk-secret"}},
	})
	if reached {
		t.Fatal("the key and the body went to the origin the redirect named")
	}
	e := llm.AsError(err)
	if e == nil || e.Status != http.StatusTemporaryRedirect || e.Retryable || calls != 1 {
		t.Fatalf("err = %+v after %d calls: the redirect is the backend's answer, and asking again would meet it again", e, calls)
	}
}

// A redirect that stays within the origin is followed as before.
func TestARedirectWithinTheOriginIsFollowed(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/old" {
			http.Redirect(w, r, "/new", http.StatusPermanentRedirect)
			return
		}
		if r.Header.Get("X-Api-Key") != "sk-secret" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	resp, err := (&Caller{Provider: "p", HTTP: NewClient(0)}).Do(context.Background(), Request{
		URL: srv.URL + "/old", Body: []byte(`{}`), Header: http.Header{"X-Api-Key": {"sk-secret"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
}

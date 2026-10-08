// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpx

import (
	"bytes"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/leelsey/goose"
	"github.com/leelsey/goose/usage"
	"github.com/leelsey/goose/wire"
	"github.com/leelsey/goose/wire/openaichat"
)

func TestEveryRequestIsNamedOnItsAnswerItsRowAndItsLogLine(t *testing.T) {
	mem := usage.NewMemory()
	c, err := goose.New(goose.WithProvider(&stub{}), goose.WithUsage(mem))
	if err != nil {
		t.Fatal(err)
	}
	var log bytes.Buffer
	s, err := New(c, Options{
		Codecs: []wire.Codec{openaichat.New(openaichat.Options{})},
		Logger: slog.New(slog.NewTextHandler(&log, nil)), LogRequests: true, CORS: true, CORSOrigin: "https://app.example",
	})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)

	for sent, kept := range map[string]bool{
		"trace-42:a.b_c":         true,
		"":                       false,
		"two words":              false,
		`id"with=quote`:          false,
		strings.Repeat("a", 129): false,
		strings.Repeat("a", 128): true,
	} {
		header := http.Header{"Origin": []string{"https://app.example"}}
		if sent != "" {
			header.Set(RequestIDHeader, sent)
		}
		resp := post(t, srv, "/v1/chat/completions", ask, header)
		resp.Body.Close()
		got := resp.Header.Get(RequestIDHeader)
		switch {
		case kept && got != sent:
			t.Errorf("%q came back as %q: a usable id is kept", sent, got)
		case !kept && (got == sent || !requestID(got)):
			t.Errorf("%q came back as %q: an id a log line cannot carry is replaced by a fresh one", sent, got)
		}
		rows := mem.Records()
		if row := rows[len(rows)-1]; row.Request != got {
			t.Errorf("the row says %q and the answer %q", row.Request, got)
		}
		if !strings.Contains(log.String(), "request="+got) {
			t.Errorf("the log does not name %q:\n%s", got, log.String())
		}
		if !strings.Contains(resp.Header.Get("Access-Control-Expose-Headers"), RequestIDHeader) {
			t.Errorf("a page cannot read the id: %q", resp.Header.Get("Access-Control-Expose-Headers"))
		}
	}
}

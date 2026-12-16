// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package cloudauth

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestContainerCredentialsAreReadAndCached(t *testing.T) {
	var reads int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "tok" {
			t.Errorf("the endpoint checks the token it was given: %q", r.Header.Get("Authorization"))
		}
		reads++
		_, _ = w.Write([]byte(`{"AccessKeyId":"AK","SecretAccessKey":"SK","Token":"ST",
			"Expiration":"` + time.Now().Add(time.Hour).Format(time.RFC3339) + `"}`))
	}))
	defer srv.Close()

	clock := time.Now()
	src := ContainerCredentials(srv.Client(), "", srv.URL, "tok", "", func() time.Time { return clock })
	for range 3 {
		creds, err := src(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		if creds.AccessKeyID != "AK" || creds.SecretAccessKey != "SK" || creds.SessionToken != "ST" {
			t.Fatalf("creds = %+v", creds)
		}
	}
	if reads != 1 {
		t.Fatalf("reads = %d: a live set was fetched again", reads)
	}
}

func TestAContainerTokenFileIsReadAtEveryRefresh(t *testing.T) {
	file := filepath.Join(t.TempDir(), "eks-pod-identity-token")
	if err := os.WriteFile(file, []byte("first\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = append(seen, r.Header.Get("Authorization"))
		_, _ = w.Write([]byte(`{"AccessKeyId":"AK","SecretAccessKey":"SK","Token":"ST",
			"Expiration":"` + time.Now().Add(time.Hour).Format(time.RFC3339) + `"}`))
	}))
	defer srv.Close()

	clock := time.Now()
	src := ContainerCredentials(srv.Client(), "", srv.URL, "fixed", file, func() time.Time { return clock })
	if _, err := src(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte("second"), 0o600); err != nil {
		t.Fatal(err)
	}
	clock = clock.Add(2 * time.Hour)
	if _, err := src(context.Background()); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 2 || seen[0] != "first" || seen[1] != "second" {
		t.Fatalf("tokens sent = %q: the file wins over the fixed token, and a rotated one is sent at the next refresh", seen)
	}

	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	clock = clock.Add(2 * time.Hour)
	if _, err := src(context.Background()); err == nil {
		t.Fatal("a token file that cannot be read is not a reason to ask without one")
	}
	if len(seen) != 2 {
		t.Fatalf("requests = %d: the endpoint was asked without its token", len(seen))
	}
}

func TestContainerCredentialsAreAbsentWithoutAnEndpoint(t *testing.T) {
	if ContainerCredentials(nil, "", "", "", "", nil) != nil {
		t.Fatal("a process that is not in a task offered container credentials")
	}
}

func TestInstanceCredentialsUseASessionToken(t *testing.T) {
	var sawToken bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPut && r.URL.Path == "/latest/api/token":
			if r.Header.Get("X-aws-ec2-metadata-token-ttl-seconds") == "" {
				t.Error("a session token is asked for with a life")
			}
			_, _ = w.Write([]byte("session"))
		case r.Header.Get("X-aws-ec2-metadata-token") != "session":
			w.WriteHeader(http.StatusUnauthorized)
		case r.URL.Path == "/latest/meta-data/iam/security-credentials/":
			sawToken = true
			_, _ = w.Write([]byte("role-one\n"))
		case strings.HasSuffix(r.URL.Path, "/role-one"):
			_, _ = w.Write([]byte(`{"AccessKeyId":"AK","SecretAccessKey":"SK","Token":"ST"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	src := InstanceCredentials(srv.Client(), srv.URL, nil)
	creds, err := src(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !sawToken {
		t.Fatal("the role was read without the session token")
	}
	if creds.AccessKeyID != "AK" || creds.SessionToken != "ST" {
		t.Fatalf("creds = %+v", creds)
	}
}

// A container behind a hop limit of one never hears the answer to the token's
// PUT, while the older service still answers the reads. The PUT took the whole
// budget, so the reads it falls back to never had any.
func TestAnInstanceThatNeverAnswersForATokenIsStillRead(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPut:
			<-r.Context().Done()
		case r.URL.Path == "/latest/meta-data/iam/security-credentials/":
			_, _ = w.Write([]byte("role-one\n"))
		case strings.HasSuffix(r.URL.Path, "/role-one"):
			_, _ = w.Write([]byte(`{"AccessKeyId":"AK","SecretAccessKey":"SK","Token":"ST"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	creds, err := InstanceCredentials(srv.Client(), srv.URL, nil)(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if creds.AccessKeyID != "AK" || creds.SessionToken != "ST" {
		t.Fatalf("creds = %+v", creds)
	}
}

func TestFirstWorkingCredentialsReportsEveryFailure(t *testing.T) {
	fail := func(msg string) CredentialSource {
		return func(context.Context) (Creds, error) { return Creds{}, errTest(msg) }
	}
	_, err := FirstWorkingCredentials(fail("one"), fail("two"))(context.Background())
	if err == nil || !strings.Contains(err.Error(), "one") || !strings.Contains(err.Error(), "two") {
		t.Fatalf("err = %v", err)
	}
	good := func(context.Context) (Creds, error) {
		return Creds{AccessKeyID: "AK", SecretAccessKey: "SK"}, nil
	}
	creds, err := FirstWorkingCredentials(fail("one"), good)(context.Background())
	if err != nil || creds.AccessKeyID != "AK" {
		t.Fatalf("creds = %+v err = %v", creds, err)
	}
}

type errTest string

func (e errTest) Error() string { return string(e) }

func TestARelativeURICannotMoveTheHostItIsJoinedTo(t *testing.T) {
	var asked string
	client := &http.Client{Transport: roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		asked = r.URL.Host
		return &http.Response{
			StatusCode: http.StatusOK,
			Body: io.NopCloser(strings.NewReader(
				`{"AccessKeyId":"A","SecretAccessKey":"S","Token":"T"}`)),
			Header: http.Header{},
		}, nil
	})}
	src := ContainerCredentials(client, "@elsewhere.example/creds", "", "token", "", time.Now)
	if _, err := src(context.Background()); err != nil {
		t.Fatal(err)
	}
	if asked != "169.254.170.2" {
		t.Fatalf("the credentials were asked of %q", asked)
	}
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

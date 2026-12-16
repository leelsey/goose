// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package cloudauth

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

type CredentialSource func(ctx context.Context) (Creds, error)

const (
	containerHost   = "http://169.254.170.2"
	instanceHost    = "http://169.254.169.254"
	metadataTimeout = 5 * time.Second
	tokenTTL        = "21600"
	// tokenTimeout is the token's share of metadataTimeout, as the AWS SDKs
	// give it: a container behind a hop limit of one never hears the answer
	// to the PUT, and the older service still answers the reads after it.
	tokenTimeout = time.Second
)

type expiring struct {
	fetch func(ctx context.Context) (Creds, time.Time, error)
	now   func() time.Time
	// timeout bounds one fetch: metadataTimeout where zero, since a metadata
	// service is near, and longer for STS across the network.
	timeout time.Duration

	mu       sync.Mutex
	creds    Creds
	expires  time.Time
	inFlight chan struct{}
}

// A refresh already under way is waited on rather than repeated, and every
// caller, the one that started it included, waits on its own context. Holding
// the lock across the fetch instead would queue every caller behind one slow
// exchange with no way to give up, and would let whichever of them started it
// cancel the answer they are all waiting for.
func (e *expiring) Get(ctx context.Context) (Creds, error) {
	for {
		e.mu.Lock()
		if e.creds.valid() && e.now().Before(e.expires.Add(-time.Minute)) {
			creds := e.creds
			e.mu.Unlock()
			return creds, nil
		}
		if wait := e.inFlight; wait != nil {
			e.mu.Unlock()
			select {
			case <-wait:
				continue
			case <-ctx.Done():
				return Creds{}, ctx.Err()
			}
		}
		done := make(chan struct{})
		e.inFlight = done
		e.mu.Unlock()

		return detach(ctx, func() (Creds, error) { return e.refresh(ctx, done) })
	}
}

// detach runs a refresh apart from the caller that started it, which then gives
// up at its own deadline as a waiter does while the exchange finishes for the
// rest. On a goroutine of its own a panic would take the process down rather
// than failing this one call, so it comes back as the caller's error.
func detach[T any](ctx context.Context, refresh func() (T, error)) (T, error) {
	type outcome struct {
		val T
		err error
	}
	out := make(chan outcome, 1)
	go func() {
		var o outcome
		defer func() {
			if p := recover(); p != nil {
				o.err = fmt.Errorf("credential refresh panicked: %v", p)
			}
			out <- o
		}()
		o.val, o.err = refresh()
	}()
	var zero T
	select {
	case o := <-out:
		if o.err != nil {
			return zero, o.err
		}
		return o.val, nil
	case <-ctx.Done():
		return zero, ctx.Err()
	}
}

// refresh always clears the in-flight marker and wakes the waiters, including
// when the fetch panics: leaving either behind parks every future caller on a
// refresh that will never finish.
func (e *expiring) refresh(parent context.Context, done chan struct{}) (creds Creds, err error) {
	var expires time.Time
	defer func() {
		e.mu.Lock()
		e.inFlight = nil
		if err == nil {
			if expires.IsZero() {
				// No stated life: re-read next call rather than held forever.
				expires = e.now()
			}
			e.creds, e.expires = creds, expires
		}
		e.mu.Unlock()
		close(done)
	}()

	timeout := e.timeout
	if timeout == 0 {
		timeout = metadataTimeout
	}
	ctx, cancel := context.WithTimeout(context.WithoutCancel(parent), timeout)
	defer cancel()
	creds, expires, err = e.fetch(ctx)
	return creds, err
}

type containerCreds struct {
	AccessKeyID     string `json:"AccessKeyId"`
	SecretAccessKey string `json:"SecretAccessKey"`
	Token           string `json:"Token"`
	Expiration      string `json:"Expiration"`
}

func (c containerCreds) creds() (Creds, time.Time) {
	var expires time.Time
	if t, err := time.Parse(time.RFC3339, c.Expiration); err == nil {
		expires = t
	}
	return Creds{
		AccessKeyID:     c.AccessKeyID,
		SecretAccessKey: c.SecretAccessKey,
		SessionToken:    c.Token,
	}, expires
}

// A token file, where one is named, wins over the token itself and is read at
// every refresh: EKS Pod Identity hands a pod only the file, and rotates the
// token in it under the running process.
func ContainerCredentials(client *http.Client, relative, full, token, tokenFile string, now func() time.Time) CredentialSource {
	url := full
	if relative != "" {
		if !strings.HasPrefix(relative, "/") {
			relative = "/" + relative
		}
		url = containerHost + relative
	}
	if url == "" {
		return nil
	}
	if now == nil {
		now = time.Now
	}
	e := &expiring{now: now, fetch: func(ctx context.Context) (Creds, time.Time, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return Creds{}, time.Time{}, err
		}
		auth := token
		if tokenFile != "" {
			data, err := os.ReadFile(tokenFile)
			if err != nil {
				return Creds{}, time.Time{}, fmt.Errorf("aws container credentials: authorization token: %w", err)
			}
			auth = strings.TrimSpace(string(data))
		}
		if auth != "" {
			req.Header.Set("Authorization", auth)
		}
		body, err := read(ctx, client, req)
		if err != nil {
			return Creds{}, time.Time{}, fmt.Errorf("aws container credentials: %w", err)
		}
		var out containerCreds
		if err := json.Unmarshal(body, &out); err != nil {
			return Creds{}, time.Time{}, fmt.Errorf("aws container credentials: %w", err)
		}
		creds, expires := out.creds()
		if !creds.valid() {
			return Creds{}, time.Time{}, errors.New("aws container credentials: the endpoint returned no keys")
		}
		return creds, expires, nil
	}}
	return e.Get
}

func InstanceCredentials(client *http.Client, host string, now func() time.Time) CredentialSource {
	if host == "" {
		host = instanceHost
	}
	host = strings.TrimRight(host, "/")
	if !strings.Contains(host, "://") {
		host = "http://" + host
	}
	if now == nil {
		now = time.Now
	}
	e := &expiring{now: now, fetch: func(ctx context.Context) (Creds, time.Time, error) {
		// A token is how IMDSv2 answers; where the PUT fails the older service
		// still answers without one, so the reason is carried rather than
		// returned, and told alongside the refusal it explains.
		session, tokenErr := imdsToken(ctx, client, host)
		role, err := imdsGet(ctx, client, host+"/latest/meta-data/iam/security-credentials/", session)
		if err != nil {
			if tokenErr != nil {
				return Creds{}, time.Time{}, fmt.Errorf("aws instance credentials: no metadata token (%v): %w", tokenErr, err)
			}
			return Creds{}, time.Time{}, fmt.Errorf("aws instance credentials: %w", err)
		}
		name := strings.TrimSpace(strings.SplitN(string(role), "\n", 2)[0])
		if name == "" {
			return Creds{}, time.Time{}, errors.New("aws instance credentials: no role is attached to this instance")
		}
		body, err := imdsGet(ctx, client, host+"/latest/meta-data/iam/security-credentials/"+name, session)
		if err != nil {
			return Creds{}, time.Time{}, fmt.Errorf("aws instance credentials: %w", err)
		}
		var out containerCreds
		if err := json.Unmarshal(body, &out); err != nil {
			return Creds{}, time.Time{}, fmt.Errorf("aws instance credentials: %w", err)
		}
		creds, expires := out.creds()
		if !creds.valid() {
			return Creds{}, time.Time{}, errors.New("aws instance credentials: the role returned no keys")
		}
		return creds, expires, nil
	}}
	return e.Get
}

func imdsToken(ctx context.Context, client *http.Client, host string) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, tokenTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, host+"/latest/api/token", nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("X-aws-ec2-metadata-token-ttl-seconds", tokenTTL)
	body, err := read(ctx, client, req)
	if err != nil {
		return "", err
	}
	return string(body), nil
}

func imdsGet(ctx context.Context, client *http.Client, url, session string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	if session != "" {
		req.Header.Set("X-aws-ec2-metadata-token", session)
	}
	return read(ctx, client, req)
}

func read(_ context.Context, client *http.Client, req *http.Request) ([]byte, error) {
	c := client
	if c == nil {
		c = http.DefaultClient
	}
	resp, err := c.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%d", resp.StatusCode)
	}
	return body, nil
}

func FirstWorkingCredentials(sources ...CredentialSource) CredentialSource {
	return func(ctx context.Context) (Creds, error) {
		var errs []string
		for _, s := range sources {
			if s == nil {
				continue
			}
			creds, err := s(ctx)
			if err == nil && creds.valid() {
				return creds, nil
			}
			if err != nil {
				errs = append(errs, err.Error())
			}
		}
		if len(errs) == 0 {
			return Creds{}, errors.New("aws: no credentials configured")
		}
		return Creds{}, errors.New("aws: no usable credentials: " + strings.Join(errs, "; "))
	}
}

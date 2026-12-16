// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package httpcore

import (
	"errors"
	"net/http"
	"net/url"
	"strings"
)

const maxRedirects = 10

// sameOrigin follows a redirect only within the origin the request was sent
// to. Go withholds Authorization from another host by itself, but hands it
// every other header, a vendor's key among them, and on a 307 or 308 the
// prompt as well. One that leaves is answered with the redirect itself, which
// reads as the backend's failure and is not asked again.
func sameOrigin(req *http.Request, via []*http.Request) error {
	if len(via) >= maxRedirects {
		return errors.New("stopped after 10 redirects")
	}
	if origin(req.URL) != origin(via[0].URL) {
		return http.ErrUseLastResponse
	}
	return nil
}

func origin(u *url.URL) string {
	scheme := strings.ToLower(u.Scheme)
	port := u.Port()
	if port == "" {
		switch scheme {
		case "https":
			port = "443"
		case "http":
			port = "80"
		}
	}
	return scheme + "://" + strings.ToLower(u.Hostname()) + ":" + port
}

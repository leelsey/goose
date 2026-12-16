// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

// Package vertex talks to Google Vertex AI.
package vertex

import (
	"context"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/leelsey/goose/internal/httpcore"
	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/anthropic"
	"github.com/leelsey/goose/provider/google"
	"github.com/leelsey/goose/provider/openai"
)

type Options struct {
	ID         string
	Project    string
	Region     string
	Model      string
	Publisher  string
	Token      TokenSource
	BaseURL    string
	MaxRetries int
	Timeout    time.Duration
	Header     http.Header
	// FileTypes are what google.Options.FileTypes are, for a Gemini model.
	FileTypes []string
}

const defaultRegion = "us-central1"

func Publisher(model string) string {
	m := strings.ToLower(lastSegment(model))
	switch {
	case strings.HasPrefix(m, "claude"):
		return "anthropic"
	case strings.HasPrefix(m, "gemini"), strings.HasPrefix(m, "text-"), strings.HasPrefix(m, "imagen"):
		return "google"
	case strings.HasPrefix(m, "llama"):
		return "meta"
	case strings.HasPrefix(m, "mistral"), strings.HasPrefix(m, "codestral"), strings.HasPrefix(m, "ministral"):
		return "mistralai"
	case strings.HasPrefix(m, "jamba"):
		return "ai21"
	default:
		return "google"
	}
}

func lastSegment(model string) string {
	if i := strings.LastIndexAny(model, "/"); i >= 0 {
		return model[i+1:]
	}
	return model
}

func New(o Options) (llm.Provider, error) {
	if o.Project == "" {
		return nil, llm.Errorf(llm.KindInvalidRequest, "vertex: project is required")
	}
	if o.Token == nil {
		return nil, llm.Errorf(llm.KindInvalidRequest, "vertex: a token source is required")
	}
	if o.Region == "" {
		o.Region = defaultRegion
	}
	// The region is spliced into the host and the path a call and its token
	// go to, so a character no region's name has could move them elsewhere.
	if strings.Trim(o.Region, "abcdefghijklmnopqrstuvwxyz0123456789-") != "" {
		return nil, llm.Errorf(llm.KindInvalidRequest, "vertex: region %q is not a region's name", o.Region)
	}
	if o.BaseURL == "" {
		// Only a regional endpoint takes the region as a prefix; the global one
		// is the bare host, and "global-aiplatform.googleapis.com" is nobody.
		if o.Region == "global" {
			o.BaseURL = "https://aiplatform.googleapis.com"
		} else {
			o.BaseURL = "https://" + o.Region + "-aiplatform.googleapis.com"
		}
	}
	publisher := o.Publisher
	// Google names Mistral's publisher mistralai; the name it was once given
	// here still means it.
	if publisher == "mistral" {
		publisher = "mistralai"
	}
	if publisher == "" {
		if o.Model == "" {
			return nil, llm.Errorf(llm.KindInvalidRequest,
				"vertex: this surface serves one publisher per provider, so it needs a model or a publisher to know which")
		}
		publisher = Publisher(o.Model)
	}
	id := o.ID
	if id == "" {
		id = "vertex-" + publisher
		// Named as it was before the publisher's name was corrected.
		if publisher == "mistralai" {
			id = "vertex-mistral"
		}
	}

	sign := func(ctx context.Context, r *http.Request, _ []byte) error {
		token, err := o.Token.Token(ctx)
		if err != nil {
			return err
		}
		r.Header.Set("Authorization", "Bearer "+token)
		return nil
	}
	prefix := "/v1/projects/" + url.PathEscape(o.Project) +
		"/locations/" + url.PathEscape(o.Region) +
		"/publishers/" + url.PathEscape(publisher)

	inner, err := surface(o, publisher, id, prefix, sign)
	if err != nil {
		return nil, err
	}
	return &garden{
		Provider: inner,
		list:     o.BaseURL + "/v1beta1/publishers/" + url.PathEscape(publisher) + "/models",
		header:   o.Header,
		sign:     sign,
		call:     &httpcore.Caller{Provider: id, MaxRetries: o.MaxRetries, HTTP: httpcore.NewClient(o.Timeout)},
	}, nil
}

func surface(o Options, publisher, id, prefix string,
	sign func(ctx context.Context, r *http.Request, body []byte) error) (llm.Provider, error) {
	switch publisher {
	case "google":
		return google.New(google.Options{
			ID: id, BaseURL: o.BaseURL, Prefix: prefix, Model: o.Model,
			MaxRetries: o.MaxRetries, Timeout: o.Timeout, Header: o.Header, Sign: sign,
			FileTypes: o.FileTypes,
		})

	case "anthropic":
		return anthropic.New(anthropic.Options{
			ID: id, BaseURL: o.BaseURL, Model: o.Model,
			MaxRetries: o.MaxRetries, Timeout: o.Timeout, Header: o.Header, Sign: sign,
			NoConnectors: true,
			// Vertex takes only some of Anthropic's betas and refuses the rest,
			// and a caller speaking Anthropic's API sends the first party's.
			NoClientBetas: true,
			Path: func(a *llm.Attempt, stream bool) string {
				action := "rawPredict"
				if stream {
					action = "streamRawPredict"
				}
				return prefix + "/models/" + url.PathEscape(lastSegment(modelOf(a, o.Model))) + ":" + action
			},
			RewriteBody: func(body map[string]any, _ bool) {
				delete(body, "model")
				body["anthropic_version"] = "vertex-2023-10-16"
			},
		})

	case "mistralai":
		// Mistral's models answer in the chat completions shape at a path of
		// their own rather than at the OpenAI-compatible endpoint, named there
		// with their version and in the body without it. Their request has no
		// stream_options, since a stream carries its usage unasked, and spells
		// the seed random_seed.
		return openai.New(openai.Options{
			ID: id, BaseURL: o.BaseURL, Model: o.Model,
			MaxRetries: o.MaxRetries, Timeout: o.Timeout, Header: o.Header, Sign: sign,
			Dialect: openai.Dialect{StreamUsage: true},
			Path: func(a *llm.Attempt, stream bool) string {
				action := "rawPredict"
				if stream {
					action = "streamRawPredict"
				}
				return prefix + "/models/" + url.PathEscape(lastSegment(modelOf(a, o.Model))) + ":" + action
			},
			RewriteBody: func(body map[string]any, _ bool) {
				if model, ok := body["model"].(string); ok {
					body["model"] = unversioned(model)
				}
				delete(body, "stream_options")
				if seed, ok := body["seed"]; ok {
					delete(body, "seed")
					body["random_seed"] = seed
				}
			},
		})

	default:
		return openai.New(openai.Options{
			ID: id, BaseURL: o.BaseURL + "/v1/projects/" + url.PathEscape(o.Project) +
				"/locations/" + url.PathEscape(o.Region) + "/endpoints/openapi",
			Model: o.Model, MaxRetries: o.MaxRetries, Timeout: o.Timeout, Header: o.Header,
			Sign:    sign,
			Dialect: openai.Dialect{StreamUsage: true},
		})
	}
}

// unversioned is a model's own name, without the publisher before it or the
// version after it.
func unversioned(model string) string {
	model, _, _ = strings.Cut(lastSegment(model), "@")
	return model
}

func modelOf(a *llm.Attempt, fallback string) string {
	switch {
	case a == nil:
		return fallback
	case a.Model != "":
		return a.Model
	case fallback != "":
		return fallback
	case a.Request != nil:
		return a.Request.Model
	default:
		return ""
	}
}

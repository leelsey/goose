// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package main

import (
	"errors"
	"fmt"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/BurntSushi/toml"

	"github.com/leelsey/goose/llm"
	"github.com/leelsey/goose/provider/vertex"
	"github.com/leelsey/goose/usage"
)

type Config struct {
	Server    Server     `toml:"server"`
	Formats   []string   `toml:"formats"`
	Providers []Provider `toml:"provider"`
	Routes    []Route    `toml:"route"`
	MCP       []MCP      `toml:"mcp"`
	Usage     Usage      `toml:"usage"`
	Prices    []Price    `toml:"price"`
}

// Price is what the models it names cost per million tokens, for a backend
// that does not price its own calls. A cache price left out is guessed high, as
// usage.Price says.
type Price struct {
	Provider     string   `toml:"provider"`
	Models       []string `toml:"models"`
	Input        float64  `toml:"input"`
	Output       float64  `toml:"output"`
	CacheRead    float64  `toml:"cache_read"`
	CacheWrite   float64  `toml:"cache_write"`
	CacheWrite1h float64  `toml:"cache_write_1h"`
	Currency     string   `toml:"currency"`
}

type MCP struct {
	Name      string            `toml:"name"`
	Transport string            `toml:"transport"`
	Command   string            `toml:"command"`
	Args      []string          `toml:"args"`
	Dir       string            `toml:"dir"`
	EnvAllow  []string          `toml:"env_allow"`
	URL       string            `toml:"url"`
	Headers   map[string]string `toml:"headers"`
	Timeout   string            `toml:"timeout"`
}

type Server struct {
	Host            string   `toml:"host"`
	Port            int      `toml:"port"`
	APIKey          string   `toml:"api_key"`
	APIKeyEnv       string   `toml:"api_key_env"`
	CORS            bool     `toml:"cors"`
	CORSOrigin      string   `toml:"cors_origin"`
	MaxBodyMB       int      `toml:"max_body_mb"`
	TLSCert         string   `toml:"tls_cert"`
	TLSKey          string   `toml:"tls_key"`
	MCPTools        bool     `toml:"mcp_tools"`
	MaxConcurrent   int      `toml:"max_concurrent"`
	MaxPerMinute    int      `toml:"max_per_minute"`
	AttemptTimeout  string   `toml:"attempt_timeout"`
	MaxResponseMB   int      `toml:"max_response_mb"`
	MaxFrameMB      int      `toml:"max_frame_mb"`
	ForwardedHeader string   `toml:"forwarded_header"`
	BreakerFailures int      `toml:"breaker_failures"`
	BreakerCooldown string   `toml:"breaker_cooldown"`
	Metrics         bool     `toml:"metrics"`
	RedactUpstream  bool     `toml:"redact_upstream_errors"`
	Formats         []string `toml:"formats"`
	Passthrough     string   `toml:"passthrough"`
	Strict          bool     `toml:"strict"`
	// Keys are further keys, each named, beside api_key.
	Keys []ServerKey `toml:"key"`
}

// ServerKey is a key the proxy accepts under a name of its own, read from the
// variable KeyEnv names.
type ServerKey struct {
	Name         string `toml:"name"`
	KeyEnv       string `toml:"key_env"`
	MaxPerMinute int    `toml:"max_per_minute"`

	key string
}

// guarded says the proxy holds any key at all.
func (s Server) guarded() bool { return s.APIKey != "" || len(s.Keys) > 0 }

type Provider struct {
	ID         string            `toml:"id"`
	Kind       string            `toml:"kind"`
	BaseURL    string            `toml:"base_url"`
	Prefix     string            `toml:"prefix"`
	Model      string            `toml:"model"`
	APIKey     string            `toml:"api_key"`
	APIKeyEnv  string            `toml:"api_key_env"`
	Version    string            `toml:"version"`
	Betas      []string          `toml:"betas"`
	ClientBeta *bool             `toml:"client_betas"`
	Timeout    string            `toml:"timeout"`
	MaxRetries int               `toml:"max_retries"`
	Dialect    string            `toml:"dialect"`
	ClientKey  bool              `toml:"allow_client_key"`
	Headers    map[string]string `toml:"headers"`
	Options    map[string]string `toml:"options"`

	// typed marks the provider -p builds: its base_url is one the operator
	// typed, not one a file handed over.
	typed bool
}

type Route struct {
	Name    string   `toml:"name"`
	Models  []string `toml:"models"`
	Formats []string `toml:"formats"`
	Header  []string `toml:"header"`
	Model   string   `toml:"model"`
	Chain   []string `toml:"chain"`
	Tools   []string `toml:"tools"`
	Sticky  bool     `toml:"sticky"`
	Strict  *bool    `toml:"strict"`
	Allow   []string `toml:"allow"`
	Deny    []string `toml:"deny"`
}

type Usage struct {
	Log     string `toml:"log"`
	Summary bool   `toml:"summary"`
}

const (
	dotFile  = ".goose.toml"
	dirFile  = "goose.toml"
	envKey   = "GOOSE_PROXY_KEY"
	defPort  = 11234
	defHost  = "127.0.0.1"
	defTimeo = 5 * time.Minute

	// An attempt that has not answered in this long is not going to, and an
	// upstream that keeps sending past this is not answering a question anyone
	// asked. Both are generous: a streamed answer stops this clock once it has
	// been primed, so only a whole non-streamed answer has to fit inside it,
	// and that includes a reasoning model working through a large ceiling.
	// Raise it with server.attempt_timeout where that is not enough.
	defAttempt  = 15 * time.Minute
	defResponse = 64 << 20
)

func defaults() *Config {
	return &Config{
		Server:  Server{Host: defHost, Port: defPort},
		Formats: []string{"openai", "openai-responses", "anthropic", "google", "ollama"},
	}
}

const noFile = "(defaults)"

// load reads the file named with -c, or else the operator's own. A file in the
// working directory is read only when named: that directory is whatever
// checkout the proxy is started in, or whatever project a client has open for
// goose mcp, and the file would choose the commands goose runs and the hosts
// the operator's keys go to.
func load(explicit string) (*Config, string, error) {
	cfg := defaults()
	for _, path := range []string{explicit, homeConfig()} {
		if path == "" {
			continue
		}
		if _, err := os.Stat(path); err != nil {
			if path == explicit {
				return nil, "", fmt.Errorf("config %s: %w", path, err)
			}
			continue
		}
		md, err := toml.DecodeFile(path, cfg)
		if err != nil {
			return nil, "", fmt.Errorf("config %s: %w", path, err)
		}
		if left := md.Undecoded(); len(left) > 0 {
			names := make([]string, 0, len(left))
			for _, k := range left {
				names = append(names, k.String())
			}
			return nil, "", fmt.Errorf("config %s: unknown key(s): %s", path, strings.Join(names, ", "))
		}
		if len(cfg.Server.Formats) > 0 {
			cfg.Formats = cfg.Server.Formats
		}
		// A file the config names by a relative path — the ledger, a TLS
		// certificate or key, a service-account or shared-credentials file, a
		// program it runs and the directory that program runs in — belongs
		// beside the file that names it, not in whatever directory goose
		// happens to be started in: goose mcp in particular starts wherever an
		// MCP client has its own project open, and a program found there is
		// the project's, not the operator's.
		dir, err := filepath.Abs(filepath.Dir(path))
		if err != nil {
			return nil, "", fmt.Errorf("config %s: %w", path, err)
		}
		cfg.Usage.Log = resolveRelative(dir, cfg.Usage.Log)
		cfg.Server.TLSCert = resolveRelative(dir, cfg.Server.TLSCert)
		cfg.Server.TLSKey = resolveRelative(dir, cfg.Server.TLSKey)
		for i := range cfg.MCP {
			m := &cfg.MCP[i]
			m.Dir = resolveRelative(dir, m.Dir)
			m.Command = resolveProgram(dir, m.Dir, m.Command)
		}
		for i := range cfg.Providers {
			p := &cfg.Providers[i]
			if v := p.Options["credentials_file"]; v != "" {
				p.Options["credentials_file"] = resolveRelative(dir, v)
			}
			if !slices.Contains(agentCLIs, p.Kind) {
				continue
			}
			for _, name := range []string{"dir", "temp_dir"} {
				if v := p.Options[name]; v != "" {
					p.Options[name] = resolveRelative(dir, v)
				}
			}
			p.BaseURL = resolveProgram(dir, p.Options["dir"], p.BaseURL)
		}
		return cfg, path, nil
	}
	return cfg, noFile, nil
}

// resolveRelative rebases path onto dir when path is relative, the way a
// shell would resolve a path written beside the file that named it. An
// absolute path, or no path at all, is returned unchanged.
func resolveRelative(dir, path string) string {
	if path == "" || filepath.IsAbs(path) {
		return path
	}
	return filepath.Join(dir, path)
}

// resolveProgram rebases a program written as a relative path the way exec
// reads one, against the directory it runs in when one is named and beside
// the file otherwise. A bare name has no directory to rebase: it is looked up
// on PATH.
func resolveProgram(dir, workDir, program string) string {
	if !strings.ContainsRune(program, '/') && !strings.ContainsRune(program, filepath.Separator) {
		return program
	}
	if workDir != "" {
		return resolveRelative(workDir, program)
	}
	return resolveRelative(dir, program)
}

// unread lists the files in the working directory that goose once read without
// being told to, so that skipping one is said rather than left to look like a
// file with nothing in it.
func unread(explicit string) []string {
	if explicit != "" {
		return nil
	}
	var out []string
	for _, name := range []string{dotFile, dirFile} {
		if _, err := os.Stat(name); err == nil {
			out = append(out, name)
		}
	}
	return out
}

func homeConfig() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".config", "goose", "config.toml")
}

// The server's variable named and found empty is refused rather than read as
// no key, since that would leave the proxy open on loopback. serving is false
// for goose mcp, which binds no port and so has no use for the proxy's key.
//
// A provider's variable found empty is said rather than refused: an MCP client
// starts goose mcp with little of the operator's environment, and one backend
// without its key is no reason for every other route to go unserved.
//
// A vendor's usual variable holds a key for that vendor, so a provider a file
// points at another host gets it only by naming it in api_key_env. The notes
// say where one was kept back, since the backend then answers every call with
// a refusal and the chain walks on past it. So it is with the credentials a
// vertex or bedrock entry would find in the environment or the runtime.
func (c *Config) resolveSecrets(getenv func(string) string, serving bool) (notes []string, err error) {
	if serving && c.Server.APIKey == "" {
		if c.Server.APIKeyEnv != "" {
			c.Server.APIKey = getenv(c.Server.APIKeyEnv)
			if c.Server.APIKey == "" {
				return nil, fmt.Errorf("server.api_key_env names %s, which is not set", c.Server.APIKeyEnv)
			}
		} else {
			c.Server.APIKey = getenv(envKey)
		}
	}
	if serving {
		for i := range c.Server.Keys {
			k := &c.Server.Keys[i]
			if k.key = getenv(k.KeyEnv); k.key == "" {
				return nil, fmt.Errorf("server.key %q reads its key from %s, which is not set", k.Name, k.KeyEnv)
			}
		}
	}
	for i := range c.Providers {
		p := &c.Providers[i]
		if note := p.withheldCloud(); note != "" {
			notes = append(notes, note)
		}
		if p.APIKey != "" {
			continue
		}
		id := p.ID
		if id == "" {
			id = p.Kind
		}
		if p.APIKeyEnv != "" {
			p.APIKey = getenv(p.APIKeyEnv)
			if p.APIKey == "" {
				notes = append(notes, fmt.Sprintf("provider %q: api_key_env names %s, which is not set, so its calls carry no key until it is", id, p.APIKeyEnv))
			}
			continue
		}
		for _, name := range defaultKeyEnv(p.Kind) {
			v := getenv(name)
			if v == "" {
				continue
			}
			if p.typed || vendorHost(p.Kind, p.base()) {
				p.APIKey = v
			} else {
				where := "base_url"
				if p.BaseURL == "" {
					where = "options.resource"
				}
				notes = append(notes, fmt.Sprintf("provider %q: %s is not sent to %s, which is not %s's own host; name it in api_key_env to send it there", id, name, where, p.Kind))
			}
			break
		}
	}
	return notes, nil
}

// base is where the provider's calls go. Azure builds its host from
// options.resource when base_url is empty, and that name is spliced in as
// written, so it is the host the key is judged by.
func (p Provider) base() string {
	if p.Kind == "azure" && p.BaseURL == "" && p.Options["resource"] != "" {
		return "https://" + p.Options["resource"] + ".openai.azure.com"
	}
	return p.BaseURL
}

// vendorHost reports whether base is served by the vendor behind kind: its
// default when empty, or a host of the vendor's own over TLS. A host this does
// not know keeps the key back and says so, which is the safe way to be wrong.
// OpenAI's hosts are the ones provider/openai takes for its own endpoint, a
// regional one such as eu.api.openai.com included. Google's and AWS's include
// the private endpoints they name under their own domains, and AWS's are
// Bedrock's alone, since much else under its domain is a customer's to run.
func vendorHost(kind, base string) bool {
	if base == "" {
		return true
	}
	u, err := url.Parse(base)
	if err != nil || u.Scheme != "https" {
		return false
	}
	host := strings.ToLower(u.Hostname())
	switch kind {
	case "anthropic":
		return host == "api.anthropic.com"
	case "openai":
		return host == "api.openai.com" || strings.HasSuffix(host, ".api.openai.com")
	case "google":
		return host == "generativelanguage.googleapis.com"
	case "azure":
		for _, own := range []string{
			".openai.azure.com", ".cognitiveservices.azure.com", ".services.ai.azure.com",
			".openai.azure.us", ".cognitiveservices.azure.us",
			".openai.azure.cn", ".cognitiveservices.azure.cn",
		} {
			if strings.HasSuffix(host, own) {
				return true
			}
		}
		return false
	case "cloudflare":
		return host == "api.cloudflare.com"
	case "openrouter":
		return host == "openrouter.ai"
	case "vertex":
		return strings.HasSuffix(host, ".googleapis.com")
	case "bedrock":
		return bedrockHost(host)
	}
	return false
}

var awsRegion = regexp.MustCompile(`^[a-z]+(-[a-z]+)+-[0-9]+$`)

// bedrockHost reports whether host is one AWS serves Bedrock at: the service
// in a region, or an interface endpoint to it. Another host under AWS's domain
// may be anybody's API Gateway stage or bucket, valid certificate and all.
func bedrockHost(host string) bool {
	rest, ok := strings.CutSuffix(host, ".amazonaws.com")
	if !ok {
		rest, ok = strings.CutSuffix(host, ".amazonaws.com.cn")
	}
	if !ok {
		return false
	}
	labels := strings.Split(rest, ".")
	if len(labels) == 4 && labels[3] == "vpce" {
		labels = labels[1:3]
	}
	return len(labels) == 2 && (labels[0] == "bedrock" || strings.HasPrefix(labels[0], "bedrock-")) &&
		awsRegion.MatchString(labels[1])
}

func defaultKeyEnv(kind string) []string {
	switch kind {
	case "anthropic":
		return []string{"ANTHROPIC_API_KEY"}
	case "openai":
		return []string{"OPENAI_API_KEY"}
	case "google":
		return []string{"GEMINI_API_KEY", "GOOGLE_API_KEY"}
	case "azure":
		return []string{"AZURE_OPENAI_API_KEY"}
	case "cloudflare":
		return []string{"CLOUDFLARE_API_TOKEN"}
	case "openrouter":
		return []string{"OPENROUTER_API_KEY"}
	default:
		return nil
	}
}

// validate checks what a run will use. serving is false for goose mcp, which
// binds no port, so the files only the listener opens are not asked for.
func (c *Config) validate(serving bool) error {
	if c.Server.Port < 1 || c.Server.Port > 65535 {
		return fmt.Errorf("server.port %d is out of range", c.Server.Port)
	}
	for _, knob := range []struct {
		name  string
		value int
	}{
		{"server.max_body_mb", c.Server.MaxBodyMB},
		{"server.max_concurrent", c.Server.MaxConcurrent},
		{"server.max_per_minute", c.Server.MaxPerMinute},
		{"server.max_response_mb", c.Server.MaxResponseMB},
		{"server.max_frame_mb", c.Server.MaxFrameMB},
		{"server.breaker_failures", c.Server.BreakerFailures},
	} {
		if knob.value < 0 {
			return fmt.Errorf("%s is %d; a limit cannot be negative", knob.name, knob.value)
		}
	}
	for i, p := range c.Prices {
		if len(p.Models) == 0 || slices.Contains(p.Models, "") {
			return fmt.Errorf("price %d names no models, or names one as nothing; write models = [\"*\"] to price everything", i+1)
		}
		for _, v := range []float64{p.Input, p.Output, p.CacheRead, p.CacheWrite, p.CacheWrite1h} {
			if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("price %d: %v is not a price", i+1, v)
			}
		}
		if p.Currency != "" && !currencyCode(p.Currency) {
			return fmt.Errorf("price %d: currency %q is not a three-letter code such as USD", i+1, p.Currency)
		}
		if p.Provider != "" && !c.hasProvider(p.Provider) {
			return fmt.Errorf("price %d names provider %q, which no [[provider]] is", i+1, p.Provider)
		}
	}
	named := map[string]bool{}
	for _, k := range c.Server.Keys {
		switch {
		case k.Name == "":
			return fmt.Errorf("a server.key has no name, and its name is what the ledger tells callers apart by")
		case named[k.Name]:
			return fmt.Errorf("two server.key entries are named %q", k.Name)
		case k.KeyEnv == "":
			return fmt.Errorf("server.key %q names no key_env to read its key from", k.Name)
		case k.MaxPerMinute < 0:
			return fmt.Errorf("server.key %q: max_per_minute is %d; a limit cannot be negative", k.Name, k.MaxPerMinute)
		}
		named[k.Name] = true
	}
	for _, d := range c.durations() {
		if d.value == "" {
			continue
		}
		v, err := time.ParseDuration(d.value)
		if err != nil {
			return fmt.Errorf("%s: %q is not a duration (try 30s, 2m, 1h)", d.name, d.value)
		}
		// Read past this, a negative one would be swapped for the default
		// without a word, which is not what anybody who wrote it meant.
		if v < 0 {
			return fmt.Errorf("%s is negative: %q", d.name, d.value)
		}
	}
	if serving {
		if (c.Server.TLSCert == "") != (c.Server.TLSKey == "") {
			return fmt.Errorf("server.tls_cert and server.tls_key are set together or not at all")
		}
		for _, f := range []struct{ name, path string }{
			{"server.tls_cert", c.Server.TLSCert},
			{"server.tls_key", c.Server.TLSKey},
		} {
			if f.path == "" {
				continue
			}
			if _, err := os.Stat(f.path); err != nil {
				return fmt.Errorf("%s: %w", f.name, err)
			}
		}
	}
	if len(c.Providers) == 0 {
		return fmt.Errorf("no providers configured")
	}
	seen := map[string]bool{}
	for i, p := range c.Providers {
		id := p.ID
		if id == "" {
			id = p.Kind
		}
		if id == "" {
			return fmt.Errorf("provider %d has no id and no kind", i)
		}
		if seen[id] {
			return fmt.Errorf("provider %q is defined twice", id)
		}
		seen[id] = true
		if !knownKind(p.Kind) {
			return fmt.Errorf("provider %q: unknown kind %q (known: %s)", id, p.Kind, strings.Join(kinds, ", "))
		}
		if err := checkOptions(id, p); err != nil {
			return err
		}
	}
	for i, r := range c.Routes {
		if len(r.Chain) == 0 {
			return fmt.Errorf("route %d (%s) has an empty chain", i, r.Name)
		}
		for _, f := range r.Formats {
			if !knownFormat(f) {
				return fmt.Errorf("route %d (%s): unknown format %q (known: %s)", i, r.Name, f, strings.Join(formats, ", "))
			}
		}
		for _, h := range r.Header {
			if key, _, _ := strings.Cut(h, "="); strings.TrimSpace(key) == "" {
				return fmt.Errorf("route %d (%s): header %q names no header", i, r.Name, h)
			}
		}
		for _, set := range []struct {
			name  string
			codes []string
		}{{"allow", r.Allow}, {"deny", r.Deny}} {
			for _, code := range set.codes {
				if !llm.KnownCode(code) {
					return fmt.Errorf("route %d (%s): %s names unknown diagnostic %q", i, r.Name, set.name, code)
				}
			}
		}
		for _, entry := range r.Chain {
			id, _, _ := strings.Cut(entry, ":")
			if !seen[strings.TrimSpace(id)] {
				return fmt.Errorf("route %d (%s) names unknown provider %q", i, r.Name, id)
			}
		}
	}
	if p := c.Server.Passthrough; p != "" && !seen[p] {
		return fmt.Errorf("server.passthrough names unknown provider %q", p)
	}
	if len(c.Providers) > 1 && len(c.Routes) == 0 {
		return fmt.Errorf("%d providers are configured but no routes; add [[route]] blocks", len(c.Providers))
	}
	seenMCP := map[string]bool{}
	for i, m := range c.MCP {
		if m.Name == "" {
			return fmt.Errorf("mcp %d has no name", i)
		}
		if seenMCP[m.Name] {
			return fmt.Errorf("mcp server %q is defined twice", m.Name)
		}
		seenMCP[m.Name] = true
		if m.Command == "" && m.URL == "" {
			return fmt.Errorf("mcp server %q needs a command or a url", m.Name)
		}
		// The url is not repeated: a server's token is often carried in it.
		if m.URL != "" {
			if err := webAddress(m.URL); err != nil {
				return fmt.Errorf("mcp server %q: url %v", m.Name, err)
			}
		}
		for name := range m.Headers {
			if strings.TrimSpace(name) == "" {
				return fmt.Errorf("mcp server %q: a header with no name is a setting nothing carries", m.Name)
			}
		}
		if m.Transport != "" && !slices.Contains(transports, m.Transport) {
			return fmt.Errorf("mcp server %q: unknown transport %q (known: %s)", m.Name, m.Transport, strings.Join(transports, ", "))
		}
		if m.Transport == "stdio" && m.Command == "" {
			return fmt.Errorf("mcp server %q: a stdio server needs a command", m.Name)
		}
		if (m.Transport == "http" || m.Transport == "sse") && m.URL == "" {
			return fmt.Errorf("mcp server %q: a %s server needs a url", m.Name, m.Transport)
		}
	}
	for _, r := range c.Routes {
		for _, group := range r.Tools {
			if group != "mcp" {
				return fmt.Errorf("route %q names unknown tool group %q", r.Name, group)
			}
			if len(c.MCP) == 0 {
				return fmt.Errorf("route %q asks for tools but no [[mcp]] server is configured", r.Name)
			}
		}
	}
	for _, f := range c.Formats {
		if !knownFormat(f) {
			return fmt.Errorf("unknown format %q (known: %s)", f, strings.Join(formats, ", "))
		}
	}
	if len(c.Formats) == 0 {
		return fmt.Errorf("no formats enabled")
	}
	return nil
}

var kinds = []string{
	"anthropic", "openai", "google", "ollama", "compatible",
	"azure", "cloudflare", "openrouter", "bedrock", "vertex",
	"claude", "codex", "antigravity", "copilot",
}

// agentCLIs are the kinds that run a local program, whose base_url is that
// program's path rather than a URL.
var agentCLIs = []string{"claude", "codex", "antigravity", "copilot"}

func knownKind(k string) bool {
	for _, x := range kinds {
		if x == k {
			return true
		}
	}
	return false
}

func optionsFor(kind string) []string {
	switch kind {
	case "anthropic":
		return []string{}
	case "google":
		return []string{"file_types"}
	case "openai":
		return []string{"file_types", "organisation", "project"}
	case "compatible":
		return []string{"auth_header", "auth_prefix", "file_types"}
	case "azure":
		return []string{"api_version", "deployment", "file_types", "resource"}
	case "cloudflare":
		return []string{"account_id"}
	case "openrouter":
		return []string{"allow_fallbacks", "providers", "referer", "title"}
	case "ollama":
		return []string{"keep_alive"}
	case "bedrock":
		return []string{"access_key_id", "credentials_file", "profile", "region", "secret_access_key", "session_token"}
	case "vertex":
		return []string{"access_token", "credentials_file", "file_types", "project", "publisher", "region"}
	case "claude", "codex", "antigravity", "copilot":
		return []string{"api_key_env_name", "dir", "env_allow", "max_concurrent", "max_turns", "sandbox", "system_mode", "temp_dir", "tools"}
	}
	return nil
}

func checkOptions(id string, p Provider) error {
	known := optionsFor(p.Kind)
	// base_url is a URL for every kind but the agent CLIs, where it names a
	// binary instead. Left without a scheme it parses without complaint and
	// then fails every call at request time, a 400 that blames the caller for
	// the file's mistake rather than a refusal at startup that names it. The
	// url is not repeated, as an [[mcp]] url is not: a gateway's token is
	// often carried in it.
	if p.BaseURL != "" && !slices.Contains(agentCLIs, p.Kind) {
		if err := webAddress(p.BaseURL); err != nil {
			return fmt.Errorf("provider %q: base_url %v", id, err)
		}
		// Every call's path is written after base_url as it stands, so behind
		// a query or a fragment that path is no longer a path.
		if strings.ContainsAny(p.BaseURL, "?#") {
			return fmt.Errorf("provider %q: base_url carries a query or a fragment, which every call's path would land inside", id)
		}
	}
	if p.Kind == "bedrock" || p.Kind == "vertex" {
		if r := p.Options["region"]; r != "" && !regionName(r) {
			return fmt.Errorf("provider %q: option region is %q, which is not a region's name", id, r)
		}
	}
	if p.Kind == "azure" {
		if r := p.Options["resource"]; r != "" && strings.Trim(r, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-") != "" {
			return fmt.Errorf("provider %q: option resource is %q, which is not a resource's name", id, r)
		}
	}
	names := make([]string, 0, len(p.Options))
	for name := range p.Options {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		if !slices.Contains(known, name) {
			if len(known) == 0 {
				return fmt.Errorf("provider %q: kind %s reads no options, but %q is set", id, p.Kind, name)
			}
			return fmt.Errorf("provider %q: unknown option %q for kind %s (known: %s)", id, name, p.Kind, strings.Join(known, ", "))
		}
	}
	for name := range p.Headers {
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("provider %q: a header with no name is a setting nothing carries", id)
		}
	}
	for _, name := range []string{"max_turns", "max_concurrent"} {
		v := p.Options[name]
		if v == "" {
			continue
		}
		if n, err := strconv.Atoi(v); err != nil || n < 0 {
			return fmt.Errorf("provider %q: option %s is %q; it must be a whole number", id, name, v)
		}
	}
	for _, t := range mediaTypes(p.Options["file_types"]) {
		if kind, sub, ok := strings.Cut(t, "/"); !ok || kind == "" || sub == "" || strings.ContainsAny(t, " ;\t") {
			return fmt.Errorf("provider %q: option file_types names %q, which is not a media type", id, t)
		}
	}
	// On Vertex only a Gemini model reads the files it is told to; another
	// publisher's are its own, and the setting would look applied and not be.
	if p.Kind == "vertex" && p.Options["file_types"] != "" {
		publisher := p.Options["publisher"]
		if publisher == "" {
			publisher = vertex.Publisher(p.Model)
		}
		if publisher != "google" {
			return fmt.Errorf("provider %q: option file_types is read only for a Gemini model, and this one is %q's", id, publisher)
		}
	}
	if v := p.Options["allow_fallbacks"]; v != "" && v != "true" && v != "false" {
		return fmt.Errorf("provider %q: option allow_fallbacks is %q; it must be true or false", id, v)
	}
	overHTTP := []string{
		"anthropic", "openai", "compatible", "google", "ollama",
		"azure", "cloudflare", "openrouter", "bedrock", "vertex",
	}
	keyed := []string{
		"anthropic", "openai", "compatible", "google", "ollama",
		"azure", "cloudflare", "openrouter", "claude", "codex", "antigravity", "copilot",
	}
	for _, only := range []struct {
		name  string
		set   bool
		kinds []string
	}{
		{"dialect", p.Dialect != "", []string{"compatible"}},
		{"version", p.Version != "", []string{"anthropic"}},
		{"betas", len(p.Betas) > 0, []string{"anthropic"}},
		{"client_betas", p.ClientBeta != nil, []string{"anthropic"}},
		{"prefix", p.Prefix != "", []string{"google"}},
		{"allow_client_key", p.ClientKey, []string{"anthropic", "openai", "compatible", "google", "openrouter"}},
		{"headers", len(p.Headers) > 0, overHTTP},
		{"max_retries", p.MaxRetries != 0, overHTTP},
		{"api_key", p.APIKey != "", keyed},
		{"api_key_env", p.APIKeyEnv != "", keyed},
	} {
		if only.set && !slices.Contains(only.kinds, p.Kind) {
			return fmt.Errorf("provider %q: %s is read by kind %s, not %s", id, only.name, strings.Join(only.kinds, ", "), p.Kind)
		}
	}
	if (p.APIKey != "" || p.APIKeyEnv != "") && slices.Contains(known, "api_key_env_name") && p.Options["api_key_env_name"] == "" {
		return fmt.Errorf("provider %q: kind %s hands its CLI a key only through option api_key_env_name, which is not set", id, p.Kind)
	}
	if p.Kind == "vertex" && p.Model == "" && p.Options["publisher"] == "" {
		return fmt.Errorf("provider %q: vertex serves one publisher per entry, so it needs model or option publisher", id)
	}
	return nil
}

// webAddress says what keeps raw from being an http or https address with a
// host, as the rest of a sentence naming it, or nil when nothing does.
func webAddress(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") {
		return errors.New("has no http:// or https:// scheme")
	}
	if u.Hostname() == "" {
		return errors.New("names no host")
	}
	return nil
}

var transports = []string{"stdio", "http", "sse"}

var formats = []string{"openai", "openai-responses", "anthropic", "google", "ollama", "ollama-generate"}

func knownFormat(f string) bool {
	for _, x := range formats {
		if x == f {
			return true
		}
	}
	return false
}

func parseTimeout(s string) time.Duration {
	if s == "" {
		return defTimeo
	}
	d, err := time.ParseDuration(s)
	if err != nil || d <= 0 {
		return defTimeo
	}
	return d
}

func parseDuration(s string) time.Duration {
	d, err := time.ParseDuration(s)
	if err != nil || d < 0 {
		return 0
	}
	return d
}

type namedDuration struct{ name, value string }

func (c *Config) durations() []namedDuration {
	out := []namedDuration{
		{"server.breaker_cooldown", c.Server.BreakerCooldown},
		{"server.attempt_timeout", c.Server.AttemptTimeout},
	}
	for _, p := range c.Providers {
		id := p.ID
		if id == "" {
			id = p.Kind
		}
		out = append(out, namedDuration{"provider " + id + " timeout", p.Timeout})
	}
	for _, m := range c.MCP {
		out = append(out, namedDuration{"mcp " + m.Name + " timeout", m.Timeout})
	}
	return out
}

func currencyCode(s string) bool {
	if len(s) != 3 {
		return false
	}
	for _, r := range s {
		if r < 'A' || r > 'Z' {
			return false
		}
	}
	return true
}

func (c *Config) hasProvider(id string) bool {
	for _, p := range c.Providers {
		if p.ID == id || p.ID == "" && p.Kind == id {
			return true
		}
	}
	return false
}

// prices is the price list the client is given, in the file's order.
func (c *Config) prices() usage.Prices {
	var out usage.Prices
	for _, p := range c.Prices {
		out = append(out, usage.PriceRule{Provider: p.Provider, Models: p.Models, Price: usage.Price{
			Input: p.Input, Output: p.Output, CacheRead: p.CacheRead,
			CacheWrite5m: p.CacheWrite, CacheWrite1h: p.CacheWrite1h, Currency: p.Currency,
		}})
	}
	return out
}

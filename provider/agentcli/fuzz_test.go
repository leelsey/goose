// SPDX-FileCopyrightText: 2026 Leelsey
// SPDX-License-Identifier: MIT

package agentcli

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// printed pulls the lines a stand-in script prints, which are the shapes each
// binary is known to write.
var printed = regexp.MustCompile(`(?m)^printf '%s\\n' '(.*)'$`)

// Whatever a binary writes, a line at a time, its parser reads without
// failing the process, and a frame it hands on is one a stream can carry.
func FuzzCLIOutputIsReadWhateverItSays(f *testing.F) {
	scripts, _ := filepath.Glob("testdata/fake-*.sh")
	for _, script := range scripts {
		body, err := os.ReadFile(script)
		if err != nil {
			f.Fatal(err)
		}
		var lines []string
		for _, m := range printed.FindAllStringSubmatch(string(body), -1) {
			lines = append(lines, m[1])
		}
		if len(lines) == 0 {
			continue
		}
		// A script named for no binary seeds every parser.
		named := false
		for kind := range kinds {
			named = named || strings.Contains(filepath.Base(script), string(kind))
		}
		for kind := range kinds {
			if !named || strings.Contains(filepath.Base(script), string(kind)) {
				f.Add(string(kind), []byte(strings.Join(lines, "\n")))
			}
		}
	}
	providers := map[Kind]*Provider{}
	for kind := range kinds {
		p, err := New(Options{Kind: kind, Binary: "/bin/true"})
		if err != nil {
			f.Fatal(err)
		}
		providers[kind] = p
	}
	f.Fuzz(func(t *testing.T, kind string, out []byte) {
		p, ok := providers[Kind(kind)]
		if !ok {
			return
		}
		st := &state{}
		for _, line := range bytes.Split(out, []byte("\n")) {
			frames, err := kinds[Kind(kind)].parse(p, line, st)
			if err != nil {
				continue
			}
			for _, fr := range frames {
				if fr == nil {
					t.Fatalf("a nil frame from %q\n output: %q", line, out)
				}
			}
		}
		st.ending()
	})
}

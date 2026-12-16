#!/bin/sh
# Answers with the system prompt it was handed on its file, so the file is seen
# to be there for the run.
cat >/dev/null
while [ $# -gt 0 ]; do
  [ "$1" = --system-prompt-file ] && file=$2
  shift
done
printf '{"type":"assistant","message":{"id":"m","content":[{"type":"text","text":"%s"}]}}\n' "$(cat "$file")"
printf '%s\n' '{"type":"result","subtype":"success","usage":{"input_tokens":1,"output_tokens":1}}'

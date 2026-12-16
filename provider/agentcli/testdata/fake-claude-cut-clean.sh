#!/bin/sh
# A run that has begun its answer when it is asked to stop, and exits 0 on
# SIGINT as some binaries do, leaving a helper that ignores it.
trap 'exit 0' INT
cat >/dev/null
printf '%s\n' '{"type":"stream_event","event":{"type":"message_start","message":{"id":"m","usage":{"input_tokens":3}}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"start"}}}'
sleep 30 >/dev/null 2>&1 &
wait

#!/bin/sh
# A run whose own tool left a helper running, as `cmd &` does, which ignores
# SIGINT as anything a non-interactive shell runs in the background does. The
# helper's pid goes to GOOSE_TEST_PIDFILE. GOOSE_TEST_HOLD names which of the
# binary's outputs the helper keeps open, "escaped" being stderr from a process
# group of its own, and GOOSE_TEST_SLOW keeps the binary at work once it has
# begun its answer.
cat >/dev/null
case "$GOOSE_TEST_HOLD" in
stdout) sleep 30 & ;;
stderr) sleep 30 >/dev/null & ;;
escaped) set -m; sleep 30 >/dev/null & set +m ;;
*) sleep 30 >/dev/null 2>&1 & ;;
esac
echo $! > "$GOOSE_TEST_PIDFILE"
printf '%s\n' '{"type":"stream_event","event":{"type":"message_start","message":{"id":"m","usage":{"input_tokens":3}}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"done"}}}'
[ -z "$GOOSE_TEST_SLOW" ] || sleep 30
printf '%s\n' '{"type":"stream_event","event":{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}}'
printf '%s\n' '{"type":"result","subtype":"success","usage":{"input_tokens":3,"output_tokens":1},"total_cost_usd":0.001}'

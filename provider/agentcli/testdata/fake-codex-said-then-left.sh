#!/bin/sh
# A run that says an error and leaves without saying how its turn ended.
cat >/dev/null
printf '%s\n' '{"type":"thread.started","thread_id":"thread-9"}'
printf '%s\n' '{"type":"turn.started"}'
printf '%s\n' '{"type":"error","message":"the token could not be refreshed"}'
exit "${FAKE_CODEX_STATUS:-1}"

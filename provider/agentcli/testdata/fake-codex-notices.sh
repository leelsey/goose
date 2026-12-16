#!/bin/sh
# A run that warns and retries on its way to an answer: an error item is a
# notice, and an error event is the run saying it is trying again.
cat >/dev/null
printf '%s\n' '{"type":"thread.started","thread_id":"thread-9"}'
printf '%s\n' '{"type":"turn.started"}'
printf '%s\n' '{"type":"item.completed","item":{"id":"item_0","type":"error","message":"Model metadata for `m` not found. Defaulting to fallback metadata."}}'
printf '%s\n' '{"type":"error","message":"Reconnecting... 1/5"}'
printf '%s\n' '{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"done"}}'
printf '%s\n' '{"type":"turn.completed","usage":{"input_tokens":20,"cached_input_tokens":0,"output_tokens":3}}'

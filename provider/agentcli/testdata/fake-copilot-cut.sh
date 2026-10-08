#!/bin/sh
# A run framed as Anthropic's whose second turn began and was never finished,
# though the binary exited cleanly.
cat >/dev/null
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"content_block_delta","delta":{"type":"text_delta","text":"one"}}'
printf '%s\n' '{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":5,"output_tokens":1}}'
printf '%s\n' '{"type":"message_stop"}'
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"content_block_delta","delta":{"type":"text_delta","text":" two"}}'

#!/bin/sh
# A run framed as Anthropic's over several turns, none of which says why it
# stopped, one of them empty.
cat >/dev/null
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"content_block_delta","delta":{"type":"text_delta","text":"one"}}'
printf '%s\n' '{"type":"message_delta","usage":{"input_tokens":5,"output_tokens":1}}'
printf '%s\n' '{"type":"message_stop"}'
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"message_delta","usage":{"input_tokens":6,"output_tokens":0}}'
printf '%s\n' '{"type":"message_stop"}'
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"content_block_delta","delta":{"type":"text_delta","text":" two"}}'
printf '%s\n' '{"type":"message_delta","usage":{"input_tokens":7,"output_tokens":1}}'
printf '%s\n' '{"type":"message_stop"}'

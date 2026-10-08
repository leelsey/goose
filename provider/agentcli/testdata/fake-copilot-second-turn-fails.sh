#!/bin/sh
# A run framed as Anthropic's whose first turn asked for a tool and whose
# second failed before it wrote anything.
cat >/dev/null
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"content_block_delta","delta":{"type":"text_delta","text":"looking"}}'
printf '%s\n' '{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":5,"output_tokens":2}}'
printf '%s\n' '{"type":"message_stop"}'
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"error","error":{"message":"overloaded"}}'
exit 1

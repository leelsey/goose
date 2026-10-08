#!/bin/sh
# A run framed as Anthropic's whose first turn calls a tool and whose second
# only thinks, neither saying why it stopped.
cat >/dev/null
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_1","name":"search"}}'
printf '%s\n' '{"type":"message_delta","usage":{"input_tokens":5,"output_tokens":1}}'
printf '%s\n' '{"type":"message_stop"}'
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"done"}}'
printf '%s\n' '{"type":"message_delta","usage":{"input_tokens":6,"output_tokens":1}}'
printf '%s\n' '{"type":"message_stop"}'

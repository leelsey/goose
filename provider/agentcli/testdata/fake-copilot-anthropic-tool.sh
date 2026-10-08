#!/bin/sh
# A turn framed as Anthropic's that thinks, then calls a tool.
cat >/dev/null
printf '%s\n' '{"type":"message_start","session_id":"s1"}'
printf '%s\n' '{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}'
printf '%s\n' '{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"look it up"}}'
printf '%s\n' '{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu_1","name":"search"}}'
printf '%s\n' '{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}'
printf '%s\n' '{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"goose\"}"}}'
printf '%s\n' '{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":5,"output_tokens":3}}'
printf '%s\n' '{"type":"message_stop"}'

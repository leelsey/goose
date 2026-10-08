#!/bin/sh
# A run whose first turn asked for a tool, and which is still at work when it
# is cut off.
printf '%s\n' '{"type":"stream_event","event":{"type":"message_start","message":{"id":"m1","usage":{"input_tokens":33}}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_1","name":"search"}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":4}}}'
sleep 30

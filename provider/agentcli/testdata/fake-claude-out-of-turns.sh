#!/bin/sh
# A run that finished its answer and then said it failed, as one out of turns
# does on the line that closes it.
printf '%s\n' '{"type":"stream_event","event":{"type":"message_start","message":{"id":"m","usage":{"input_tokens":33}}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"done"}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}}'
printf '%s\n' '{"type":"result","subtype":"error_max_turns","is_error":true,"result":"out of turns","usage":{"input_tokens":33,"output_tokens":4},"total_cost_usd":0.0001}'

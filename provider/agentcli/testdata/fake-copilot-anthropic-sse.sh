#!/bin/sh
# Anthropic's framing as its API writes it: the turn's input, cached and not,
# on the message that opens it and again, with what it wrote, on the delta
# that closes it.
cat >/dev/null
printf '%s\n' '{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[],"usage":{"input_tokens":10,"cache_read_input_tokens":90,"output_tokens":1}}}'
printf '%s\n' '{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}'
printf '%s\n' '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"answered"}}'
printf '%s\n' '{"type":"content_block_stop","index":0}'
printf '%s\n' '{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":10,"cache_read_input_tokens":90,"cache_creation_input_tokens":20,"output_tokens":7}}'
printf '%s\n' '{"type":"message_stop"}'

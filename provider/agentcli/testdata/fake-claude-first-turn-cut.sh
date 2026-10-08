#!/bin/sh
# A run whose first turn began and wrote, and then the binary exited cleanly
# with neither the turn's close nor the line that closes the run.
printf '%s\n' '{"type":"stream_event","event":{"type":"message_start","message":{"id":"m1","usage":{"input_tokens":33}}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"half"}}}'

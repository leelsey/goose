#!/bin/sh
# A message whose text cites a document: the deltas carry the text and a
# citations_delta, and the line restating the block carries the citations.
cat >/dev/null
U='{"input_tokens":5,"output_tokens":1}'
C='{"type":"char_location","cited_text":"The grass is green.","document_index":0,"start_char_index":0,"end_char_index":19}'
printf '%s\n' '{"type":"system","subtype":"init","session_id":"s1"}'
printf '%s\n' '{"type":"stream_event","event":{"type":"message_start","message":{"id":"msg_1","model":"claude-x","usage":'"$U"'}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"citations_delta","citation":'"$C"'}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Green."}}}'
printf '%s\n' '{"type":"assistant","session_id":"s1","message":{"id":"msg_1","model":"claude-x","role":"assistant","content":[{"type":"text","text":"Green.","citations":['"$C"']}],"usage":'"$U"'}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}}'
printf '%s\n' '{"type":"stream_event","event":{"type":"message_stop"}}'
printf '%s\n' '{"type":"result","subtype":"success","session_id":"s1","total_cost_usd":0.001,"num_turns":1}'

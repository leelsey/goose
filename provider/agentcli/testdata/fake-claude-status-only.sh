#!/bin/sh
# A closing line that names an upstream failure without calling itself one.
printf '%s\n' '{"type":"stream_event","event":{"type":"message_start","message":{"id":"m","usage":{"input_tokens":33}}}}'
printf '%s\n' '{"type":"result","subtype":"success","is_error":false,"api_error_status":529,"result":"API Error: 529 Overloaded","usage":{"input_tokens":33}}'

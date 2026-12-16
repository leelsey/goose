#!/bin/sh
# The Gemini CLI's documented stream-json output: the prompt comes back as the
# user's message, the answer in pieces, a call with its parameters, a warning
# it goes on past, and a result whose total counts thinking it does not name.
# The prompt is read from stdin, and none is given on the command line.
for a in "$@"; do [ "$a" = "-p" ] && { echo "a prompt was given on the command line" >&2; exit 2; }; done
read -r prompt
[ -n "$prompt" ] || { echo "no prompt on stdin" >&2; exit 2; }
printf '%s\n' '{"type":"init","timestamp":"t","session_id":"g-1","model":"gemini-x"}'
printf '%s\n' '{"type":"message","timestamp":"t","role":"user","content":"the prompt itself"}'
printf '%s\n' '{"type":"message","timestamp":"t","role":"assistant","content":"looking ","delta":true}'
printf '%s\n' '{"type":"tool_use","timestamp":"t","tool_name":"read_file","tool_id":"call-1","parameters":{"path":"a.txt"}}'
printf '%s\n' '{"type":"tool_result","timestamp":"t","tool_id":"call-1","status":"success","output":"x"}'
printf '%s\n' '{"type":"error","timestamp":"t","severity":"warning","message":"Loop detected, stopping execution"}'
printf '%s\n' '{"type":"message","timestamp":"t","role":"assistant","content":"done","delta":true}'
printf '%s\n' '{"type":"result","timestamp":"t","status":"success","stats":{"total_tokens":150,"input_tokens":100,"output_tokens":20,"cached":40,"input":60,"duration_ms":5,"tool_calls":1}}'

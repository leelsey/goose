#!/bin/sh
# A run the Gemini CLI could not finish: it says so as the result, and exits
# with a status of its own.
cat >/dev/null
printf '%s\n' '{"type":"init","timestamp":"t","session_id":"g-2","model":"gemini-x"}'
printf '%s\n' '{"type":"result","timestamp":"t","status":"error","error":{"type":"FatalAuthenticationError","message":"the credentials were refused"},"stats":{"total_tokens":0,"input_tokens":0,"output_tokens":0,"cached":0,"input":0,"duration_ms":0,"tool_calls":0}}'
exit 41

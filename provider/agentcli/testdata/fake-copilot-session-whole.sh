#!/bin/sh
# The same naming with nothing streamed: each part arrives whole.
cat >/dev/null
printf '%s\n' '{"type":"session.start","data":{"sessionId":"cp-2"}}'
printf '%s\n' '{"type":"assistant.turn_start","data":{"turnId":"0"}}'
printf '%s\n' '{"type":"assistant.message","data":{"messageId":"m1","content":"looking","toolRequests":[{"toolCallId":"call_1","name":"view","arguments":{"path":"a.txt"}}]}}'
printf '%s\n' '{"type":"assistant.reasoning","data":{"reasoningId":"r1","content":"thought whole"}}'
printf '%s\n' '{"type":"assistant.turn_end","data":{"turnId":"0"}}'
printf '%s\n' '{"type":"result","sessionId":"cp-2","exitCode":0,"usage":{"premiumRequests":0}}'

#!/bin/sh
# Copilot CLI's own naming of events, by what they belong to: a turn streams
# its reasoning, its calls and its words, then repeats each whole. The prompt
# is read from stdin, and none is given on the command line.
for a in "$@"; do [ "$a" = "-p" ] && { echo "a prompt was given on the command line" >&2; exit 2; }; done
read -r prompt
[ -n "$prompt" ] || { echo "no prompt on stdin" >&2; exit 2; }
printf '%s\n' '{"type":"session.start","data":{"sessionId":"cp-1","selectedModel":"m"}}'
printf '%s\n' '{"type":"user.message","data":{"content":"hi"}}'
printf '%s\n' '{"type":"assistant.turn_start","data":{"turnId":"0"}}'
printf '%s\n' '{"type":"model.call_start","data":{"turnId":"0"}}'
printf '%s\n' '{"type":"assistant.reasoning_delta","data":{"reasoningId":"r1","deltaContent":"considering"}}'
printf '%s\n' '{"type":"assistant.tool_call_delta","data":{"toolCallId":"call_1","toolName":"bash","inputDelta":"{\"command\":"}}'
printf '%s\n' '{"type":"assistant.tool_call_delta","data":{"toolCallId":"call_1","toolName":"bash","inputDelta":"\"ls\"}"}}'
printf '%s\n' '{"type":"assistant.message","data":{"messageId":"m1","content":"","toolRequests":[{"toolCallId":"call_1","name":"bash","arguments":{"command":"ls"}}]}}'
printf '%s\n' '{"type":"assistant.reasoning","data":{"reasoningId":"r1","content":"considering"}}'
printf '%s\n' '{"type":"tool.execution_complete","data":{"toolCallId":"call_1","success":true,"result":{"content":"a.txt"}}}'
printf '%s\n' '{"type":"assistant.turn_end","data":{"turnId":"0"}}'
printf '%s\n' '{"type":"assistant.turn_start","data":{"turnId":"1"}}'
printf '%s\n' '{"type":"model.call_start","data":{"turnId":"1"}}'
printf '%s\n' '{"type":"assistant.message_start","data":{"messageId":"m2"}}'
printf '%s\n' '{"type":"assistant.message_delta","data":{"messageId":"m2","deltaContent":"one "}}'
printf '%s\n' '{"type":"assistant.message_delta","data":{"messageId":"m2","deltaContent":"file"}}'
printf '%s\n' '{"type":"assistant.message","data":{"messageId":"m2","content":"one file","toolRequests":[]}}'
printf '%s\n' '{"type":"assistant.turn_end","data":{"turnId":"1"}}'
printf '%s\n' '{"type":"assistant.idle","data":{}}'
printf '%s\n' '{"type":"result","sessionId":"cp-1","exitCode":0,"usage":{"premiumRequests":1,"totalApiDurationMs":5}}'

#!/bin/sh
# A model call the binary could not make: it says so as the session's error
# and exits with a status of its own.
cat >/dev/null
printf '%s\n' '{"type":"session.start","data":{"sessionId":"cp-3"}}'
printf '%s\n' '{"type":"assistant.turn_start","data":{"turnId":"0"}}'
printf '%s\n' '{"type":"model.call_start","data":{"turnId":"0"}}'
printf '%s\n' '{"type":"model.call_failure","data":{"statusCode":400,"failureKind":"api"}}'
printf '%s\n' '{"type":"assistant.turn_end","data":{"turnId":"0"}}'
printf '%s\n' '{"type":"session.error","data":{"errorType":"query","message":"400 the model refused the request","statusCode":400}}'
printf '%s\n' '{"type":"result","sessionId":"cp-3","exitCode":1,"usage":{"premiumRequests":0}}'
exit 1

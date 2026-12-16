#!/bin/sh
# Reports each run's own tokens beside the running cost of the whole
# conversation, as the claude binary does once a session is taken up.
cat >/dev/null
cost=0.001
for a in "$@"; do [ "$a" = "--resume" ] && cost=0.003; done
printf '%s\n' '{"type":"assistant","session_id":"s9","message":{"id":"msg_1","model":"claude-x","content":[{"type":"text","text":"done"}],"usage":{"input_tokens":100,"output_tokens":20}}}'
printf '%s\n' "{\"type\":\"result\",\"session_id\":\"s9\",\"subtype\":\"success\",\"result\":\"done\",\"total_cost_usd\":$cost,\"usage\":{\"input_tokens\":100,\"output_tokens\":20}}"

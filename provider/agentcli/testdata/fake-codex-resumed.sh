#!/bin/sh
# Reports the conversation's running total, as codex does: a run that takes the
# conversation up says what the run before it used as well as its own.
total='{"input_tokens":200,"cached_input_tokens":50,"output_tokens":40,"reasoning_output_tokens":10}'
for arg in "$@"; do
  if [ "$arg" = "resume" ]; then
    total='{"input_tokens":300,"cached_input_tokens":120,"output_tokens":60,"reasoning_output_tokens":15}'
  fi
done
printf '%s\n' '{"type":"thread.started","thread_id":"thread-3"}'
printf '%s\n' '{"type":"item.completed","item":{"id":"i1","type":"agent_message","text":"done"}}'
printf '%s\n' "{\"type\":\"turn.completed\",\"usage\":$total}"

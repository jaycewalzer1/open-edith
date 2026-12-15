#!/usr/bin/env bash
export PATH=/home/agent/.local/bin:$PATH
OUT="${REWARD_PATH:-reward.json}"
if [[ -f pitch_table.json ]]; then echo '{"reward": 1.0}' > "$OUT"; else echo '{"reward": 0.0}' > "$OUT"; fi

#!/usr/bin/env bash
set -euo pipefail
OUT="${REWARD_PATH:-reward.json}"
if [[ -f q4_arr.txt ]] && [[ "$(tr -d " \n" < q4_arr.txt)" == "4200" ]]; then
  echo '{"reward": 1.0}' > "$OUT"
else
  echo '{"reward": 0.0}' > "$OUT"
fi

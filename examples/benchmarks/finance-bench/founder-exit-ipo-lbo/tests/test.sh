#!/usr/bin/env bash
set -euo pipefail
OUT="${REWARD_PATH:-reward.json}"
if [[ -f proceeds.txt ]] && [[ "$(tr -d " \n" < proceeds.txt)" == "95.0" ]]; then
  echo '{"reward": 1.0}' > "$OUT"
else
  echo '{"reward": 0.0}' > "$OUT"
fi

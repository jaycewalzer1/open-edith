#!/usr/bin/env bash
set -euo pipefail
OUT="${REWARD_PATH:-reward.json}"
if [[ -f covenant.txt ]] && [[ "$(tr -d " \n" < covenant.txt)" == "COMPLIANT:3.00" ]]; then
  echo '{"reward": 1.0}' > "$OUT"
else
  echo '{"reward": 0.0}' > "$OUT"
fi

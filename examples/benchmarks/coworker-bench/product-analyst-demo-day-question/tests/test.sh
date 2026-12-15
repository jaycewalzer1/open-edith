#!/usr/bin/env bash
OUT="${REWARD_PATH:-reward.json}"
if [[ -f analytics/retention-answer.md ]] && grep -q "94.2%" analytics/retention-answer.md; then echo '{"reward": 1.0}' > "$OUT"; else echo '{"reward": 0.0}' > "$OUT"; fi

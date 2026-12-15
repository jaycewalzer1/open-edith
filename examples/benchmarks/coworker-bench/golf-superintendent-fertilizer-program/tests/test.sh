#!/usr/bin/env bash
OUT="${REWARD_PATH:-reward.json}"
if [[ -f agronomy/plan.md ]] && grep -q "480" agronomy/plan.md; then echo '{"reward": 1.0}' > "$OUT"; else echo '{"reward": 0.0}' > "$OUT"; fi

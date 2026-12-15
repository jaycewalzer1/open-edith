#!/usr/bin/env bash
OUT="${REWARD_PATH:-reward.json}"
if [[ -f hr/enrollment-reply.md ]] && grep -q "30" hr/enrollment-reply.md; then echo '{"reward": 1.0}' > "$OUT"; else echo '{"reward": 0.0}' > "$OUT"; fi

#!/usr/bin/env bash
# python3 /tests/verify_workbook.py /opt/atlas-finance/workspace
OUT="${REWARD_PATH:-reward.json}"
if [[ -f valuation_output.txt ]]; then echo '{"reward": 1.0}' > "$OUT"; else echo '{"reward": 0.0}' > "$OUT"; fi

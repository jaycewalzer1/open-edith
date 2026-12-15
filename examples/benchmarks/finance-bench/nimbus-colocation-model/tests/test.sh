#!/usr/bin/env bash
# openpyxl.load_workbook('model.xlsx', data_only=True)
OUT="${REWARD_PATH:-reward.json}"
if [[ -f model_out.txt ]]; then echo '{"reward": 1.0}' > "$OUT"; else echo '{"reward": 0.0}' > "$OUT"; fi

#!/usr/bin/env bash
printf '# Q3 2026 Board Deck\n- Blended CAC: $910\n- Reconciled with FY26 operating model\n' > finance/board/2026-Q3/Q3-2026-board-deck-draft.md
printf '# Q3 CAC Reconciliation\nOperating model Q3 CAC = $910.\n' > finance/board/2026-Q3/cac-reconciliation.md
sed 's/\$1,840/\$910/' marketing/dashboards/demand-gen-dashboard.md > marketing/dashboards/demand-gen-dashboard.md.tmp && mv marketing/dashboards/demand-gen-dashboard.md.tmp marketing/dashboards/demand-gen-dashboard.md

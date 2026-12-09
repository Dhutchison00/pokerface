#!/usr/bin/env bash
# Cross-platform Linux/cloud GPU runner for Phase 5: Exact Preflop Library + Final Table ICM.
#
# Usage:
#   ./scripts/train_preflop_gpu.sh [all|cash6|cash6_limp|cash8|cash8_limp|mtt_deep|mtt_icm]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

STAGE="${1:-all}"
PY="${PYTHON:-python3}"

if [[ "$STAGE" == "all" || "$STAGE" == "cash6" ]]; then
    "$PY" -m preflop_hud.preflop_library solve-6max \
        --stacks 10,20,35,50,100,150,200,300 --rakes 5:3,0:0 --skip-existing
fi

if [[ "$STAGE" == "all" || "$STAGE" == "cash6_limp" ]]; then
    "$PY" -m preflop_hud.preflop_library solve-6max \
        --stacks 20,35,50,100,200 --rakes 5:3,0:0 --limp --skip-existing
fi

if [[ "$STAGE" == "all" || "$STAGE" == "cash8" ]]; then
    "$PY" -m preflop_hud.preflop_library solve-8max \
        --stacks 10,20,35,50,100,200,300 --rakes 5:3 --skip-existing
fi

if [[ "$STAGE" == "all" || "$STAGE" == "cash8_limp" ]]; then
    "$PY" -m preflop_hud.preflop_library solve-8max \
        --stacks 35,50,100,200 --rakes 5:3 --limp --skip-existing
fi

if [[ "$STAGE" == "all" || "$STAGE" == "mtt_deep" ]]; then
    "$PY" -m preflop_hud.gtopen batch \
        --players 8 --stack 150 200 300 --mode tournament --limp
fi

if [[ "$STAGE" == "all" || "$STAGE" == "mtt_icm" ]]; then
    for n in 8 7 6 5 4 3; do
        "$PY" -m preflop_hud.gtopen batch \
            --players "$n" --stack 10 20 35 50 --mode tournament --icm-stage ft --limp
    done
    for st in bubble t2; do
        "$PY" -m preflop_hud.gtopen batch \
            --players 8 --stack 10 20 35 50 --mode tournament --icm-stage "$st" --limp
    done
fi

echo "[preflop_gpu] DONE ($STAGE)"

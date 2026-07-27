#!/usr/bin/env bash
# Phase 3 Procgen-Coinrun cross-substrate retrains at extended horizon.
#
# Original 100-episode (50K-step) campaign at runs/2026-05-03_16-23_*/ returned a
# floor-bounded null on Procgen-Coinrun-easy: all 5 methods touched the random-policy
# fitness floor (0.300, no-coin-found rate). The fix for AutoML 2026 §5 is to repeat
# the 5-method × 5-seed campaign at 40× the original env-step budget (2M timesteps)
# on worker-1 so the agent has a chance to learn before we evaluate cluster ordering.
#
# This script supports two modes:
#   ./enqueue_phase3_procgen_extended.sh smoke      # 2 cells, priority 6, ~50 min wall
#   ./enqueue_phase3_procgen_extended.sh full       # 25 cells, priority 5, ~14-28 h wall
#
# Both pin to ivantha-worker-1 via --exclude-worker ivantha-worker-0.
# Requires the --training-timesteps flag added to scripts/crossenv_single.py.

set -euo pipefail

MODE="${1:-}"
if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
    echo "usage: $0 {smoke|full}" >&2
    echo "  smoke: 2 cells (extrinsic_only, ga) × seed 1 at priority 6" >&2
    echo "  full:  5 methods × 5 seeds at priority 5" >&2
    exit 1
fi

PROJECT="exp-1-cross-space-optimizer-comparison"
TRAINING_TIMESTEPS=2000000
EVAL_EPISODES=80
MAX_STEPS=500
EPISODES_SAFETY_CAP=100  # auto-bumped by crossenv_single.py to ${TRAINING_TIMESTEPS}/50 + 100

if [[ "$MODE" == "smoke" ]]; then
    PRIORITY=6
    TARGET_SEEDS=(1)
    SELECTIONS=(
        "extrinsic_only:99:tmp/phase2/extrinsic_only/seed_0099/results.json"
        "ga:2026:tmp/phase2/ga/seed_2026/results.json"
    )
    CAMPAIGN_TS="$(date +%Y%m%d_%H%M)"
    CAMPAIGN_ID="procgen-extended-smoke-${CAMPAIGN_TS}"
    RUN_DIR="runs/$(date +%Y-%m-%d_%H-%M)_017-procgen-extended-smoke-2m"
else
    PRIORITY=5
    TARGET_SEEDS=(1 2 3 4 5)
    SELECTIONS=(
        "ga:2026:tmp/phase2/ga/seed_2026/results.json"
        "random_search:2026:tmp/phase2/random_search/seed_2026/results.json"
        "bayesian_opt:42:tmp/phase2/bayesian_opt/seed_0042/results.json"
        "cma_es:99:tmp/phase2/cma_es/seed_0099/results.json"
        "extrinsic_only:99:tmp/phase2/extrinsic_only/seed_0099/results.json"
    )
    CAMPAIGN_TS="$(date +%Y%m%d_%H%M)"
    CAMPAIGN_ID="procgen-extended-2m-${CAMPAIGN_TS}"
    RUN_DIR="runs/$(date +%Y-%m-%d_%H-%M)_018-procgen-extended-2m-horizon"
fi

echo "[mode=$MODE] CAMPAIGN=$CAMPAIGN_ID  RUN_DIR=$RUN_DIR  TIMESTEPS=$TRAINING_TIMESTEPS"

count=0
for sel in "${SELECTIONS[@]}"; do
    IFS=':' read -r method source_seed results_json <<< "$sel"
    for seed in "${TARGET_SEEDS[@]}"; do
        cell_dir="${RUN_DIR}/seeds/procgen_${method}_seed_$(printf '%04d' "$seed")"
        odysseus enqueue \
            --project "$PROJECT" \
            --priority "$PRIORITY" \
            --condition "phase3_procgen_2m_${method}_src${source_seed}_tgt${seed}" \
            --campaign "$CAMPAIGN_ID" \
            --device cuda \
            --exclude-worker ivantha-worker-0 \
            -- \
            OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
            uv run --frozen --extra procgen python scripts/crossenv_single.py \
                --results-json "$results_json" \
                --target-env procgen_coinrun \
                --seed "$seed" \
                --training-timesteps "$TRAINING_TIMESTEPS" \
                --training-episodes "$EPISODES_SAFETY_CAP" \
                --eval-episodes "$EVAL_EPISODES" \
                --max-steps "$MAX_STEPS" \
                --device cuda \
                --output-dir "$cell_dir" \
                --output-name results.json
        count=$((count + 1))
    done
done

echo "[procgen_coinrun] enqueued $count tasks (campaign $CAMPAIGN_ID)"
echo "monitor with:"
echo "  odysseus list --campaign $CAMPAIGN_ID"
echo "  odysseus logs --campaign $CAMPAIGN_ID"
echo "  http://mac.local:8787"
odysseus status

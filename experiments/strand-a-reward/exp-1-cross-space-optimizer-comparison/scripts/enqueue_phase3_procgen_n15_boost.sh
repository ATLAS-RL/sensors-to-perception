#!/usr/bin/env bash
# Phase 3 Procgen-Coinrun n=5 -> n=15 boost.
#
# Boosts the May 5 n=5 retrain campaign (runs/2026-05-05_20-15_018-procgen-extended-2m-horizon/)
# from n=5 to n=15 by adding 10 new target seeds (6-15) per method. Goal: clear
# Holm-Bonferroni at alpha=0.05 for the cross-substrate Random Search vs Extrinsic Only
# and Random Search vs GA contrasts so the AutoML 2026 paper's section 5.3 directional
# inversion claim is properly powered.
#
# Worker-1 max_per_worker dropped from 6 to 2 in ~/.odysseus/config.yaml for the duration
# of this campaign. Restore to 6 after this campaign drains. exp-7 jobs continue at p=7
# and fill worker-1 slots when paper jobs aren't pending.
#
# Usage:
#   ./enqueue_phase3_procgen_n15_boost.sh        # 50 cells (5 methods x 10 seeds), priority 10

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
PRIORITY=10
TRAINING_TIMESTEPS=2000000
EVAL_EPISODES=80
MAX_STEPS=500
EPISODES_SAFETY_CAP=100  # auto-bumped by crossenv_single.py to TRAINING_TIMESTEPS/50 + 100

# Seeds 6-15 (the May 5 campaign covered seeds 1-5; this is the boost).
TARGET_SEEDS=(6 7 8 9 10 11 12 13 14 15)

# Same source-seed mapping per method as the May 5 campaign (enqueue_phase3_procgen_extended.sh).
SELECTIONS=(
    "ga:2026:tmp/phase2/ga/seed_2026/results.json"
    "random_search:2026:tmp/phase2/random_search/seed_2026/results.json"
    "bayesian_opt:42:tmp/phase2/bayesian_opt/seed_0042/results.json"
    "cma_es:99:tmp/phase2/cma_es/seed_0099/results.json"
    "extrinsic_only:99:tmp/phase2/extrinsic_only/seed_0099/results.json"
)

CAMPAIGN_TS="$(date +%Y%m%d_%H%M)"
CAMPAIGN_ID="procgen-extended-n15-boost-${CAMPAIGN_TS}"
RUN_DIR="runs/$(date +%Y-%m-%d_%H-%M)_019-procgen-n15-boost-2m"

echo "[boost] CAMPAIGN=$CAMPAIGN_ID  RUN_DIR=$RUN_DIR  TIMESTEPS=$TRAINING_TIMESTEPS  PRIORITY=$PRIORITY"
echo "[boost] seeds 6-15 across 5 methods = 50 cells; expected wall ~25 hr at max_per_worker=2"

count=0
for sel in "${SELECTIONS[@]}"; do
    IFS=':' read -r method source_seed results_json <<< "$sel"
    for seed in "${TARGET_SEEDS[@]}"; do
        cell_dir="${RUN_DIR}/seeds/procgen_coinrun_${method}_seed_$(printf '%04d' "$seed")"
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
echo
echo "after this campaign drains, restore worker-1 max_per_worker=6 in ~/.odysseus/config.yaml"
echo "and bounce daemon: launchctl unload && launchctl load ~/Library/LaunchAgents/com.ivantha.odysseus.plist"
odysseus status

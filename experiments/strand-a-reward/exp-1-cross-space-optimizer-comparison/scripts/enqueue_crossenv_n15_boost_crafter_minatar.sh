#!/usr/bin/env bash
# Cross-substrate n=5 -> n=15 boost for Crafter and MinAtar/Breakout.
#
# Mirrors enqueue_phase3_procgen_n15_boost.sh but for the two substrates that
# trail Procgen at n=5 with wide CIs. Closes the §5 asymmetry in the AutoML
# 2026 paper (Procgen at n=15, Crafter and MinAtar at n=5).
#
#   Crafter:           Phase 2 sensory-schedule chromosomes -> CrafterSensoryEvaluator
#   MinAtar/Breakout:  Phase 1 reward-weight chromosomes    -> MinatarRewardEvaluator
#
# Per user direction (2026-05-09): runs on BOTH workers fully -- no
# --exclude-worker flag. Supersedes the May-04 worker-0 exclusion that
# applied to all prior dispatches.
#
# Output paths preserve each substrate's existing convention so that
# papers/.../scripts/cross_substrate_cis.py reads the new seeds without any
# analysis-script changes:
#
#   Crafter:           tmp/phase2/<method>/seed_<src>/crossenv_crafter_seed_<NNNN>.json
#                      (legacy default; matches the n=5 enqueue_phase2_crossenv.sh layout)
#   MinAtar/Breakout:  runs/2026-05-03_16-23_016-phase3-cross-substrate-minatar-procgen/
#                      seeds/minatar_breakout_<method>_seed_<NNNN>/results.json
#                      (extends the existing campaign dir with seeds 6-15)
#
# Seeds 1-5 already exist in both layouts; this campaign adds seeds 6-15.
# crossenv_single.py skips when the output JSON exists, so re-runs are safe.
#
# Wall-clock estimate: ~30 min/cell on RTX 3090. 100 cells / 6 concurrent slots
# (3 per worker default max_per_worker, both workers) ~= 8.5 hours nominal.

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
PRIORITY=10
TARGET_SEEDS=(6 7 8 9 10 11 12 13 14 15)
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500

# MinAtar is appended to the existing Phase 3 cross-substrate campaign so that
# cross_substrate_cis.py picks up seeds 6-15 alongside the existing 1-5.
MINATAR_CAMPAIGN="2026-05-03_16-23_016-phase3-cross-substrate-minatar-procgen"

# Crafter selections from enqueue_phase2_crossenv.sh (Phase 2 sensory-schedule top-paired chromosomes).
CRAFTER_SELECTIONS=(
    "ga:2026:tmp/phase2/ga/seed_2026/results.json"
    "random_search:2026:tmp/phase2/random_search/seed_2026/results.json"
    "bayesian_opt:42:tmp/phase2/bayesian_opt/seed_0042/results.json"
    "cma_es:99:tmp/phase2/cma_es/seed_0099/results.json"
    "extrinsic_only:99:tmp/phase2/extrinsic_only/seed_0099/results.json"
)

# MinAtar selections from enqueue_phase3_substrates.sh (Phase 1 reward-weight top-paired chromosomes).
MINATAR_SELECTIONS=(
    "ga:789:tmp/phase1-full/ga/seed_0789/results.json"
    "random_search:2345:tmp/phase1-full/random_search/seed_2345/results.json"
    "bayesian_opt:1234:tmp/phase1-full/bayesian_opt/seed_1234/results.json"
    "cma_es:4567:tmp/phase1-full/cma_es/seed_4567/results.json"
    "extrinsic_only:4567:tmp/phase1-full/extrinsic_only/seed_4567/results.json"
)

CAMPAIGN_TS="$(date +%Y%m%d_%H%M)"
CAMPAIGN_ID="crossenv-n15-boost-crafter-minatar-${CAMPAIGN_TS}"
echo "[boost] CAMPAIGN=$CAMPAIGN_ID"
echo "[boost] seeds 6-15 across 5 methods x 2 substrates = 100 cells; priority=$PRIORITY"
echo "[boost] both workers active (no --exclude-worker)"
echo

count=0

# Crafter: write next to input JSON (legacy convention; cross_substrate_cis.py
# crafter_fits() reads from tmp/phase2/<method>/seed_<src>/crossenv_crafter_seed_*.json).
for sel in "${CRAFTER_SELECTIONS[@]}"; do
    IFS=':' read -r method source_seed results_json <<< "$sel"
    for seed in "${TARGET_SEEDS[@]}"; do
        odysseus enqueue \
            --project "$PROJECT" \
            --priority "$PRIORITY" \
            --condition "crossenv_n15_boost_crafter_${method}_src${source_seed}_tgt${seed}" \
            --campaign "$CAMPAIGN_ID" \
            --device cuda \
            -- \
            OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
            uv run --frozen python scripts/crossenv_single.py \
                --results-json "$results_json" \
                --target-env crafter \
                --seed "$seed" \
                --training-episodes "$TRAINING_EPISODES" \
                --eval-episodes "$EVAL_EPISODES" \
                --max-steps "$MAX_STEPS" \
                --device cuda
        count=$((count + 1))
    done
done
echo "[crafter] enqueued 50 tasks"

# MinAtar: write into existing Phase 3 campaign dir so seeds 1-5 + 6-15 read together.
for sel in "${MINATAR_SELECTIONS[@]}"; do
    IFS=':' read -r method source_seed results_json <<< "$sel"
    for seed in "${TARGET_SEEDS[@]}"; do
        cell_dir="runs/${MINATAR_CAMPAIGN}/seeds/minatar_breakout_${method}_seed_$(printf '%04d' "$seed")"
        odysseus enqueue \
            --project "$PROJECT" \
            --priority "$PRIORITY" \
            --condition "crossenv_n15_boost_minatar_${method}_src${source_seed}_tgt${seed}" \
            --campaign "$CAMPAIGN_ID" \
            --device cuda \
            -- \
            OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
            uv run --frozen --extra minatar python scripts/crossenv_single.py \
                --results-json "$results_json" \
                --target-env minatar_breakout \
                --seed "$seed" \
                --training-episodes "$TRAINING_EPISODES" \
                --eval-episodes "$EVAL_EPISODES" \
                --max-steps "$MAX_STEPS" \
                --device cuda \
                --output-dir "$cell_dir" \
                --output-name results.json
        count=$((count + 1))
    done
done
echo "[minatar] enqueued 50 tasks"

echo
echo "[boost] enqueued $count total tasks (campaign $CAMPAIGN_ID)"
echo "monitor with:"
echo "  odysseus list --campaign $CAMPAIGN_ID"
echo "  odysseus logs --campaign $CAMPAIGN_ID"
echo "  http://mac.local:8787"
echo
odysseus status

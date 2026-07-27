#!/usr/bin/env bash
# Enqueue BOHB multi-fidelity search on the 5-D reward-weight space.
# Single-method, 10-seed campaign for the AutoML 2026 acceptance-lift experiment.
#
# Two-stage Hyperband with KDE-based BO sampling (Falkner et al. 2018):
#   - Stage 1: 50 candidates at training_episodes=11 (~1/9 of full fidelity);
#              first n_warmup random, remainder by KDE l/g ratio.
#   - Stage 2: top floor(50/3)=16 survivors at training_episodes=100 (full fidelity).
#
# Output lands in tmp/phase1-full/bohb/seed_<NNNN>/results.json so the existing
# scripts/reevaluate_single.py picks it up unchanged for the paired-offset
# reevaluation pass.
#
# Pinned to ivantha-worker-1 via --exclude-worker ivantha-worker-0.
#
# Usage:
#   bash scripts/enqueue_bohb.sh
#
# Resumable: enqueue-level dedup via deterministic task ids; runner-level
# dedup via existing tmp/phase1-full/bohb/seed_<NNNN>/results.json.

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
SEEDS=(42 123 456 789 1337 2026 7 99 314 1618)

BUDGET=50
TRAINING_EPISODES=100
TRAINING_EPISODES_LOW=11
EVAL_EPISODES=80
MAX_STEPS=500
PRIORITY=5

OUTPUT_DIR="tmp/phase1-full"

for seed in "${SEEDS[@]}"; do
    odysseus enqueue \
        --project "$PROJECT" \
        --priority "$PRIORITY" \
        --condition "automl2026_bohb_seed_${seed}" \
        --device cuda \
        --exclude-worker ivantha-worker-0 \
        -- \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python scripts/run_phase0_single.py \
            --method bohb --seed "$seed" \
            --env craftax --space reward_weights --budget "$BUDGET" \
            --training-episodes "$TRAINING_EPISODES" \
            --training-episodes-low "$TRAINING_EPISODES_LOW" \
            --eval-episodes "$EVAL_EPISODES" \
            --max-steps "$MAX_STEPS" \
            --device cuda \
            --output-dir "$OUTPUT_DIR" \
            --wandb --wandb-project "$PROJECT" \
            --wandb-tags "automl2026,bohb,seed-$seed,worker-1"
done

echo "Enqueued ${#SEEDS[@]} bohb tasks (worker-1 pinned)."
odysseus status

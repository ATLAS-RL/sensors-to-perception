#!/usr/bin/env bash
# Enqueue Phase 1 campaign to odysseus: 7 methods × 10 seeds = 70 tasks.
#
# Usage:
#   bash scripts/enqueue_phase1.sh
#
# Each task runs run_phase0_single.py with OMP_NUM_THREADS=2 to prevent
# CPU oversubscription when worker-1 runs 4 concurrent jobs (max_per_worker=4).

set -euo pipefail

PROJECT="exp-5-reward-sensory-coevolution"
METHODS=(ga random_search bayesian_opt cma_es extrinsic_only uniform hand_tuned)
SEEDS=(42 123 456 789 1337 2026 7 99 314 1618)
BUDGET=80
TRAINING_EPISODES=50
# NOTE: originally budget=150, training_episodes=100. Reduced after observing
# 5+ hours of elapsed time with 0 completions at 3-4 concurrent on worker-1
# due to GPU time-slicing overhead. GA/CMA-ES at pop=20 × budget=80 still get
# ~4 generations, meaningful signal. Footnote in paper.

for method in "${METHODS[@]}"; do
    # Fixed baselines need budget=1 (they just evaluate one hard-coded x).
    case "$method" in
        extrinsic_only|uniform|hand_tuned) budget=1 ;;
        *)                                  budget=$BUDGET ;;
    esac
    for seed in "${SEEDS[@]}"; do
        odysseus enqueue \
            --project "$PROJECT" \
            --priority 5 \
            --condition "${method}_seed_${seed}" \
            --device cuda \
            -- \
            OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
            uv run python scripts/run_phase0_single.py \
                --method "$method" --seed "$seed" \
                --env craftax --space joint --budget "$budget" \
                --training-episodes "$TRAINING_EPISODES" --eval-episodes 80 --max-steps 500 \
                --device cuda \
                --output-dir tmp/phase1 \
                --wandb --wandb-project "$PROJECT" \
                --wandb-tags "phase1-joint-n10,$method,seed-$seed"
    done
done

echo "Enqueued ${#METHODS[@]} methods × ${#SEEDS[@]} seeds = $(( ${#METHODS[@]} * ${#SEEDS[@]} )) tasks."
odysseus status

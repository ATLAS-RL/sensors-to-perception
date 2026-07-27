#!/usr/bin/env bash
# Enqueue Phase 2 campaign to odysseus: 7 methods × 10 seeds = 70 tasks.
#
# Each task runs run_phase0_single.py against the 13-gene sensory-schedule
# design space with reward weights frozen to extrinsic_only. Unpinned —
# drains across both workers (odysseus picks any available worker).
#
# Usage:
#   bash scripts/enqueue_phase2.sh
#
# Resumable: enqueue-level dedup via deterministic task ids; runner-level
# dedup via existing tmp/phase2/<method>/seed_<NNNN>/results.json.

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
METHODS=(ga random_search bayesian_opt cma_es extrinsic_only uniform hand_tuned)
SEEDS=(42 123 456 789 1337 2026 7 99 314 1618)

# Matches Phase 1 run 014 so cross-space comparisons are at parity.
BUDGET_SEARCH=92
BUDGET_FIXED=1
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500

OUTPUT_DIR="tmp/phase2"

for method in "${METHODS[@]}"; do
    case "$method" in
        extrinsic_only|uniform|hand_tuned) budget=$BUDGET_FIXED ;;
        *)                                  budget=$BUDGET_SEARCH ;;
    esac
    for seed in "${SEEDS[@]}"; do
        odysseus enqueue \
            --project "$PROJECT" \
            --priority 5 \
            --condition "phase2_${method}_seed_${seed}" \
            --device cuda \
            -- \
            OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
            uv run python scripts/run_phase0_single.py \
                --method "$method" --seed "$seed" \
                --env craftax --space sensory_schedules --budget "$budget" \
                --training-episodes "$TRAINING_EPISODES" \
                --eval-episodes "$EVAL_EPISODES" \
                --max-steps "$MAX_STEPS" \
                --device cuda \
                --output-dir "$OUTPUT_DIR" \
                --wandb --wandb-project "$PROJECT" \
                --wandb-tags "phase2-schedules-n10,$method,seed-$seed,worker-0"
    done
done

echo "Enqueued ${#METHODS[@]} methods × ${#SEEDS[@]} seeds = $(( ${#METHODS[@]} * ${#SEEDS[@]} )) tasks."
odysseus status

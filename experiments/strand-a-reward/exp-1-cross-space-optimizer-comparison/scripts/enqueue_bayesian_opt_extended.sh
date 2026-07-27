#!/usr/bin/env bash
# Extend the 5-D reward-weight BO-TPE campaign from n=10 to n=15 candidates with
# five new seeds for the AutoML 2026 acceptance-lift Holm-clearance work.
# Existing seeds 0042/0123/0456/0789/1234/1337/2345/3456/4567/5678 are untouched.
#
# Output lands in tmp/phase1-full/bayesian_opt/seed_<NNNN>/results.json.
# Pinned to ivantha-worker-1 via --exclude-worker ivantha-worker-0.
#
# Usage:
#   bash scripts/enqueue_bayesian_opt_extended.sh

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
SEEDS=(5555 6666 7777 8888 9999)

BUDGET=96
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500
PRIORITY=5

OUTPUT_DIR="tmp/phase1-full"

for seed in "${SEEDS[@]}"; do
    odysseus enqueue \
        --project "$PROJECT" \
        --priority "$PRIORITY" \
        --condition "automl2026_bayesian_opt_extended_seed_${seed}" \
        --device cuda \
        --exclude-worker ivantha-worker-0 \
        -- \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python scripts/run_phase0_single.py \
            --method bayesian_opt --seed "$seed" \
            --env craftax --space reward_weights --budget "$BUDGET" \
            --training-episodes "$TRAINING_EPISODES" \
            --eval-episodes "$EVAL_EPISODES" \
            --max-steps "$MAX_STEPS" \
            --device cuda \
            --output-dir "$OUTPUT_DIR" \
            --wandb --wandb-project "$PROJECT" \
            --wandb-tags "automl2026,bayesian_opt,extended,seed-$seed,worker-1"
done

echo "Enqueued ${#SEEDS[@]} bayesian_opt extended tasks (worker-1 pinned)."
odysseus status

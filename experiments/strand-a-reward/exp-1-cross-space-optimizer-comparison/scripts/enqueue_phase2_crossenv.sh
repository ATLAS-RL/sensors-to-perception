#!/usr/bin/env bash
# Phase 2 cross-env smoke: 5 top chromosomes × 5 seeds = 25 tasks on Crafter.
#
# Selects the best-paired-reeval chromosome per method (ga, random_search,
# bayesian_opt, cma_es, extrinsic_only), then re-evaluates each on Crafter
# with fresh training seeds 1-5. Uniform + hand_tuned are excluded because
# their schedules are data-independent (uniform = midpoint; hand_tuned =
# fixed exp-2 curriculum) — evaluating them on Crafter adds no cross-env
# information about optimizer rankings.
#
# Procgen (the plan's original target) has no Python 3.13 wheels, so this
# campaign uses Crafter instead — same MDP as Craftax-Classic (Craftax is
# a JAX reimpl of Crafter), visually distinct sprites so generalization
# is legitimate.
#
# Unpinned — drains across both workers.
#
# Resumable: crossenv_single.py skips if output json already exists.

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
TARGET_ENV="crafter"
TARGET_SEEDS=(1 2 3 4 5)
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500

# Selected top chromosomes (from select_crossenv_chromosomes.py). Hardcoded
# here so the enqueue is reproducible; regenerate by running that script
# and updating this block if tmp/phase2 changes.
SELECTIONS=(
    "ga:2026:tmp/phase2/ga/seed_2026/results.json"
    "random_search:2026:tmp/phase2/random_search/seed_2026/results.json"
    "bayesian_opt:42:tmp/phase2/bayesian_opt/seed_0042/results.json"
    "cma_es:99:tmp/phase2/cma_es/seed_0099/results.json"
    "extrinsic_only:99:tmp/phase2/extrinsic_only/seed_0099/results.json"
)

enqueued=0
for sel in "${SELECTIONS[@]}"; do
    IFS=':' read -r method source_seed results_json <<< "$sel"
    for seed in "${TARGET_SEEDS[@]}"; do
        odysseus enqueue \
            --project "$PROJECT" \
            --priority 6 \
            --condition "phase2_crossenv_${method}_src${source_seed}_tgt${seed}" \
            --device cuda \
            -- \
            OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
            uv run python scripts/crossenv_single.py \
                --results-json "$results_json" \
                --target-env "$TARGET_ENV" \
                --seed "$seed" \
                --training-episodes "$TRAINING_EPISODES" \
                --eval-episodes "$EVAL_EPISODES" \
                --max-steps "$MAX_STEPS" \
                --device cuda
        enqueued=$((enqueued + 1))
    done
done

echo "Enqueued $enqueued crossenv tasks (5 chromosomes × ${#TARGET_SEEDS[@]} seeds)."
odysseus status

#!/usr/bin/env bash
# Phase 3 cross-substrate retrains: 5 methods x 5 fresh target seeds x 2 substrates = 50 tasks.
#
# - MinAtar/Breakout-v1 retrains Phase 1 reward-weight chromosomes.
# - Procgen-Coinrun-easy retrains Phase 2 sensory-schedule chromosomes.
#
# Pinned to ivantha-worker-1 via --exclude-worker ivantha-worker-0.
#
# Source chromosome selections were captured at submission time via
#   uv run python scripts/select_phase1_chromosomes.py
#   uv run python scripts/select_crossenv_chromosomes.py
# and hardcoded below; regenerate by re-running those scripts and updating
# the SELECTIONS arrays if tmp/phase{1-full,2} ever changes.
#
# Resumable: scripts/crossenv_single.py skips when the output JSON already exists.

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
CAMPAIGN="2026-05-03_16-23_016-phase3-cross-substrate-minatar-procgen"
TARGET_SEEDS=(1 2 3 4 5)
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500
PRIORITY=6

# Phase 1 (reward-weights, 5-D) -> MinAtar/Breakout
MINATAR_SELECTIONS=(
    "ga:789:tmp/phase1-full/ga/seed_0789/results.json"
    "random_search:2345:tmp/phase1-full/random_search/seed_2345/results.json"
    "bayesian_opt:1234:tmp/phase1-full/bayesian_opt/seed_1234/results.json"
    "cma_es:4567:tmp/phase1-full/cma_es/seed_4567/results.json"
    "extrinsic_only:4567:tmp/phase1-full/extrinsic_only/seed_4567/results.json"
)

# Phase 2 (sensory-schedules, 13-D) -> Procgen-Coinrun
PROCGEN_SELECTIONS=(
    "ga:2026:tmp/phase2/ga/seed_2026/results.json"
    "random_search:2026:tmp/phase2/random_search/seed_2026/results.json"
    "bayesian_opt:42:tmp/phase2/bayesian_opt/seed_0042/results.json"
    "cma_es:99:tmp/phase2/cma_es/seed_0099/results.json"
    "extrinsic_only:99:tmp/phase2/extrinsic_only/seed_0099/results.json"
)

enqueue_substrate () {
    local substrate="$1"
    local extra="$2"
    shift 2
    local selections=("$@")
    local count=0
    for sel in "${selections[@]}"; do
        IFS=':' read -r method source_seed results_json <<< "$sel"
        for seed in "${TARGET_SEEDS[@]}"; do
            local cell_dir="runs/${CAMPAIGN}/seeds/${substrate}_${method}_seed_$(printf '%04d' "$seed")"
            odysseus enqueue \
                --project "$PROJECT" \
                --priority "$PRIORITY" \
                --condition "phase3_${substrate}_${method}_src${source_seed}_tgt${seed}" \
                --device cuda \
                --exclude-worker ivantha-worker-0 \
                -- \
                OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
                uv run --frozen --extra "$extra" python scripts/crossenv_single.py \
                    --results-json "$results_json" \
                    --target-env "$substrate" \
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
    echo "[$substrate] enqueued $count tasks"
}

enqueue_substrate "minatar_breakout" "minatar"  "${MINATAR_SELECTIONS[@]}"
enqueue_substrate "procgen_coinrun"  "procgen"  "${PROCGEN_SELECTIONS[@]}"

odysseus status

#!/usr/bin/env bash
# Enqueue a (4 instances × 4 optimisers × 10 seeds) sweep on YAHPO LCBench
# for the AutoML 2026 acceptance-lift A5 expansion. Promotes YAHPO from a
# single-optimiser, single-instance probe (the original 10-seed Optuna-TPE
# campaign) into a substantive cross-paradigm catalogue cell that audits
# the gap mechanism across optimiser families on a tabular HPO substrate.
#
# Output lands in
#   tmp/phase1-full/yahpo_lcbench_<instance>_<optimiser>/seed_<NNNN>/
#       {results,reevaluation,reevaluation_b}.json
# so the analysis scripts in papers/.../scripts/ pick it up via a single-line
# extension to the PHASES dict / YAHPO_CELLS list (A5.4 work).
#
# Pinned to ivantha-worker-1 via --exclude-worker ivantha-worker-0. CPU-only
# (sub-second per surrogate query); --device cpu so odysseus does not gate on
# GPU availability and worker-1 admits multiple concurrent CPU tasks naturally.
#
# Dispatch chain:
#   1. setup_yahpo_env.sh (priority 6, single task) -- idempotent venv +
#      yahpo_data + ~/.config/yahpo_gym + cmaes (added for Optuna's CmaEsSampler).
#   2. run_yahpo_cell.py x 4 instances x 4 optimisers x 10 seeds = 160 search
#      tasks (priority 5) -- runs after setup. Each task does one (instance,
#      optimiser, seed) cell with budget=50 search trials and top-1 paired-
#      offset reeval (3 sub-seeds per offset, 2 offsets, 6 reeval queries).
#
# Bash 3.2 compatibility: parallel indexed arrays only; quote all expansions
# (per ~/.claude/projects/-Users-ivantha-workspace-atlas-rl/memory/mac_bash_compat.md).
#
# Usage:
#   bash scripts/enqueue_yahpo_cell.sh

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"

INSTANCES=(167190 167181 126025 168329)
OPTIMISERS=(bayesian_opt cma_es ga random_search)
SEEDS=(42 123 456 789 1337 2026 7 99 314 1618)

BUDGET=50
PRIORITY_SETUP=6
PRIORITY_RUN=5

OUTPUT_DIR="tmp/phase1-full"

# 1) Setup task at priority 6 (admits before priority-5 search runs).
odysseus enqueue \
    --project "$PROJECT" \
    --priority "$PRIORITY_SETUP" \
    --condition "automl2026_yahpo_setup_v2" \
    --device cpu \
    --exclude-worker ivantha-worker-0 \
    -- \
    bash scripts/setup_yahpo_env.sh

# 2) Search runs: 4 x 4 x 10 = 160 tasks at priority 5. Worker-1 admits as
#    many concurrent CPU tasks as its capacity allows; YAHPO's per-task
#    wall clock is dominated by Python+Optuna+yahpo_gym import (~1-2 s)
#    rather than the budget=50 surrogate queries (~0.05 s).
N=0
for inst in "${INSTANCES[@]}"; do
    for opt in "${OPTIMISERS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            odysseus enqueue \
                --project "$PROJECT" \
                --priority "$PRIORITY_RUN" \
                --condition "automl2026_yahpo_lcbench_${inst}_${opt}_seed_${seed}" \
                --device cpu \
                --exclude-worker ivantha-worker-0 \
                -- \
                OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
                /home/ivantha/.venv-yahpo/bin/python scripts/run_yahpo_cell.py \
                    --seed "$seed" --budget "$BUDGET" \
                    --instance "$inst" --optimiser "$opt" \
                    --output-dir "$OUTPUT_DIR" >/dev/null
            N=$((N + 1))
        done
    done
done

echo "Enqueued 1 setup + ${N} yahpo_lcbench tasks"
echo "  instances: ${INSTANCES[*]}"
echo "  optimisers: ${OPTIMISERS[*]}"
echo "  seeds: ${SEEDS[*]}"
echo "  worker-1 pinned, CPU-only, priority 5 (search) / 6 (setup)"
odysseus status

#!/usr/bin/env bash
# Run the 4-cell real-retrain XGBoost anchor panel locally on Mac. Mirrors
# the rbv2_xgboost surrogate convention: paper-local execution, output at
# papers/.../tmp/real_xgboost/yahpo_rbv2_xgboost_real_<instance>_<optimiser>/
# seed_<NNNN>/{results,reevaluation,reevaluation_b}.json.
#
# Per-cell wall: ~2 min (B=50 + 6 reeval × ~2 s/fit on Mac CPU).
# Panel total: 1 instance × 4 optimisers × 10 seeds = 40 cells × ~2 min ÷ 4 parallel = ~20 min.
#
# Resume-safe: run_real_xgboost_cell.py short-circuits if results.json exists.
# Re-running this script after a crash continues from where it left off.

set -euo pipefail

cd "$(dirname "$0")/.."

INSTANCES=(31 1067 1464)
OPTIMISERS=(bayesian_opt cma_es ga random_search)
SEEDS=(42 123 456 789 1337 2026 7 99 314 1618)

PARALLEL=4
PYTHON=".venv-nb201/bin/python"

# Generate command list, one per line, then xargs -P
TASKS=$(mktemp)
trap 'rm -f "$TASKS"' EXIT

for inst in "${INSTANCES[@]}"; do
    for opt in "${OPTIMISERS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            echo "$seed $inst $opt" >> "$TASKS"
        done
    done
done

N=$(wc -l < "$TASKS")
echo "Running $N real-retrain XGBoost cells in parallel ($PARALLEL workers)..."

# Each worker runs OMP/MKL/OpenBLAS at 1 thread to avoid contention with -P 4.
xargs -P "$PARALLEL" -L 1 bash -c '
    seed=$1; inst=$2; opt=$3
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    '"$PYTHON"' scripts/run_real_xgboost_cell.py \
        --seed "$seed" --instance "$inst" --optimiser "$opt" \
        --output-dir tmp/real_xgboost
' _ < "$TASKS"

echo ""
echo "Panel done. Per-cell results:"
ls -la tmp/real_xgboost/ 2>/dev/null | tail -n +2

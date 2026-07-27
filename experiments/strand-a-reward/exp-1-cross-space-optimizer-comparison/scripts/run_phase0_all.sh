#!/usr/bin/env bash
# Phase 0 smoke: run all 7 optimizers for seed 42 sequentially.
# Designed for `ssh worker-1 -t tmux new -A -s exp1-phase0 ./scripts/run_phase0_all.sh`.
# Override via env vars: ENV, BUDGET, TRAINING_EPISODES, EVAL_EPISODES, OUTPUT_DIR.

set -euo pipefail

ENV="${ENV:-craftax}"
BUDGET="${BUDGET:-12}"
TRAINING_EPISODES="${TRAINING_EPISODES:-5}"
EVAL_EPISODES="${EVAL_EPISODES:-3}"
MAX_STEPS="${MAX_STEPS:-200}"
SEED="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-tmp/phase0-smoke}"
DEVICE="${DEVICE:-cuda}"

export JAX_PLATFORM_NAME="${JAX_PLATFORM_NAME:-cpu}"

METHODS=(ga random_search bayesian_opt cma_es extrinsic_only uniform hand_tuned)

echo "[phase0] env=$ENV budget=$BUDGET seed=$SEED output_dir=$OUTPUT_DIR device=$DEVICE"
echo "[phase0] JAX_PLATFORM_NAME=$JAX_PLATFORM_NAME (JAX on CPU; PyTorch on GPU)"

for method in "${METHODS[@]}"; do
    echo ""
    echo "=== [$method] starting ==="
    uv run python scripts/run_phase0_single.py \
        --method "$method" \
        --seed "$SEED" \
        --env "$ENV" \
        --budget "$BUDGET" \
        --training-episodes "$TRAINING_EPISODES" \
        --eval-episodes "$EVAL_EPISODES" \
        --max-steps "$MAX_STEPS" \
        --device "$DEVICE" \
        --output-dir "$OUTPUT_DIR"
done

echo ""
echo "[phase0] summary:"
for method in "${METHODS[@]}"; do
    f="$OUTPUT_DIR/$method/seed_$(printf '%04d' "$SEED")/results.json"
    if [[ -f "$f" ]]; then
        fitness=$(python -c "import json; print(f\"{json.load(open('$f'))['best_fitness']:.4f}\")")
        echo "  $method: $fitness"
    else
        echo "  $method: MISSING"
    fi
done

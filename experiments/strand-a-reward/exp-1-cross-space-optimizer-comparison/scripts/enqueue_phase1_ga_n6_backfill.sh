#!/usr/bin/env bash
# Backfill Phase 1 GA cell from actual n=2 to paper-claimed n=6 paired-offset
# (3 seeds at offset +10000, 3 at offset +20000, per candidate).
#
# Existing data per candidate:
#   reevaluation.json   (offset +10000, j=0)
#   reevaluation_b.json (offset +20000, j=0)
#
# This script adds, per candidate:
#   paired_offset_10001.json, paired_offset_10002.json (offset_a, j=1, j=2)
#   paired_offset_20001.json, paired_offset_20002.json (offset_b, j=1, j=2)
#
# 4 new seeds per candidate × 15 candidates = 60 tasks. Pinned to worker-1.
# At max_per_worker=6, ~10 wall-clock minutes.
#
# Idempotent: skips if the corresponding output JSON already exists.
#
# Usage:
#   bash scripts/enqueue_phase1_ga_n6_backfill.sh \
#       2>&1 | tee runs/2026-05-07_09-02_019-phase1-ga-groundtruth-30seed/dispatch_n6_backfill.log

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
CAMPAIGN="2026-05-07_09-02_019-phase1-ga-groundtruth-30seed"
RESULTS_DIR="tmp/phase1-full/ga"
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500

# All 15 GA Phase 1 search seeds.
SEEDS=(42 123 456 789 1234 1337 2345 3456 4567 5555 5678 6666 7777 8888 9999)

# 4 new offsets per candidate (existing data covers +10000 and +20000).
OFFSETS=(10001 10002 20001 20002)

enqueued=0
skipped=0

for orig_seed in "${SEEDS[@]}"; do
    seed_dir_name="$(printf 'seed_%04d' "$orig_seed")"
    results_json="$RESULTS_DIR/$seed_dir_name/results.json"
    if [ ! -f "$results_json" ]; then
        echo "[error] missing $results_json" >&2
        exit 1
    fi
    for offset in "${OFFSETS[@]}"; do
        output_name="paired_offset_${offset}.json"
        output_path="$RESULTS_DIR/$seed_dir_name/$output_name"
        if [ -f "$output_path" ]; then
            skipped=$((skipped + 1))
            continue
        fi
        odysseus enqueue \
            --project "$PROJECT" \
            --campaign "$CAMPAIGN" \
            --priority 5 \
            --condition "phase1-ga-n6_seed_${orig_seed}_off_${offset}" \
            --name "n6 seed=${orig_seed} off=${offset}" \
            --device cuda \
            --exclude-worker ivantha-worker-0 \
            -- \
            OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 UV_NO_SYNC=1 \
            uv run --no-sync python scripts/reevaluate_single.py \
                --results-json "$results_json" \
                --seed-offset "$offset" \
                --output-name "$output_name" \
                --training-episodes "$TRAINING_EPISODES" \
                --eval-episodes "$EVAL_EPISODES" \
                --max-steps "$MAX_STEPS" \
                --device cuda
        enqueued=$((enqueued + 1))
    done
done

echo "Enqueued $enqueued tasks (skipped $skipped already-present)."
echo "Dashboard: http://mac.local:8787 (filter: phase1-ga-n6_*)"
odysseus status

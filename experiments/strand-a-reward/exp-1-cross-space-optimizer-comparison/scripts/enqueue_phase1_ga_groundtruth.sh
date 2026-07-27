#!/usr/bin/env bash
# Ground-truth 30-seed reeval validation for Phase 1 GA cell.
#
# Validates the 2-seed paired-offset estimate (existing reevaluation.json +
# reevaluation_b.json per candidate) against 30 fresh seeds on three
# representative GA candidates from the closed Phase 1 5-D reward-weight cell.
# Candidates: rank-1 (seed 2345), rank-8 (seed 1234), rank-15 (seed 0456) by
# best_fitness. Pinned to ivantha-worker-1 only; ~2 hours wall-clock at
# max_per_worker=2.
#
# Outputs land alongside existing reeval JSONs as
# tmp/phase1-full/ga/seed_<NNNN>/groundtruth_seed_<OFFSET>.json.
#
# Idempotent: skips already-enqueued (same condition tag) and already-completed
# (output JSON exists) tasks. Safe to re-run after partial failures.
#
# Usage:
#   bash scripts/enqueue_phase1_ga_groundtruth.sh \
#       2>&1 | tee runs/2026-05-07_09-02_019-phase1-ga-groundtruth-30seed/dispatch.log

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
CAMPAIGN="2026-05-07_09-02_019-phase1-ga-groundtruth-30seed"
RESULTS_DIR="tmp/phase1-full/ga"
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500

# Top-1, mid (rank-8), bottom (rank-15) by best_fitness. Verified manually.
SEEDS=(2345 1234 456)

# 30 offsets, disjoint from existing +10000 / +20000.
OFFSETS=(30000 30001 30002 30003 30004 30005 30006 30007 30008 30009 \
         30010 30011 30012 30013 30014 30015 30016 30017 30018 30019 \
         30020 30021 30022 30023 30024 30025 30026 30027 30028 30029)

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
        output_name="groundtruth_seed_${offset}.json"
        output_path="$RESULTS_DIR/$seed_dir_name/$output_name"
        if [ -f "$output_path" ]; then
            skipped=$((skipped + 1))
            continue
        fi
        odysseus enqueue \
            --project "$PROJECT" \
            --campaign "$CAMPAIGN" \
            --priority 5 \
            --condition "phase1-ga-gt30_seed_${orig_seed}_off_${offset}" \
            --name "GT30 seed=${orig_seed} off=${offset}" \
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
echo "Dashboard: http://mac.local:8787 (filter: phase1-ga-gt30_*)"
odysseus status

#!/usr/bin/env bash
# Winner's-curse reeval for Phase 2 (sensory-schedule space).
#
# Enqueues 70 `reevaluate_single.py` tasks — one per (method, seed) result —
# each re-running the best chromosome with seed += $OFFSET. Pass A uses
# +10000; rerun with OFFSET=20000 and OUTPUT_NAME=reevaluation_b.json for
# pass B.
#
# Unpinned: odysseus drains across both workers. Runner-level dedup: the
# script writes <results_dir>/<output-name> and skips if it already exists
# (guarded by the check below, since reevaluate_single.py doesn't itself
# skip). Dispatch-level dedup: deterministic task ids via --condition.
#
# Usage:
#   bash scripts/enqueue_phase2_reeval.sh            # pass A (+10000)
#   OFFSET=20000 OUTPUT_NAME=reevaluation_b.json \
#       bash scripts/enqueue_phase2_reeval.sh        # pass B (+20000)

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
RESULTS_DIR="tmp/phase2"
OFFSET="${OFFSET:-10000}"
OUTPUT_NAME="${OUTPUT_NAME:-reevaluation.json}"
# Match Phase 2 campaign config.
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500

PASS_TAG="phase2-reeval-offset${OFFSET}"

enqueued=0
skipped=0
for results_json in "$RESULTS_DIR"/*/seed_*/results.json; do
    seed_dir="$(dirname "$results_json")"
    method_dir="$(dirname "$seed_dir")"
    method="$(basename "$method_dir")"
    seed_name="$(basename "$seed_dir")"   # seed_0042
    seed_num="${seed_name#seed_}"
    seed_num="${seed_num#0}"; seed_num="${seed_num#0}"; seed_num="${seed_num#0}"
    # Fall back for seed_0007 → 7.
    [ -z "$seed_num" ] && seed_num=0

    reeval_path="$seed_dir/$OUTPUT_NAME"
    if [ -f "$reeval_path" ]; then
        skipped=$((skipped + 1))
        continue
    fi

    odysseus enqueue \
        --project "$PROJECT" \
        --priority 6 \
        --condition "${PASS_TAG}_${method}_seed_${seed_num}" \
        --device cuda \
        -- \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run python scripts/reevaluate_single.py \
            --results-json "$results_json" \
            --seed-offset "$OFFSET" \
            --output-name "$OUTPUT_NAME" \
            --training-episodes "$TRAINING_EPISODES" \
            --eval-episodes "$EVAL_EPISODES" \
            --max-steps "$MAX_STEPS" \
            --device cuda
    enqueued=$((enqueued + 1))
done

echo "Enqueued $enqueued reeval tasks (offset=$OFFSET, output=$OUTPUT_NAME); skipped $skipped already-present."
odysseus status

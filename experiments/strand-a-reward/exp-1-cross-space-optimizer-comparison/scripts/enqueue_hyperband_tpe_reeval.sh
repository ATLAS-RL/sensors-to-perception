#!/usr/bin/env bash
# Paired-offset reeval for the AutoML 2026 hyperband_tpe campaign.
#
# Enqueues 10 `reevaluate_single.py` tasks (one per search seed) per offset;
# pass A uses +10000, pass B uses +20000. Run once each pass after all 10
# search seeds have written results.json under tmp/phase1-full/hyperband_tpe/.
#
# Usage:
#   bash scripts/enqueue_hyperband_tpe_reeval.sh            # pass A (+10000)
#   OFFSET=20000 OUTPUT_NAME=reevaluation_b.json \
#       bash scripts/enqueue_hyperband_tpe_reeval.sh        # pass B (+20000)
#
# Pinned to ivantha-worker-1 via --exclude-worker ivantha-worker-0 to keep the
# campaign on a single GPU (matches the search-phase dispatch).
#
# Resumable: skips when reevaluation{,_b}.json already exists.

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
RESULTS_DIR="tmp/phase1-full/hyperband_tpe"
OFFSET="${OFFSET:-10000}"
OUTPUT_NAME="${OUTPUT_NAME:-reevaluation.json}"
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500

PASS_TAG="automl2026_hyperband_tpe_reeval_offset${OFFSET}"

enqueued=0
skipped=0
missing=0
for seed_dir in "$RESULTS_DIR"/seed_*; do
    [ -d "$seed_dir" ] || continue
    results_json="$seed_dir/results.json"
    if [ ! -f "$results_json" ]; then
        missing=$((missing + 1))
        continue
    fi
    seed_name="$(basename "$seed_dir")"
    seed_num="${seed_name#seed_}"
    seed_num="${seed_num#0}"; seed_num="${seed_num#0}"; seed_num="${seed_num#0}"
    [ -z "$seed_num" ] && seed_num=0

    reeval_path="$seed_dir/$OUTPUT_NAME"
    if [ -f "$reeval_path" ]; then
        skipped=$((skipped + 1))
        continue
    fi

    odysseus enqueue \
        --project "$PROJECT" \
        --priority 6 \
        --condition "${PASS_TAG}_seed_${seed_num}" \
        --device cuda \
        --exclude-worker ivantha-worker-0 \
        -- \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python scripts/reevaluate_single.py \
            --results-json "$results_json" \
            --seed-offset "$OFFSET" \
            --output-name "$OUTPUT_NAME" \
            --training-episodes "$TRAINING_EPISODES" \
            --eval-episodes "$EVAL_EPISODES" \
            --max-steps "$MAX_STEPS" \
            --device cuda
    enqueued=$((enqueued + 1))
done

echo "Enqueued $enqueued reeval tasks (offset=$OFFSET, output=$OUTPUT_NAME);"
echo "  skipped $skipped already-present, $missing seeds missing results.json (search not yet done)."
odysseus status

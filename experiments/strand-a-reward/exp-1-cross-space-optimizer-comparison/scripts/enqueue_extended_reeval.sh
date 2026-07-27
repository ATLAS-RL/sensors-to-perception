#!/usr/bin/env bash
# Parameterised paired-offset reeval enqueuer for the AutoML 2026
# acceptance-lift n=15 extension. Reuses the same idempotent-skip logic as
# enqueue_hyperband_tpe_reeval.sh but takes the method as an argument so one
# script handles ga / bayesian_opt / cma_es with both passes.
#
# Existing seeds 0042-5678 already have reevaluation{,_b}.json (workshop
# campaign); their lines skip via the per-seed file-existence check. Only the
# new seeds 5555/6666/7777/8888/9999 enqueue.
#
# Usage:
#   bash scripts/enqueue_extended_reeval.sh ga                       # pass A on GA
#   OFFSET=20000 OUTPUT_NAME=reevaluation_b.json \
#       bash scripts/enqueue_extended_reeval.sh ga                   # pass B on GA
#
#   for m in ga bayesian_opt cma_es; do
#     bash scripts/enqueue_extended_reeval.sh "$m"
#     OFFSET=20000 OUTPUT_NAME=reevaluation_b.json \
#       bash scripts/enqueue_extended_reeval.sh "$m"
#   done

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 <method>" >&2
    exit 2
fi
METHOD="$1"

PROJECT="exp-1-cross-space-optimizer-comparison"
RESULTS_DIR="tmp/phase1-full/$METHOD"
OFFSET="${OFFSET:-10000}"
OUTPUT_NAME="${OUTPUT_NAME:-reevaluation.json}"
TRAINING_EPISODES=100
EVAL_EPISODES=80
MAX_STEPS=500

PASS_TAG="automl2026_${METHOD}_extended_reeval_offset${OFFSET}"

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

echo "[$METHOD] enqueued $enqueued (offset=$OFFSET, output=$OUTPUT_NAME);"
echo "[$METHOD]   skipped $skipped already-present, $missing missing results.json."

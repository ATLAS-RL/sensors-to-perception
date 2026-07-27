#!/usr/bin/env bash
# Tier-B coverage campaign: emit the odysseus enqueue-seeds invocations for the
# reward-GA contiguous arm (+10003..+10005) and the ground-truth delta arm
# (+30000..+30029 over the 8 top-10 candidates still missing ground truth).
#
# This wrapper is PRINT-ONLY by default: it echoes the exact enqueue-seeds
# commands so they can be reviewed before any dispatch. It NEVER calls
# enqueue-seeds for real unless you pass --execute. Pass --dry-run to forward
# odysseus's own --dry-run flag (odysseus prints the per-task commands it WOULD
# enqueue, still dispatching nothing).
#
# Each enqueue-seeds sweep hands a flat 0-based index to
# scripts/enqueue_tierb_reeval.py, which maps it to a (candidate, offset) pair
# and shells out to reevaluate_single.py. The driver short-circuits on an
# existing per-(candidate, offset) output JSON (contract 2), so the 0..299
# ground-truth sweep harmlessly re-touches the 60 cells already complete on disk
# for seeds 2345 and 1234.
#
# Worker policy: --prefer-worker ivantha-worker-0 (soft affinity, spills to
# worker-1 when worker-0 is full). NEVER --exclude-worker ivantha-worker-1.
#
# Usage:
#   bash scripts/enqueue_tierb_contiguous.sh             # print commands only
#   bash scripts/enqueue_tierb_contiguous.sh --dry-run   # add odysseus --dry-run
#   bash scripts/enqueue_tierb_contiguous.sh --execute    # actually enqueue

set -euo pipefail

PROJECT="exp-1-cross-space-optimizer-comparison"
CAMPAIGN="2026-05-31_1430_tierb-paired-vs-contiguous-coverage"
DRIVER="scripts/enqueue_tierb_reeval.py"

# Contiguous reward arm: 10 candidates x 3 offsets (+10003,+10004,+10005) = 30.
CONTIG_PRIORITY=6
CONTIG_SEEDS="0-29"

# Ground-truth reward delta: 10 candidates x 30 offsets (+30000..+30029) = 300
# flat indices; the 60 already on disk for 2345/1234 are skipped by the driver.
GT_PRIORITY=4
GT_SEEDS="0-299"

MODE="print" # print | dryrun | execute
case "${1:-}" in
"") MODE="print" ;;
--dry-run) MODE="dryrun" ;;
--execute) MODE="execute" ;;
-h | --help)
    sed -n '2,29p' "$0"
    exit 0
    ;;
*)
    echo "[error] unknown arg: ${1:-}. Use --dry-run, --execute, or no arg." >&2
    exit 2
    ;;
esac

CMD_TEMPLATE_PREFIX='OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 UV_NO_SYNC=1 uv run --no-sync python'

# Build each enqueue-seeds invocation as an argv array so --execute runs the
# real binary and the print/dry-run paths show exactly what would run.
contiguous_cmd=(
    odysseus enqueue-seeds
    --project "$PROJECT"
    --condition reward_ga_5d_contiguous
    --seeds "$CONTIG_SEEDS"
    --priority "$CONTIG_PRIORITY"
    --prefer-worker ivantha-worker-0
    --campaign "$CAMPAIGN"
    --name 'tierb reward contiguous idx={seed}'
    --cmd-template "${CMD_TEMPLATE_PREFIX} ${DRIVER} --cell reward --arm contiguous --index {seed}"
)

groundtruth_cmd=(
    odysseus enqueue-seeds
    --project "$PROJECT"
    --condition reward_ga_5d_groundtruth
    --seeds "$GT_SEEDS"
    --priority "$GT_PRIORITY"
    --prefer-worker ivantha-worker-0
    --campaign "$CAMPAIGN"
    --name 'tierb reward gt idx={seed}'
    --cmd-template "${CMD_TEMPLATE_PREFIX} ${DRIVER} --cell reward --arm groundtruth --index {seed}"
)

print_cmd() {
    # Pretty-print an argv array as a copy-pasteable one-liner (quote each arg).
    local first=1
    for tok in "$@"; do
        if [ "$first" -eq 1 ]; then
            printf '%q' "$tok"
            first=0
        else
            printf ' %q' "$tok"
        fi
    done
    printf '\n'
}

run_cmd() {
    # $1 = human label, rest = argv. Honour MODE.
    local label="$1"
    shift
    echo "# --- ${label} ---"
    case "$MODE" in
    print)
        print_cmd "$@"
        ;;
    dryrun)
        print_cmd "$@" --dry-run
        echo "# running with odysseus --dry-run (dispatches nothing):" >&2
        "$@" --dry-run
        ;;
    execute)
        print_cmd "$@"
        "$@"
        ;;
    esac
    echo
}

echo "# Tier-B reward-GA coverage enqueue (campaign ${CAMPAIGN}, mode=${MODE})"
echo "# cd into the project root first:"
echo "cd /Users/ivantha/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison"
echo
run_cmd "CONTIGUOUS reward_ga_5d_contiguous (30 tasks, +10003..+10005)" "${contiguous_cmd[@]}"
run_cmd "GROUND-TRUTH reward_ga_5d_groundtruth (300 idx, 240 new + 60 skipped)" "${groundtruth_cmd[@]}"

if [ "$MODE" = "print" ]; then
    echo "# print-only: nothing dispatched. Re-run with --dry-run or --execute."
fi

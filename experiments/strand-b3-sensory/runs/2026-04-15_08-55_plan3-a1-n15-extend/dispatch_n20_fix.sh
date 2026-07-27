#!/usr/bin/env bash
# Replacement for crashed dispatch_n15_extra.sh. Dispatches:
#   - 2 undispatched pixel_baseline from wave-2: seeds 2718, 5173
#   - 5 undispatched aux_w1.0 from wave-2: seeds 29, 199, 911, 2718, 5173
#   - 5 new seeds × 2 conditions (n=25 pooled): seeds 3, 55, 317, 1729, 8008
# Total: 17 tasks.
#
# Uses `wait -n` slot-refill — blocks until any one child exits, then
# launches the next. Cleaner than kill -0 polling and avoids the
# empty-array expansion bug that killed the previous launcher under
# `set -u`.
#
# Memory: L1 still has 5 aux (~38 GiB). Free RAM ~19 GiB + swap ~15 GiB.
# MAX_PARALLEL=4 → up to 9 aux combined = ~67 GiB. Fits with some swap.
set -eu

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_08-55_plan3-a1-n15-extend
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-4}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

# Queue: pixel first (fast), then aux. Pixel priority so mem frees
# quickly before aux pile-up.
TASKS=(
  "pixel_baseline 2718"
  "pixel_baseline 5173"
  "pixel_baseline 3"
  "pixel_baseline 55"
  "pixel_baseline 317"
  "pixel_baseline 1729"
  "pixel_baseline 8008"
  "aux_w1.0 29"
  "aux_w1.0 199"
  "aux_w1.0 911"
  "aux_w1.0 2718"
  "aux_w1.0 5173"
  "aux_w1.0 3"
  "aux_w1.0 55"
  "aux_w1.0 317"
  "aux_w1.0 1729"
  "aux_w1.0 8008"
)

run_one() {
  local cond="$1"
  local seed="$2"
  local log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] [fix] launching $cond seed=$seed"
  ssh -o BatchMode=yes "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-15_08-55_plan3-a1-n15-extend \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan3_aux.py \
       --seed $seed --condition $cond experiment.device=cpu" \
     >"$log" 2>&1 &
}

running=0
for task in "${TASKS[@]}"; do
  if (( running >= MAX_PARALLEL )); then
    wait -n
    running=$((running - 1))
  fi
  arr=($task)
  run_one "${arr[0]}" "${arr[1]}"
  running=$((running + 1))
done

echo "[$(date +%H:%M:%S)] [fix] all ${#TASKS[@]} tasks launched, waiting..."
wait
echo "[$(date +%H:%M:%S)] [fix] ALL tasks finished"

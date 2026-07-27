#!/usr/bin/env bash
# Slot-refill scheduler for the n=15 extension.
# 2 conditions × 5 new seeds = 10 tasks.
# Pixel baselines first in the queue — they finish in minutes on CPU
# (~4 cores each) and free slots for the slower aux runs (~2h each,
# ~7.5 GiB RSS).
#
# MAX_PARALLEL=7 → peak RSS: 5 aux * 7.5 + occasional pixel = ~40 GiB.
# Fits comfortably on worker-0's 60 GiB RAM.
set -u

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_08-55_plan3-a1-n15-extend
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-7}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

SEEDS=(13 271 1618 4096 6174)

# Pixel first (fast), then aux_w1.0 (slow)
TASKS=()
for seed in "${SEEDS[@]}"; do TASKS+=("pixel_baseline $seed"); done
for seed in "${SEEDS[@]}"; do TASKS+=("aux_w1.0 $seed"); done

run_one() {
  local cond="$1"
  local seed="$2"
  local log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed"
  ssh -o BatchMode=yes "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-15_08-55_plan3-a1-n15-extend \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan3_aux.py \
       --seed $seed --condition $cond experiment.device=cpu" \
     >"$log" 2>&1 &
}

active_pids=()
for task in "${TASKS[@]}"; do
  while (( ${#active_pids[@]} >= MAX_PARALLEL )); do
    still_alive=()
    for pid in "${active_pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        still_alive+=("$pid")
      fi
    done
    active_pids=("${still_alive[@]}")
    (( ${#active_pids[@]} < MAX_PARALLEL )) && break
    sleep 10
  done
  arr=($task)
  run_one "${arr[0]}" "${arr[1]}"
  active_pids+=($!)
done

echo "[$(date +%H:%M:%S)] all ${#TASKS[@]} tasks launched, waiting..."
for pid in "${active_pids[@]}"; do
  wait "$pid" 2>/dev/null
done
echo "[$(date +%H:%M:%S)] ALL tasks finished"

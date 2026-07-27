#!/usr/bin/env bash
# Supplemental launcher — adds 10 more tasks to the n=15 extension
# (now n=20 pooled). Runs concurrently with dispatch_n15.sh.
#
# Memory budget:
#   dispatch_n15.sh will peak at 5 aux = 37.5 GiB.
#   This launcher at MAX_PARALLEL=3 adds up to 3 aux = 22.5 GiB.
#   Combined 8 aux = 60 GiB — matches RAM cap, some swap OK.
#
# Seeds chosen disjoint from all prior seeds across A1, n10, and n15:
# used = {42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999,
#         13, 271, 1618, 4096, 6174}
# new  = {29, 199, 911, 2718, 5173}
set -u

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_08-55_plan3-a1-n15-extend
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-3}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

SEEDS=(29 199 911 2718 5173)

TASKS=()
for seed in "${SEEDS[@]}"; do TASKS+=("pixel_baseline $seed"); done
for seed in "${SEEDS[@]}"; do TASKS+=("aux_w1.0 $seed"); done

run_one() {
  local cond="$1"
  local seed="$2"
  local log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] [extra] launching $cond seed=$seed"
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

echo "[$(date +%H:%M:%S)] [extra] all ${#TASKS[@]} tasks launched, waiting..."
for pid in "${active_pids[@]}"; do
  wait "$pid" 2>/dev/null
done
echo "[$(date +%H:%M:%S)] [extra] ALL tasks finished"

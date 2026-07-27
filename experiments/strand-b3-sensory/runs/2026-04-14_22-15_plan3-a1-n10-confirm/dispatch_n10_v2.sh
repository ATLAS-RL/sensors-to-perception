#!/usr/bin/env bash
# Slot-refill scheduler for the 13 remaining n=10 tasks.
# Replaces the batch-wait dispatch_n10.sh which left CPU underutilized
# because each batch of 4 blocked on its slowest member.
#
# Concurrency: MAX_PARALLEL new ssh sessions at once. A 14th task
# (aux_w0.5 seed 789) is already running from the previous launcher
# and is NOT re-dispatched here.
#
# Memory budget: each aux run holds ~7.5 GiB RSS. Worker has 60 GiB
# RAM + 15 GiB swap. With the 1 external aux + 7 scheduled here = 8
# concurrent → ~60 GiB peak, fits.
set -u

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-14_22-15_plan3-a1-n10-confirm
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-7}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

# Remaining tasks. Interleave conditions so a premature abort still
# yields roughly balanced n across aux_w0.5 and aux_w1.0.
TASKS=(
  "aux_w1.0 789"
  "aux_w0.5 1337"
  "aux_w1.0 1337"
  "aux_w0.5 2024"
  "aux_w1.0 2024"
  "aux_w0.5 3141"
  "aux_w1.0 3141"
  "aux_w0.5 4242"
  "aux_w1.0 4242"
  "aux_w0.5 5678"
  "aux_w1.0 5678"
  "aux_w0.5 9999"
  "aux_w1.0 9999"
)

run_one() {
  local cond="$1"
  local seed="$2"
  local log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed"
  ssh -o BatchMode=yes "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-14_22-15_plan3-a1-n10-confirm \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan3_aux.py \
       --seed $seed --condition $cond experiment.device=cpu" \
     >"$log" 2>&1 &
}

# Slot-refill: keep MAX_PARALLEL concurrent, start next as soon as any finishes.
active_pids=()
for task in "${TASKS[@]}"; do
  # Block until a slot is free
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

echo "[$(date +%H:%M:%S)] all 13 tasks launched, waiting for completion..."
for pid in "${active_pids[@]}"; do
  wait "$pid" 2>/dev/null
done
echo "[$(date +%H:%M:%S)] ALL tasks finished"

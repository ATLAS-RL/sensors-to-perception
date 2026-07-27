#!/usr/bin/env bash
# Parallel-ssh launcher for the n=10 confirmation. Dispatches 21 tasks
# (3 conditions × 7 new seeds) on worker-0 at MAX_PARALLEL concurrent slots.
# Uses wait per batch for reliable completion signaling — simpler than
# the slot-refill loop that exited early in dispatch_a1.sh (A1 v1).
set -u

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-14_22-15_plan3-a1-n10-confirm
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-4}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

NEW_SEEDS=(789 1337 2024 3141 4242 5678 9999)
CONDITIONS=(pixel_baseline aux_w0.5 aux_w1.0)

# Build task list: (cond, seed) pairs
TASKS=()
for cond in "${CONDITIONS[@]}"; do
  for seed in "${NEW_SEEDS[@]}"; do
    TASKS+=("$cond $seed")
  done
done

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

i=0
total=${#TASKS[@]}
while (( i < total )); do
  batch_pids=()
  for ((j=0; j<MAX_PARALLEL && i<total; j++, i++)); do
    task=(${TASKS[$i]})
    run_one "${task[0]}" "${task[1]}"
    batch_pids+=($!)
  done
  echo "[$(date +%H:%M:%S)] waiting for batch of ${#batch_pids[@]} (tasks $((i - ${#batch_pids[@]} + 1))-$i / $total)..."
  for pid in "${batch_pids[@]}"; do
    wait "$pid"
  done
  echo "[$(date +%H:%M:%S)] batch done, $i / $total tasks submitted+awaited"
done
echo "[$(date +%H:%M:%S)] ALL $total tasks finished"

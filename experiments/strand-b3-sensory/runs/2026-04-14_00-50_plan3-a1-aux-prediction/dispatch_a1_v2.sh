#!/usr/bin/env bash
# Batched launcher — robust replacement for the previous version that exited
# after one batch. Each batch launches N parallel ssh tasks and waits for all
# to finish before starting the next. Simpler = more reliable.
set -u

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-14_00-50_plan3-a1-aux-prediction
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

BATCH_SIZE=${BATCH_SIZE:-7}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

# Remaining tasks only. aux_w0.5 seed=123 is already running in-flight,
# and aux_w0.1 × 3 + aux_w0.5 seed=42 completed.
REMAINING=(
  "aux_w0.5 456"
  "aux_w1.0 42"  "aux_w1.0 123"  "aux_w1.0 456"
  "aux_w2.0 42"  "aux_w2.0 123"  "aux_w2.0 456"
)

run_one() {
  local cond="$1"
  local seed="$2"
  local log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed"
  ssh -o BatchMode=yes "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-14_00-50_plan3-a1-aux-prediction \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan3_aux.py \
       --seed $seed --condition $cond experiment.device=cpu" \
     >"$log" 2>&1 &
}

i=0
total=${#REMAINING[@]}
while (( i < total )); do
  # Launch up to BATCH_SIZE tasks
  batch_pids=()
  for ((j=0; j<BATCH_SIZE && i<total; j++, i++)); do
    task=(${REMAINING[$i]})
    run_one "${task[0]}" "${task[1]}"
    batch_pids+=($!)
  done
  echo "[$(date +%H:%M:%S)] waiting for batch of ${#batch_pids[@]} to finish..."
  for pid in "${batch_pids[@]}"; do
    wait "$pid"
  done
  echo "[$(date +%H:%M:%S)] batch done, completed: $i / $total"
done
echo "[$(date +%H:%M:%S)] ALL 7 remaining tasks finished"

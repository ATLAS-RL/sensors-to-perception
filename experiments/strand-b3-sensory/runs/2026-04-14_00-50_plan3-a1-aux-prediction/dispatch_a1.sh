#!/usr/bin/env bash
# Parallel ssh launcher — replacement for dispatch.py while it has the
# readline-blocking bug. Runs all 12 aux tasks on worker-0 with at most
# MAX_PARALLEL concurrent slots. Logs each task's stdout/stderr to a
# separate file under task-logs/.
set -u

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-14_00-50_plan3-a1-aux-prediction
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-4}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

run_one() {
  local seed="$1"
  local cond="$2"
  local log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (log=$log)"
  ssh -o BatchMode=yes "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-14_00-50_plan3-a1-aux-prediction \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan3_aux.py \
       --seed $seed --condition $cond experiment.device=cpu" \
     >"$log" 2>&1 &
  # Save background PID so wait knows about it
}

# Tasks: 4 conditions × 3 seeds = 12
TASKS=(
  "42 aux_w0.1"   "123 aux_w0.1"   "456 aux_w0.1"
  "42 aux_w0.5"   "123 aux_w0.5"   "456 aux_w0.5"
  "42 aux_w1.0"   "123 aux_w1.0"   "456 aux_w1.0"
  "42 aux_w2.0"   "123 aux_w2.0"   "456 aux_w2.0"
)

# Launch up to MAX_PARALLEL concurrent ssh sessions, refilling as they finish.
i=0
running_pids=()

launch_next() {
  if (( i < ${#TASKS[@]} )); then
    local task="${TASKS[$i]}"
    local seed="${task%% *}"
    local cond="${task##* }"
    run_one "$seed" "$cond"
    running_pids+=($!)
    i=$((i + 1))
  fi
}

# Initial fill
for ((j=0; j<MAX_PARALLEL && i<${#TASKS[@]}; j++)); do
  launch_next
done

# As tasks finish, launch new ones until all done
while (( ${#running_pids[@]} > 0 )); do
  # Find at least one pid that exited
  new_running=()
  for pid in "${running_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      new_running+=("$pid")
    fi
  done
  if (( ${#new_running[@]} < ${#running_pids[@]} )); then
    # Some finished; launch as many as possible
    while (( ${#new_running[@]} < MAX_PARALLEL && i < ${#TASKS[@]} )); do
      launch_next
      new_running+=("${running_pids[-1]}")
    done
  fi
  running_pids=("${new_running[@]}")
  if (( ${#running_pids[@]} > 0 )); then
    sleep 5
  fi
done

echo "[$(date +%H:%M:%S)] all 12 aux tasks finished"

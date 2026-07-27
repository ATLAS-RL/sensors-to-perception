#!/usr/bin/env bash
# Plan 4 A1 dispatcher — 3 conditions x 5 seeds = 15 tasks.
# Remote-throttled: polls worker-0's `pgrep -f run_plan4` count, launches
# when < MAX_REMOTE. Portable bash 3.2 (macOS); no `wait -n`, no arrays
# under `set -u`.
#
# Worker-0 stability rule (learned 2026-04-15 after 3 crashes): MAX_REMOTE
# CAP = 5 for 25k aux-like runs on the 60 GB box.
#
# Dispatch log fix: `exec >> "$LOG"` at top so every echo hits the file
# (Plan 3 v4 launcher silently lost most echoes).

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_16-55_plan4-a1
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/_dispatch.log"
exec >> "$LOG" 2>&1

MAX_REMOTE=${MAX_REMOTE:-5}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

TASKS=(
  "pixel_baseline 10001"
  "pixel_baseline 10002"
  "pixel_baseline 10003"
  "pixel_baseline 10004"
  "pixel_baseline 10005"
  "progwd_abs10k 10001"
  "progwd_abs10k 10002"
  "progwd_abs10k 10003"
  "progwd_abs10k 10004"
  "progwd_abs10k 10005"
  "pixcur_abs10k 10001"
  "pixcur_abs10k 10002"
  "pixcur_abs10k 10003"
  "pixcur_abs10k 10004"
  "pixcur_abs10k 10005"
)

run_one() {
  cond="$1"
  seed="$2"
  log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-15_16-55_plan4-a1 \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan4.py \
       --seed $seed --condition $cond experiment.device=cpu" \
     >"$log" 2>&1 &
}

count_remote() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER" \
    "pgrep -f 'run_plan4\\.py' | wc -l" 2>/dev/null || echo 99
}

PIDS=""
for task in "${TASKS[@]}"; do
  set -- $task
  cond="$1"; seed="$2"
  while :; do
    n=$(count_remote | tr -d ' \n')
    if [ -z "$n" ]; then n=99; fi
    if [ "$n" -lt "$MAX_REMOTE" ] 2>/dev/null; then break; fi
    sleep 30
  done
  run_one "$cond" "$seed"
  PIDS="$PIDS $!"
  sleep 5  # let remote python register in pgrep before next count
done

echo "[$(date +%H:%M:%S)] all ${#TASKS[@]} dispatched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] ALL tasks finished"

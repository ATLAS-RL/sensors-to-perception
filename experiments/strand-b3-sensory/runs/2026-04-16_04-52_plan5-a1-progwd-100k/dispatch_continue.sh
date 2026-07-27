#!/usr/bin/env bash
# Plan 5 A1 dispatch continuation — raised to MAX_REMOTE=7 on worker-0.
# Worker-0 was previously capped at 5 after crashes at 7-9. Current state:
# 5 running pixel_baseline jobs at ~3 GB RSS each = 15 GB used of 60 GB,
# load 18 of 32 cores. Headroom exists; raise concurrency to 7.
#
# Remaining 15 tasks (seeds 10016-10020 pixel + 10011-10020 progwd).

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/_dispatch.log"
exec >> "$LOG" 2>&1

MAX_REMOTE=${MAX_REMOTE:-7}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

TASKS=(
  "pixel_baseline 10016"
  "pixel_baseline 10017"
  "pixel_baseline 10018"
  "pixel_baseline 10019"
  "pixel_baseline 10020"
  "progwd_abs10k 10011"
  "progwd_abs10k 10012"
  "progwd_abs10k 10013"
  "progwd_abs10k 10014"
  "progwd_abs10k 10015"
  "progwd_abs10k 10016"
  "progwd_abs10k 10017"
  "progwd_abs10k 10018"
  "progwd_abs10k 10019"
  "progwd_abs10k 10020"
)

run_one() {
  cond="$1"
  seed="$2"
  log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (MAX_REMOTE=$MAX_REMOTE)"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-16_04-52_plan5-a1-progwd-100k \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan4.py \
       --seed $seed --condition $cond --timesteps 100000 experiment.device=cpu" \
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
  sleep 5
done

echo "[$(date +%H:%M:%S)] all ${#TASKS[@]} continuation tasks dispatched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] ALL continuation tasks finished"

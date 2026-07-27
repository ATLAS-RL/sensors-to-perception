#!/usr/bin/env bash
# Plan 4 A2 — extend progwd_abs10k + pixel_baseline by 5 more seeds.
# Pixcur dropped at A1 gate (-6.4pp, 1/5 wins).
#
# A1 had progwd at +8.4pp mean vs pixel with 4/5 wins but d_z=0.29 missing
# the gate's 0.3 threshold. A2 pushes pooled n from 5 → 10 to pin down
# whether it's a real signal or winner's-curse like Plan 3.
#
# MAX_REMOTE=5 (same conservative cap after 3 worker-0 crashes on 2026-04-15).
# Seeds 10006..10010 — disjoint from A1's 10001..10005.

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_23-10_plan4-a2-progwd-extend
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/_dispatch.log"
exec >> "$LOG" 2>&1

MAX_REMOTE=${MAX_REMOTE:-5}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

TASKS=(
  "pixel_baseline 10006"
  "pixel_baseline 10007"
  "pixel_baseline 10008"
  "pixel_baseline 10009"
  "pixel_baseline 10010"
  "progwd_abs10k 10006"
  "progwd_abs10k 10007"
  "progwd_abs10k 10008"
  "progwd_abs10k 10009"
  "progwd_abs10k 10010"
)

run_one() {
  cond="$1"
  seed="$2"
  log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-15_23-10_plan4-a2-progwd-extend \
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
  sleep 5
done

echo "[$(date +%H:%M:%S)] all ${#TASKS[@]} dispatched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] ALL tasks finished"

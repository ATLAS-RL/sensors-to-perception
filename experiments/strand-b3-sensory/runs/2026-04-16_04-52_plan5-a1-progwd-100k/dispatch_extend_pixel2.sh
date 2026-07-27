#!/usr/bin/env bash
# Plan 5 pixel n-extend round 2: seeds 10026-10030. Launched alongside
# current 6 procs (3 progwd-in-eval + 3 progwd batch-B fresh) using
# user-authorised aggressive worker utilisation.
# Memory budget: peak ~46 GB (31 used + 5*3 GB pixel) — safe.

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k
LOG_DIR="$CAMP_DIR/task-logs"
LOG="$LOG_DIR/_dispatch.log"
exec >> "$LOG" 2>&1

WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

run_one() {
  cond="$1"
  seed="$2"
  log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (n-extend round 2)"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-16_04-52_plan5-a1-progwd-100k \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan4.py \
       --seed $seed --condition $cond --timesteps 100000 experiment.device=cpu" \
     >"$log" 2>&1 &
}

PIDS=""
for seed in 10026 10027 10028 10029 10030; do
  run_one pixel_baseline $seed
  PIDS="$PIDS $!"
  sleep 5
done

echo "[$(date +%H:%M:%S)] pixel round-2 batch (5) dispatched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] pixel round-2 finished"

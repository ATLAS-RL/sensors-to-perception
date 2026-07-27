#!/usr/bin/env bash
# Plan 5 progwd n-extend, batch B: seeds 10023-10025. Launched after
# original 3 progwd freed memory (worker now ~30 GB used). 6 progwd
# concurrent peak ~55 GB — within 60 GB limit.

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
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (n-extend batch B)"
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
for seed in 10023 10024 10025; do
  run_one progwd_abs10k $seed
  PIDS="$PIDS $!"
  sleep 5
done

echo "[$(date +%H:%M:%S)] batch B (3 progwd) dispatched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] batch B finished — Plan 5 fully done"

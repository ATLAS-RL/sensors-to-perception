#!/usr/bin/env bash
# 3rd recovery launcher — worker-0 crashed AGAIN (~12:30 UTC).
# Three crashes today total. Drop concurrency hard: MAX_PARALLEL=4
# (was 6 in v2, 7 in v1). No direct-fire bumping this time.
#
# Memory budget: 4 × 7.5 GiB = 30 GiB of 60 GiB. Half the box.
# 30 GiB headroom for OS + CIFS + safety. Should be bulletproof.
#
# Wallclock: 17 seeds / 4-wide ≈ 4.25 batches × 2h ≈ 8.5 hours.
# Slow but reliable beats fast and crashed.
#
# Seeds expanded from 16 → 17 to include 4567 (paired with the
# pixel_baseline seed=4567 that was direct-fired earlier).
CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_08-55_plan3-a1-n15-extend
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-4}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

SEEDS=(13 271 1618 4096 6174 29 199 911 2718 5173 3 55 317 1729 8008 7777 4567)

run_one() {
  seed="$1"
  log="$LOG_DIR/aux_w1.0_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] [v3] launching aux_w1.0 seed=$seed"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-15_08-55_plan3-a1-n15-extend \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan3_aux.py \
       --seed $seed --condition aux_w1.0 experiment.device=cpu" \
     >"$log" 2>&1 &
}

count_alive() {
  c=0
  for p in $PIDS; do
    if kill -0 "$p" 2>/dev/null; then c=$((c+1)); fi
  done
  echo $c
}

reap() {
  new=""
  for p in $PIDS; do
    if kill -0 "$p" 2>/dev/null; then new="$new $p"; fi
  done
  PIDS="$new"
}

PIDS=""
for seed in "${SEEDS[@]}"; do
  while [ $(count_alive) -ge $MAX_PARALLEL ]; do
    sleep 15
    reap
  done
  run_one "$seed"
  PIDS="$PIDS $!"
done

echo "[$(date +%H:%M:%S)] [v3] all ${#SEEDS[@]} launched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] [v3] ALL tasks finished"

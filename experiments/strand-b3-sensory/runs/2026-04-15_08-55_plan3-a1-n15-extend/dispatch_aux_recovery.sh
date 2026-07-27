#!/usr/bin/env bash
# Recovery launcher after worker-0 reboot at ~10:25 UTC.
# All 15 pixel_baseline runs completed and written to CIFS before reboot.
# All 9 in-flight aux_w1.0 runs and 6 undispatched ones were lost.
# This launcher re-runs all 15 aux_w1.0 seeds cleanly.
#
# Portable (bash 3.2) string-of-PIDs polling pattern — the version
# that survived contact with reality in the prior session.
#
# MAX_PARALLEL=7 — 7 × 7.5 GiB = 52.5 GiB of 60 GiB RAM. Safe margin.
CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_08-55_plan3-a1-n15-extend
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-7}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

SEEDS=(13 271 1618 4096 6174 29 199 911 2718 5173 3 55 317 1729 8008)

run_one() {
  seed="$1"
  log="$LOG_DIR/aux_w1.0_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] [recov] launching aux_w1.0 seed=$seed"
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

echo "[$(date +%H:%M:%S)] [recov] all ${#SEEDS[@]} launched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] [recov] ALL tasks finished"

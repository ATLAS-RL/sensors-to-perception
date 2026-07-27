#!/usr/bin/env bash
# 4th recovery launcher — throttles on REMOTE process count, not local
# PIDs. v3 was SIGTERM-killed (orphans seeds 13, 271, 1618, 4096
# survived via ssh-reparent-to-init). v4 fills the rest while keeping
# total worker aux concurrency capped at MAX_REMOTE.
#
# Memory cap: 6 aux × 7.5 GiB = 45 GiB of 60 GiB. 15 GiB headroom for
# OS + CIFS. Crash-3 was at ~7 aux + 1 pixel (8 procs, 48 GiB) — this
# stays below that threshold.
#
# Seeds = 13 still-to-do (excludes the 4 orphans from v3).
CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_08-55_plan3-a1-n15-extend
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_REMOTE=${MAX_REMOTE:-6}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

SEEDS=(6174 29 199 911 2718 5173 3 55 317 1729 8008 7777 4567)

run_one() {
  seed="$1"
  log="$LOG_DIR/aux_w1.0_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] [v4] launching aux_w1.0 seed=$seed"
  ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-15_08-55_plan3-a1-n15-extend \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan3_aux.py \
       --seed $seed --condition aux_w1.0 experiment.device=cpu" \
     >"$log" 2>&1 &
}

count_remote() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER" \
    "pgrep -f run_plan3_aux | wc -l" 2>/dev/null || echo 99
}

PIDS=""
for seed in "${SEEDS[@]}"; do
  while :; do
    n=$(count_remote)
    n=$(echo "$n" | tr -d ' ')
    if [ "$n" -lt "$MAX_REMOTE" ] 2>/dev/null; then break; fi
    sleep 30
  done
  run_one "$seed"
  PIDS="$PIDS $!"
  sleep 5  # let ssh + remote python settle before next count_remote
done

echo "[$(date +%H:%M:%S)] [v4] all ${#SEEDS[@]} dispatched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] [v4] ALL tasks finished"

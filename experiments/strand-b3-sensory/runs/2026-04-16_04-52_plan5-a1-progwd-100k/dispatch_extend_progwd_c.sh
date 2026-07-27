#!/usr/bin/env bash
# Plan 5 progwd n-extend, batch C: seeds 10026-10030. Throttled at
# MAX_REMOTE=5 to keep worker-0 at the safe-memory ceiling (5 progwd
# = ~42 GB) while maintaining max throughput. Launches one at a time
# whenever the running count drops below the cap.

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k
LOG_DIR="$CAMP_DIR/task-logs"
LOG="$LOG_DIR/_dispatch.log"
exec >> "$LOG" 2>&1

MAX_REMOTE=${MAX_REMOTE:-5}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

run_one() {
  cond="$1"
  seed="$2"
  log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (n-extend batch C, MAX_REMOTE=$MAX_REMOTE)"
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
for seed in 10026 10027 10028 10029 10030; do
  while :; do
    n=$(count_remote | tr -d ' \n')
    if [ -z "$n" ]; then n=99; fi
    if [ "$n" -lt "$MAX_REMOTE" ] 2>/dev/null; then break; fi
    sleep 60
  done
  run_one progwd_abs10k $seed
  PIDS="$PIDS $!"
  sleep 5
done

echo "[$(date +%H:%M:%S)] batch C (5 progwd) all dispatched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] batch C finished — Plan 5 n=20 fully done"

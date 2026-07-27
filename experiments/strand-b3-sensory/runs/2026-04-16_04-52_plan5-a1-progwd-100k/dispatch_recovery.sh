#!/usr/bin/env bash
# Plan 5 recovery: relaunch crashed seeds 10024, 10027 (SSH-orphan
# deaths) and continue queued 10028-10030. MAX_REMOTE=6 = ~55 GB used,
# safe under 60 GB ceiling.
#
# Robustness fix: nohup + setsid the remote python so it survives any
# SSH disconnect. ssh keepalive doubled (60s × 8 = 8 min). Logs go
# directly to the worker's view of the campaign dir via /mnt/mac/.

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k
LOG_DIR_LOCAL="$CAMP_DIR/task-logs"
# Worker's view of the same directory (Mac SMB mount).
LOG_DIR_REMOTE="/mnt/mac/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k/task-logs"

LOG="$LOG_DIR_LOCAL/_dispatch.log"
exec >> "$LOG" 2>&1

MAX_REMOTE=${MAX_REMOTE:-6}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

run_one() {
  cond="$1"
  seed="$2"
  remote_log="$LOG_DIR_REMOTE/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (recovery, detached, MAX_REMOTE=$MAX_REMOTE)"
  ssh -o BatchMode=yes -o ServerAliveInterval=60 -o ServerAliveCountMax=8 -o TCPKeepAlive=yes "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     nohup setsid env JAX_PLATFORM_NAME=cpu \
       ATLAS_CAMPAIGN_DIR=runs/2026-04-16_04-52_plan5-a1-progwd-100k \
       OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
       .venv/bin/python scripts/run_plan4.py \
         --seed $seed --condition $cond --timesteps 100000 experiment.device=cpu \
       > $remote_log 2>&1 < /dev/null &"
}

count_remote() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER" \
    "pgrep -f 'run_plan4\\.py' | wc -l" 2>/dev/null || echo 99
}

for seed in 10024 10027 10028 10029 10030; do
  while :; do
    n=$(count_remote | tr -d ' \n')
    if [ -z "$n" ]; then n=99; fi
    if [ "$n" -lt "$MAX_REMOTE" ] 2>/dev/null; then break; fi
    sleep 60
  done
  run_one progwd_abs10k $seed
  sleep 30
done

echo "[$(date +%H:%M:%S)] recovery — 5 seeds dispatched (detached). Campaign continues independently."

#!/usr/bin/env bash
# Plan 5 recovery #2: relaunch crashed seeds 10023, 10025 (SSH-orphan
# deaths around 05:45, both ~45% complete when killed). Same detached
# design as dispatch_recovery.sh — nohup setsid + remote /mnt/mac log
# path so the python process survives any SSH disconnect.
#
# Throttled at MAX_REMOTE=6 to keep worker under 60 GB ceiling.

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k
LOG_DIR_LOCAL="$CAMP_DIR/task-logs"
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
  echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (recovery2, detached, MAX_REMOTE=$MAX_REMOTE)"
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

for seed in 10023 10025; do
  while :; do
    n=$(count_remote | tr -d ' \n')
    if [ -z "$n" ]; then n=99; fi
    if [ "$n" -lt "$MAX_REMOTE" ] 2>/dev/null; then break; fi
    sleep 60
  done
  run_one progwd_abs10k $seed
  sleep 30
done

echo "[$(date +%H:%M:%S)] recovery2 — 2 seeds dispatched (detached). Campaign continues."

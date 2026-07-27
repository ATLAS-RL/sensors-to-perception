#!/usr/bin/env bash
# Plan 5 resume #2: relaunch seed 10035 (killed to stay under MAX_REMOTE=6
# after dispatch_resume.sh launched 7 procs due to a polling race).
# Waits for slot then launches 10035 with the same detached/offline-wandb
# design.

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k
LOG_DIR_LOCAL="$CAMP_DIR/task-logs"
LOG_DIR_REMOTE="/mnt/mac/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k/task-logs"

LOG="$LOG_DIR_LOCAL/_dispatch.log"
exec >> "$LOG" 2>&1

MAX_REMOTE=${MAX_REMOTE:-6}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

cond=progwd_abs10k
seed=10035
remote_log="$LOG_DIR_REMOTE/${cond}_seed_${seed}.log"

count_remote() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER" \
    "pgrep -f 'run_plan4\\.py' | wc -l" 2>/dev/null || echo 99
}

while :; do
  n=$(count_remote | tr -d ' \n')
  if [ -z "$n" ]; then n=99; fi
  if [ "$n" -lt "$MAX_REMOTE" ] 2>/dev/null; then break; fi
  sleep 60
done

echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (resume2)"
ssh -o BatchMode=yes -o ServerAliveInterval=60 -o ServerAliveCountMax=8 -o TCPKeepAlive=yes "$WORKER" \
  "cd /home/ivantha/projects/$PROJECT && \
   nohup setsid env WANDB_MODE=offline JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-16_04-52_plan5-a1-progwd-100k \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan4.py \
       --seed $seed --condition $cond --timesteps 100000 experiment.device=cpu \
     > $remote_log 2>&1 < /dev/null &"
echo "[$(date +%H:%M:%S)] resume2 — 10035 dispatched"

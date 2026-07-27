#!/usr/bin/env bash
# Plan 5 recovery #4: relaunch seed 10026 (WandB init timeout on
# recovery3 launch at 15:46). Uses WANDB_MODE=offline to bypass the
# 90-second online handshake.

CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k
LOG_DIR_LOCAL="$CAMP_DIR/task-logs"
LOG_DIR_REMOTE="/mnt/mac/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-16_04-52_plan5-a1-progwd-100k/task-logs"

LOG="$LOG_DIR_LOCAL/_dispatch.log"
exec >> "$LOG" 2>&1

WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

cond=progwd_abs10k
seed=10026
remote_log="$LOG_DIR_REMOTE/${cond}_seed_${seed}.log"
echo "[$(date +%H:%M:%S)] launching $cond seed=$seed (recovery4, WANDB_MODE=offline)"
ssh -o BatchMode=yes -o ServerAliveInterval=60 -o ServerAliveCountMax=8 -o TCPKeepAlive=yes "$WORKER" \
  "cd /home/ivantha/projects/$PROJECT && \
   nohup setsid env WANDB_MODE=offline JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-16_04-52_plan5-a1-progwd-100k \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan4.py \
       --seed $seed --condition $cond --timesteps 100000 experiment.device=cpu \
     > $remote_log 2>&1 < /dev/null &"
echo "[$(date +%H:%M:%S)] recovery4 — 10026 dispatched"

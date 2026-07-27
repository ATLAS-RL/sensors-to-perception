#!/usr/bin/env bash
# Dispatch the 13 tasks that still need to run after prior launchers
# crashed / exited. Uses string-of-PIDs instead of arrays — portable
# back to bash 3.2 (macOS default), avoids `wait -n` (bash 4.3+) and
# empty-array + set -u footgun.
#
# Still to dispatch:
#   - 3 pixel_baseline: seeds 317, 1729, 8008
#   - 10 aux_w1.0: seeds 29, 199, 911, 2718, 5173, 3, 55, 317, 1729, 8008
#
# Memory headroom check before launch: L1 has 5 aux (~38 GiB), earlier
# L2 burst put 4 new pixels on the box (short-lived). With MAX_PARALLEL=4
# here, peak aux = 5 (L1) + 4 (this) = 9 aux = ~67 GiB. Fits with swap.
CAMP_DIR=/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/runs/2026-04-15_08-55_plan3-a1-n15-extend
LOG_DIR="$CAMP_DIR/task-logs"
mkdir -p "$LOG_DIR"

MAX_PARALLEL=${MAX_PARALLEL:-4}
WORKER=ivantha-worker-0
PROJECT=exp-2-progressive-sensory-development

# Queue: 3 remaining pixels first (fast, free slots quickly), then 10 aux.
TASKS=(
  "pixel_baseline 317"
  "pixel_baseline 1729"
  "pixel_baseline 8008"
  "aux_w1.0 29"
  "aux_w1.0 199"
  "aux_w1.0 911"
  "aux_w1.0 2718"
  "aux_w1.0 5173"
  "aux_w1.0 3"
  "aux_w1.0 55"
  "aux_w1.0 317"
  "aux_w1.0 1729"
  "aux_w1.0 8008"
)

run_one() {
  cond="$1"
  seed="$2"
  log="$LOG_DIR/${cond}_seed_${seed}.log"
  echo "[$(date +%H:%M:%S)] [rem] launching $cond seed=$seed"
  ssh -o BatchMode=yes "$WORKER" \
    "cd /home/ivantha/projects/$PROJECT && \
     JAX_PLATFORM_NAME=cpu \
     ATLAS_CAMPAIGN_DIR=runs/2026-04-15_08-55_plan3-a1-n15-extend \
     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
     .venv/bin/python scripts/run_plan3_aux.py \
       --seed $seed --condition $cond experiment.device=cpu" \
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
for task in "${TASKS[@]}"; do
  while [ $(count_alive) -ge $MAX_PARALLEL ]; do
    sleep 10
    reap
  done
  set -- $task
  run_one "$1" "$2"
  PIDS="$PIDS $!"
done

echo "[$(date +%H:%M:%S)] [rem] all ${#TASKS[@]} launched, waiting..."
for p in $PIDS; do wait "$p" 2>/dev/null; done
echo "[$(date +%H:%M:%S)] [rem] ALL tasks finished"

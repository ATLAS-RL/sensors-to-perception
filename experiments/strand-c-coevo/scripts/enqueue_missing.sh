#!/usr/bin/env bash
# Enqueue missing (method, seed) combos, immediately moving them to staging/
# so the feeder script can admit them under the concurrency cap.

set -euo pipefail

PROJECT="exp-5-reward-sensory-coevolution"
STAGE_DIR=$HOME/.odysseus/queue/staging
QUEUE_DIR=$HOME/.odysseus/queue/queued

# Missing combos identified by scripts/enqueue_missing_identify.py
declare -a MISSING=(
  "bayesian_opt:7" "bayesian_opt:42" "bayesian_opt:99" "bayesian_opt:123"
  "bayesian_opt:314" "bayesian_opt:456" "bayesian_opt:789" "bayesian_opt:1337"
  "cma_es:456"
  "ga:7" "ga:99" "ga:314" "ga:1337" "ga:1618"
  "random_search:7" "random_search:42" "random_search:99" "random_search:314"
  "random_search:456" "random_search:789" "random_search:1337" "random_search:1618"
  "random_search:2026"
)

before=$(ls $QUEUE_DIR 2>/dev/null | sort)
for pair in "${MISSING[@]}"; do
    method=${pair%%:*}; seed=${pair##*:}
    case "$method" in extrinsic_only|uniform|hand_tuned) budget=1 ;; *) budget=150 ;; esac
    odysseus enqueue \
      --project "$PROJECT" --priority 5 \
      --condition "${method}_seed_${seed}_retry2" --device cuda \
      -- \
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      uv run python scripts/run_phase0_single.py \
        --method "$method" --seed "$seed" \
        --env craftax --space joint --budget "$budget" \
        --training-episodes 100 --eval-episodes 80 --max-steps 500 \
        --device cuda --output-dir tmp/phase1 \
        --wandb --wandb-project "$PROJECT" \
        --wandb-tags "phase1-joint-n10,$method,seed-$seed" | head -1
done
after=$(ls $QUEUE_DIR 2>/dev/null | sort)
new=$(comm -13 <(echo "$before") <(echo "$after"))
count=0
for f in $new; do
    mv "$QUEUE_DIR/$f" "$STAGE_DIR/$f" 2>/dev/null && count=$((count+1))
done
echo "Enqueued ${#MISSING[@]} combos, moved $count fresh yamls to staging."

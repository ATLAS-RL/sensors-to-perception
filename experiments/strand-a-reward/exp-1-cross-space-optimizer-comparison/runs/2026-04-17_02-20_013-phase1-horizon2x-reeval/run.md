# Phase 1 horizon-2x reeval pass A — winner's-curse correction at h=200

| Field   | Value |
|---------|-------|
| Date    | 2026-04-17 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

The horizon-2x campaign (`runs/2026-04-15_06-00_010-phase1-horizon2x/`) produced raw optimization-phase fitness at training_episodes=200; but to compare h=100 vs h=200 rankings on the winner's-curse-corrected scale the paper needs a fresh-seed re-evaluation of every (method, seed) at h=200. This pass does pass A (seed_offset=+10000) for all horizon-2x artifacts, mirroring the exact reeval protocol used at h=100 (`runs/2026-04-15_03-50_008-phase1-reeval/`).

The horizon-2x raw numbers already show a horizon-dependent pattern (Extrinsic drops −0.028, Hand-tuned gains +0.134, search methods gain +0.002..+0.009 at h=200 vs h=100). The reeval pass is what turns this into a significance-tested claim about the *corrected* ranking.

## What changed

Nothing in code. `scripts/reevaluate.py` already supports arbitrary `--results-dir` + tuneable `--training-episodes/--eval-episodes/--max-steps` flags so the h=200 reeval just needs the right CLI.

## Command

Dispatched alongside the 2 still-running CMA-ES tasks (cma_es seed=789 and seed=1337 in `runs/2026-04-15_06-00_010-phase1-horizon2x/` tmux). `--max-concurrent 2` leaves ≥4 GPU slots free to keep CMA-ES unimpeded.

```bash
ssh worker-1 -t tmux new -A -s exp1-horizon2x-reeval-a \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda WANDB_DIR=/tmp/wandb-local \
   uv run python scripts/reevaluate.py \
     --results-dir tmp/phase1-horizon2x \
     --seed-offset 10000 \
     --training-episodes 200 --eval-episodes 160 --max-steps 600 \
     --output-name reevaluation.json \
     --max-concurrent 2 \
     2>&1 | tee runs/2026-04-17_02-20_013-phase1-horizon2x-reeval/dispatch.log"
```

- **Artifacts**: `tmp/phase1-horizon2x/<method>/seed_<NNNN>/reevaluation.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Scope | all horizon-2x results.json (33 at dispatch time; 2 CMA-ES land later → triggers second-pass re-invocation) |
| Seed offset | +10000 (pass A) |
| Training episodes | 200 (matches horizon-2x optimization) |
| Eval episodes | 160 |
| Max steps | 600 |
| Max concurrent | 2 (shares worker with 2 running CMA-ES tasks) |

## Results

Both passes completed for all 35 horizon-2x tasks.

- **Pass A** (offset +10000): 33/35 completed in ~50 min at concurrency 2 (dispatched 02:21, done 03:10). Remaining 2 CMA-ES tasks (789, 1337) backfilled after their optimization runs landed (~04:30), ~2.5 min each.
- **Pass B** (offset +20000): 33/35 completed in ~50 min at concurrency 2 (dispatched 03:19, done 04:10). Remaining 2 CMA-ES tasks backfilled alongside pass A.

Final coverage: 35/35 reevaluation.json + 35/35 reevaluation_b.json.

## Next

Completed — gap analysis incorporated into final analysis at `runs/2026-04-17_05-00_014-phase1-analysis-final/`.

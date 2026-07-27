# Phase 1 reeval pass B — multi-offset gap robustness

| Field   | Value |
|---------|-------|
| Date    | 2026-04-15 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

**Task D (from the post-n=10 followup plan):** generate a second independent gap estimate per (method, seed) at `seed_offset=+20000` so the paper can report per-seed pair-averaged gap with a tighter SE. Pass A (offset +10000) at n=10 showed GA's gap std = 0.118 — almost as large as the +0.107 mean — which reviewers will flag. Two-pass averaging halves the SE on the per-seed gap estimate and enables a Welch-test-based gap-by-method pairwise claim that single-offset couldn't support cleanly.

## What Changed

- `scripts/reevaluate_single.py` and `scripts/reevaluate.py` gained a `--output-name` flag (defaults to `reevaluation.json` — backward compatible). Pass B uses `--output-name reevaluation_b.json` so existing pass-A files are untouched.
- No other changes.

## Command

Dispatched in parallel with the horizon-2x campaign to keep worker-1 saturated. `--max-concurrent 3` leaves 3 slots for the horizon-2x search tasks.

```bash
ssh worker-1 -t tmux new -A -s exp1-reeval-b \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda WANDB_DIR=/tmp/wandb-local \
   uv run python scripts/reevaluate.py \
     --results-dir tmp/phase1-full \
     --seed-offset 20000 \
     --output-name reevaluation_b.json \
     --training-episodes 100 --eval-episodes 80 --max-steps 500 \
     --max-concurrent 3 \
     2>&1 | tee runs/2026-04-15_06-00_011-phase1-reeval-b/dispatch.log"
```

- **Artifacts**: `tmp/phase1-full/<method>/seed_<NNNN>/reevaluation_b.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Scope | all 70 Phase 1 full seeds (n=10 complete) |
| Seed offset | +20000 (new RNG draw, independent of pass A at +10000) |
| Training episodes | 100 (same as pass A and optimization) |
| Eval episodes | 80 |
| Max steps | 500 |
| Max concurrent | 3 (leaves 3 slots for horizon-2x) |

## Results

70/70 reevaluation_b.json completed. Dispatched 2026-04-15 06:00, completed ~07:15 same day. Wall ~75 min at concurrency 3. tmux auto-closed on completion.

### Pair-averaged gap by method (pass A+B)

| Method | Mean gap | Std gap | p(gap≠0) |
|--------|--------:|--------:|---------:|
| GA | +0.096 | 0.077 | 0.004 |
| BO | +0.057 | 0.024 | 3.3e-05 |
| RS | +0.052 | 0.046 | 0.007 |
| CMA-ES | +0.040 | 0.027 | 0.001 |
| Extrinsic | +0.002 | 0.017 | 0.675 |
| Hand-tuned | −0.021 | 0.086 | 0.462 |
| Uniform | −0.027 | 0.104 | 0.430 |

Gap ordering matches pre-registered selection-pressure prediction exactly. Holm-significant pairwise: BO > Extrinsic (p=0.0004), CMA-ES > Extrinsic (p=0.033).

## Next

Completed — gap robustness analysis incorporated into final analysis at `runs/2026-04-17_05-00_014-phase1-analysis-final/`.

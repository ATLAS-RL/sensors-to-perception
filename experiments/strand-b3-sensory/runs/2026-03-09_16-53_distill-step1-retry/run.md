# Distillation Step 1 retry: complete symbolic_baseline (25k, 3 seeds)

| Field   | Value |
|---------|-------|
| Date    | 2026-03-09 |
| Project | exp-2-progressive-sensory-development |
| Status  | submitted |

## Why

Step 1 of the privileged perception experiment (PLAN2) needs to verify that the symbolic >> pixel performance gap exists. Pixel baseline is already complete (3/3 seeds); only the symbolic baseline remains. This is a retry after the previous submission failed due to Ray runner path bugs. Now using SSH-based dispatch instead.

## What Changed

Since the last run (2026-03-09_10-25):
- Removed Ray runner entirely; using SSH dispatch via `dispatch.py`
- Created new `scripts/run_distill_step1.py` without Ray dependencies
- Added WandB integration to `src/distillation/trainer.py` (per-episode and checkpoint eval logging)
- Updated `src/distillation/runner.py` to pass WandB config to trainer functions
- Set up worker-0 project directory with symlinks and `uv sync`

See `diff.patch` for exact changes.

## Command

```
python scripts/dispatch.py \
  --project exp-2-progressive-sensory-development \
  --workers ivantha-worker-0 \
  --max-per-worker 1 \
  -- .venv/bin/python scripts/run_distill_step1.py experiment.device=cuda
```

- **Raw results**: `tmp/distill_step1/symbolic_baseline/seed_{42,123,456}/results.json`
- **Pixel baseline** (cached): `tmp/distill_step1/pixel_baseline/seed_{42,123,456}/results.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 2 (pixel_baseline, symbolic_baseline) |
| Seeds | 3 [42, 123, 456] |
| Timesteps | 25,000 |
| Max per worker | 1 |
| Workers | ivantha-worker-0 |
| Checkpoint interval | 5,000 |
| Checkpoint eval episodes | 30 |
| Final eval episodes | 100 |
| WandB project | progressive-sensory-dev-exp |
| Device | cuda |

## Results

| Condition | Seeds Done | Success Rate | Avg Reward | Notes |
|-----------|-----------|-------------|------------|-------|
| pixel_baseline | 3/3 | 0.607 +/- 0.162 | 61.0 +/- 42.5 | Cached from prior run |
| symbolic_baseline | 0/3 | -- | -- | Pending |

**Gate**: Pending

## Next

Pending results. If symbolic >> pixel gap confirmed, proceed to Step 2 (add distill_q_values).

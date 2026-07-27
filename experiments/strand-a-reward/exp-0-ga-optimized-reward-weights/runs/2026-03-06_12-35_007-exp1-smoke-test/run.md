# Exp 1 Smoke Test — Cluster Setup & Pipeline Validation

| Field   | Value |
|---------|-------|
| Date    | 2026-03-06 |
| Project | ga-optimized-reward-weights-exp |
| Status  | completed |

## Why

Validate the Ray cluster and experiment pipeline before committing to a full 30-run experiment. This is the first run after fixing several environment issues (missing cv2 dependency, Python version mismatch, wrong worker venv).

## What Changed

- Added `opencv-python-headless>=4.5.0` to `pyproject.toml` (was imported but not declared)
- Recreated local `.venv` with Python 3.11.13 (was 3.13.7, cluster requires 3.11.13)
- Installed `ray[default]` via `--extra distributed` (was not installed locally)
- On worker-0: recreated `.venv` with Python 3.11.13 (was 3.11.14), installed `--extra distributed`
- Restarted Ray worker from `ga-optimized-reward-weights-exp` directory (was running from `psd-exp`)

## Command

```
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp1_comparison.py --ray --gpus-per-task 0.5
```

- **Job ID**: `raysubmit_1WNgXe81sn7nWyz8`
- **Raw results**: `tmp/exp1/<method>/seed_<N>/results.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (GA, Random Search, Bayesian Opt, Hand-tuned, Uniform, Extrinsic-only) |
| Seeds | 5 [42, 123, 456, 789, 1337] |
| Episodes per eval | 50 |
| Eval episodes | 80 |
| Max steps/episode | 500 |
| GPUs per task | 0.5 |
| GA config | pop=12, elite=2, gen=8, cx=0.7, mut=0.3 |

## Results

GA seed 42, generation 1 (of 8):
- Best fitness: **0.7999** (well above 0.5 threshold)
- Average fitness: 0.7032
- Population diversity: 0.5785

Pipeline validated: Craftax environment loads, DQN training runs on worker GPU, fitness evaluations return plausible values.

**Gate**: **GO** — fitness 0.7999 >> 0.5 threshold. Pipeline works end-to-end.

## Next

Let the full experiment (6 methods × 5 seeds = 30 runs) complete for Phase 1 analysis. Same job continues running.

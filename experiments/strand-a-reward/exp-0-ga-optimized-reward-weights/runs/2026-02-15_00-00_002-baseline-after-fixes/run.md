# Baseline After Fixes

| Field   | Value |
|---------|-------|
| Date    | 2026-02-15 |
| Project | ga-optimized-reward-weights-exp |
| Status  | completed |

## Why

Verify that the critical fixes from Run 001 (success metric, fitness normalization, DQN hyperparameters) actually improve baseline performance before proceeding to GA optimization.

## What Changed

Applied all fixes from Run 001: cumulative achievement tracking, sigmoid fitness mapping, survival rate fallback for efficiency, faster DQN hyperparameters, and updated GA config.

## Command

Not recorded.

## Configuration

| Parameter | Value |
|-----------|-------|
| Timesteps | 50K |
| Config | Updated configs with all Run 001 fixes |

## Results

| Metric | Value |
|--------|-------|
| Success rate | 69.8% |
| Avg reward | -10.37 |
| Total episodes | 324 |
| Runtime | ~3.75 min |
| Training loss | 2.0-3.0 (noisy) |

Key findings:
- Success fix is working -- agents achieve things (collect wood, stone, etc.) in ~70% of episodes
- Reward still noisy (range: -187 to +168), likely from large intrinsic reward variance
- DQN learning is visible but reward signal needs stabilization

**Gate**: GO -- 69.8% success rate confirms fixes are working. Pipeline is ready for GA experiments.

## Next

Run 003: test GA to verify chromosomes can differentiate with the fixed fitness function.

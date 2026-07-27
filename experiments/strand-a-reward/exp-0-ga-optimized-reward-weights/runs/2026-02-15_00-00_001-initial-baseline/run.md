# Initial Baseline Assessment (Before Fixes)

| Field   | Value |
|---------|-------|
| Date    | 2026-02-15 |
| Project | ga-optimized-reward-weights-exp |
| Status  | completed |

## Why

Understand current performance with default settings before any fixes. Needed a diagnostic baseline to identify issues in the pipeline before running GA optimization.

## What Changed

Nothing changed -- this was a diagnostic run to measure the existing system. It revealed critical bugs: the success metric only checked the last step of an episode, the fitness function always returned ~0 due to clipped negative rewards, and DQN hyperparameters were too slow for short GA evaluations.

## Command

Not recorded.

## Configuration

| Parameter | Value |
|-----------|-------|
| Timesteps | 50K |
| Config | Default configs |

## Results

| Metric | Value |
|--------|-------|
| Success rate | 0.0% (BROKEN) |
| Avg reward | -2.74 |
| Total episodes | 324 |
| Runtime | ~3.5 min |

Issues found:
1. **Success metric bug**: `success` in `craftax_wrapper.py` only checked if a new achievement happened on the last step of the episode.
2. **Fitness function always ~0**: With 0% success, efficiency=0, and reward normalization clipping negatives to 0, all chromosomes got identical fitness.
3. **Hyperparameters too slow**: epsilon_decay_steps=40K, buffer_size=50K were too large for short GA evaluations (~7.5K-15K steps per chromosome).

Fixes applied after this run:
- Track cumulative `_episode_achievements_gained` across the episode
- Use sigmoid fitness mapping `1/(1+exp(-r/50))` instead of clipping
- Efficiency fallback using survival rate when no successes
- Faster DQN hyperparameters (256->128 hidden, LR 3e-4, epsilon decay 10K, buffer 20K)
- GA config: population 12, generations 30, tournament_size 3

**Gate**: PIVOT -- pipeline was broken; critical fixes required before any GA experiments could proceed.

## Next

Run 002: verify that fixes resolve the issues and produce meaningful success rates.

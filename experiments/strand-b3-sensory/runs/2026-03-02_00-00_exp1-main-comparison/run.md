# Experiment 1: Main Comparison (Partial)

| Field   | Value |
|---------|-------|
| Date    | 2026-03-02 |
| Project | exp-2-progressive-sensory-development |
| Status  | partial |

## Why

The central experiment from PLAN.md: 8 conditions x 10 seeds comparing full perception, fixed degradation, and various curriculum schedules at 100k timesteps. Launched after the Phase 0-3 progressive validation identified ultra-early clearing as the most promising approach.

## What Changed

Full PLAN.md Experiment 1 design with 8 conditions. Submitted via Ray with --gpus-per-task 0.5 (2 runs per GPU).

## Command

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_exp1_comparison.py --ray --gpus-per-task 0.5
```

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 8 (Full Perception, Fixed Mild, Fixed Heavy, Linear Development, Inverse Development, Early Clearing, Mid Clearing, Late Clearing) |
| Seeds | 10 (42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999) |
| Timesteps | 100,000 |
| Evaluation episodes | 100 |
| Checkpoint eval | 30 episodes every 10k steps |
| Total runs planned | 80 |
| Device | CUDA (RTX 3090, 0.5 GPU per task) |

## Results

Run was interrupted by SIGTERM after completing 22/80 tasks. 16 tasks were cached from a prior run; 6 new tasks completed before termination.

### Completion Status

| Condition | Seeds Completed | Total Expected |
|-----------|:-:|:-:|
| full_perception | 10/10 | 10 |
| fixed_mild | 10/10 | 10 |
| fixed_heavy | 2/10 | 10 |
| linear_development | 0/10 | 10 |
| inverse_development | 0/10 | 10 |
| early_clearing | 0/10 | 10 |
| mid_clearing | 0/10 | 10 |
| late_clearing | 0/10 | 10 |

### Completed Results (from exp1.log)

fixed_mild seeds completed with success rates:
- seed 3141: 70.0%
- seed 4242: 82.0%
- seed 9999: 68.0%
- seed 5678: 48.0%

fixed_heavy seeds completed:
- seed 42: 72.0%
- seed 123: 81.0%

**Gate**: N/A — run interrupted. Full perception and fixed mild are complete; remaining 58 tasks would resume on re-run due to built-in resumability.

## Next

Run was not resumed. Results from full_perception and fixed_mild conditions could serve as baselines for future experiments.

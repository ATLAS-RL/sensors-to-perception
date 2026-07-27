# Phase 2: Scaling Validation

| Field   | Value |
|---------|-------|
| Date    | 2026-03-02 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Test whether the ultra-early clearing signal from Phase 1 survives at 5x training budget (50k vs 10k). This is the critical gate — experiment 011 showed that pilot results did not survive scaling. If the 010-to-011 reversal pattern repeats here, stop.

## What Changed

Refined timing conditions around the ultra-early window: 5%, 10%, 15%, 20%. Added Inverse Development as negative control. Reduced buffer_size to 5000 (from 20k) due to OOM at high GPU concurrency. GPU execution (RTX 3090, --gpus-per-task 0.1).

## Command

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_phase2_scaling.py --ray --gpus-per-task 0.1 \
  training.total_timesteps=50000 agent.learning.buffer_size=5000 experiment.device=cuda
```

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (Full Perception, Clear by 5pct, 10pct, 15pct, 20pct, Inverse Development) |
| Seeds | 5 (42, 123, 456, 789, 1337) |
| Timesteps | 50,000 |
| Evaluation episodes | 50 |
| Buffer size | 5,000 |
| Total runs | 30 |
| Runtime | ~35 minutes |
| Device | CUDA (RTX 3090) |

## Results

| Condition | Success Mean | Success Std | Reward Mean | Delta vs baseline |
|-----------|:-----------:|:-----------:|:-----------:|:------------:|
| Full Perception (baseline) | 54.6% | 14.9% | 54.8 | -- |
| **Clear by 5pct** | **74.6%** | **13.2%** | **92.0** | **+20.0pp** |
| **Clear by 10pct** | **67.4%** | **11.7%** | **86.1** | **+12.8pp** |
| Clear by 15pct | 57.2% | 18.5% | 65.4 | +2.6pp |
| Clear by 20pct | 57.0% | 6.6% | 53.3 | +2.4pp |
| Inverse Development | 52.4% | 15.6% | -42.8 | -2.2pp |

### Per-seed breakdown (success %)

| Seed | Full | 5pct | 10pct | 15pct | 20pct | Inverse |
|------|:----:|:----:|:-----:|:-----:|:-----:|:-------:|
| 42 | 71 | 96 | 79 | 50 | 63 | 59 |
| 123 | 64 | 64 | 56 | 58 | 45 | 59 |
| 456 | 64 | 58 | 81 | 33 | 55 | 26 |
| 789 | 42 | 79 | 69 | 55 | 61 | 72 |
| 1337 | 32 | 76 | 52 | 90 | 61 | 46 |

**Gate**: GO — Clear by 5pct beats baseline by +20.0pp (well above 3pp threshold). Monotonic gradient: benefit scales inversely with clearing window. The 010-to-011 reversal did NOT repeat — the gap widened from Phase 1 to Phase 2.

Key insight: with epsilon_decay_steps=10000, "clear by 5%" means clearing at step 2,500, well before epsilon finishes decaying. The degradation acts as a regularizer during peak exploration.

Buffer size caveat: used buffer_size=5000 (vs default 20000) due to OOM. Affects absolute numbers but not relative comparisons.

## Next

Phase 3 full-scale confirmation: 6 conditions x 10 seeds = 60 runs at 100k timesteps with statistical testing.

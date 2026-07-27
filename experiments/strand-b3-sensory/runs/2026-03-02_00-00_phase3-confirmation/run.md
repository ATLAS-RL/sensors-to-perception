# Phase 3: Full-Scale Confirmation

| Field   | Value |
|---------|-------|
| Date    | 2026-03-02 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Publication-quality run to confirm Phase 2's +20pp advantage for ultra-early clearing (5%) at 100k timesteps with 10 seeds and full statistical testing. The critical question: does the benefit survive doubling the training budget from 50k to 100k?

## What Changed

Doubled training to 100k timesteps. Full 10-seed evaluation. Kept buffer_size=5000 for consistency with Phase 2.

## Command

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_phase3_confirmation.py --ray --gpus-per-task 0.1 --cpus-per-task 2 \
  --best-timing 0.05 --second-timing 0.10 \
  training.total_timesteps=100000 agent.learning.buffer_size=5000 experiment.device=cuda
```

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (Full Perception, Clear by 5pct, Clear by 10pct, Clear by 15pct, Clear by 20pct, Inverse Development) |
| Seeds | 10 (42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999) |
| Timesteps | 100,000 |
| Evaluation episodes | 100 |
| Buffer size | 5,000 |
| Total runs | 60 |
| Device | CUDA (RTX 3090) |

## Results

Full Perception rose to 78.2% while Clear by 5pct dropped to 67.5%. The Phase 2 advantage **reversed** — the same pattern as the 010-to-011 reversal.

**Gate**: STOP / REVERSAL — the curriculum benefit is transient and disappears with longer training. The clearing fraction is relative to total training length, but learning dynamics (epsilon decay, replay buffer turnover) operate on absolute step counts.

### Root Cause Analysis (from PLAN2.md)

With `early_clearing(0.05)`, the absolute clearing step scales linearly with training length:

| | 50k total | 100k total |
|---|:---:|:---:|
| Full clear | step ~2,500 | step ~5,000 |

At 100k total, the agent spends 5,000 steps (half the exploration phase) training on heavily degraded observations. Those warped early weights take time to recover. At 50k the same fraction meant only 2,500 degraded steps — short enough for recovery.

Contributing factor: small buffer (5000) may have disproportionately benefited curriculum conditions at 50k but not at 100k.

## Next

PLAN2.md proposed diagnostic steps: (1) absolute clearing times, (2) intensity sweep, (3) buffer confound check. Then pivoted to Experiment 1 main comparison with the full PLAN.md design.

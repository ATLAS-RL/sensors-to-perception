# PLAN2 Distillation Experiment — Steps 1 & 2

**Date:** 2026-03-09
**Worker:** worker-0 (CPU, JAX on CPU)
**Plan:** PLAN2 — Privileged Perception: Scaffolding Visual RL with Symbolic Knowledge
**Status:** STOPPED — Step 1 gate decision = STOP

## Overview

Ran Steps 1 and 2 of the PLAN2 distillation experiment. Step 1 compared pixel_baseline vs symbolic_baseline over 25,000 timesteps with 3 seeds each. Step 2 was pipelined to start early (training teachers + re-running conditions) but was stopped at ~60% progress after Step 1 results showed symbolic_baseline underperforming pixel_baseline.

## Configuration

- **Timesteps per condition:** 25,000
- **Seeds:** 42, 123, 456
- **Eval episodes:** 100
- **Checkpoint eval interval:** every 5,000 steps (30 episodes each)
- **Environment:** Craftax (JAX-based, run on CPU)
- **Agent:** DistillationDQNAgent (Double DQN, dueling architecture)
- **Speed:** ~6 it/s per process on CPU

## Step 1 Results (COMPLETE)

**Gate decision: STOP** — Symbolic baseline (38.3%) underperforms pixel baseline (60.7%) by 22.3pp.

### Pixel Baseline

| Seed | Eval Success | Eval Reward | Train Success |
|------|-------------|-------------|---------------|
| 42   | 69.0%       | 91.8        | 65.7%         |
| 123  | 38.0%       | 0.9         | 64.3%         |
| 456  | 75.0%       | 90.3        | 77.0%         |
| **Mean** | **60.7%** | **61.0**    | **69.0%**     |

### Symbolic Baseline

| Seed | Eval Success | Eval Reward | Train Success |
|------|-------------|-------------|---------------|
| 42   | 51.0%       | 58.1        | 62.0%         |
| 123  | 27.0%       | 26.1        | 66.3%         |
| 456  | 37.0%       | 49.9        | 63.4%         |
| **Mean** | **38.3%** | **44.7**    | **63.9%**     |

### Key Finding: Performance Collapse

Symbolic baseline showed high success (~70-82%) during mid-training checkpoint evaluations but collapsed to 38.3% at final evaluation. Train success rates (62-66%) were comparable to pixel baseline, suggesting the symbolic agent overfits to training conditions and fails to generalize at eval time.

## Step 2 Partial Results (STOPPED at ~60%)

Step 2 was pipelined to run concurrently. Teachers were trained and saved, pixel_baseline was cached from Step 1. Symbolic_baseline was ~60% through training when stopped.

### Teachers

All 3 teacher models saved (~20MB each):
- `tmp/distill_step2/teachers/seed_42/teacher.pt`
- `tmp/distill_step2/teachers/seed_123/teacher.pt`
- `tmp/distill_step2/teachers/seed_456/teacher.pt`

### Pixel Baseline (cached from previous run)

| Seed | Eval Success | Eval Reward |
|------|-------------|-------------|
| 42   | 85.0%       | 109.1       |
| 123  | 43.0%       | 8.9         |
| 456  | 64.0%       | 69.2        |
| **Mean** | **64.0%** | **62.4**    |

### Symbolic Baseline (STOPPED at ~60%)

Last progress before kill:
- seed_42: 60% (15000/25000), ep=98, running_suc=71%
- seed_123: 60% (15000/25000), ep=97, running_suc=71%
- seed_456: 60% (15000/25000), ep=95, running_suc=66%

No final evaluation completed — results not available.

### distill_q_values

Not started (would have been next after symbolic_baseline).

## Technical Notes

- **GPU vs CPU:** Tested JAX on GPU (CUDA) — achieved ~5.5 it/s vs ~8.5 it/s on CPU. Craftax's per-step computation is too lightweight for GPU acceleration overhead. Reverted to CPU.
- **Pipe deadlock:** dispatch.py's `subprocess.PIPE` + tqdm's `\r` output causes readline() blocking. Worked around by using `nohup` with log files directly on worker.
- **Parallelization:** Ran 6 processes simultaneously (3 Step 1 seeds + 3 Step 2 seeds) to maximize worker utilization.

## Code Changes

See `diff.patch` for full changes. Key modifications:
- `scripts/run_distill_step1.py` — New Step 1 runner with per-seed CLI support
- `scripts/run_distill_step2.py` — New Step 2 runner with per-seed CLI support
- `src/distillation/trainer.py` — Added WandB integration
- `src/distillation/runner.py` — Added WandB config passthrough

## Files

- `results/step1_pixel_baseline/` — 3 seeds, complete results.json
- `results/step1_symbolic_baseline/` — 3 seeds, complete results.json
- `results/step2_pixel_baseline_cached/` — 3 seeds, cached from previous run
- `diff.patch` — Code changes

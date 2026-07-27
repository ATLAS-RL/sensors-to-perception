# Phase 1: Exp1 v2 — Full 6-Method × 5-Seed Comparison at 100 Episodes

| Field   | Value |
|---------|-------|
| Date    | 2026-03-08 |
| Project | ga-optimized-reward-weights-exp |
| Status  | partial |

## Why

Phase 0 diagnostic (run 010) confirmed GA goes from 4th to 1st when training is doubled from 50 to 100 episodes. GA (0.8216) > RS (0.8172) > Extrinsic-only (0.8120) at 100 episodes, single seed.

This phase runs the full 6-method × 5-seed comparison at 100 episodes to determine if GA's advantage holds across seeds and against Bayesian Optimization (which topped exp1).

## What Changed

- Updated `exp1_v2.yaml`: episodes 200→100, epsilon_decay 25000→15000, buffer 50000→30000 (matching Phase 0 validated settings)
- Using `--gpus-per-task 0.25` for 4 concurrent evals (up from 2 in Phase 0)

## Command

```
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python \
  scripts/run_exp1_v2.py --ray --gpus-per-task 0.25
```

- **Job ID (original)**: `raysubmit_bANVQY96V5pdTND4` (died due to head node raylet crash)
- **Job ID (resumed)**: `raysubmit_ymHCKYPBWaAraB9q`
- **Raw results**: `tmp/exp1_v2/<method>/seed_<N>/results.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (GA, Random Search, Bayesian Opt, Hand-tuned, Uniform, Extrinsic-only) |
| Seeds | 5 [42, 123, 456, 789, 1337] |
| Episodes per eval | 100 (~50k steps) |
| Eval episodes | 80 |
| Max steps/episode | 500 |
| GPUs per task | 0.25 (4 concurrent evals) |
| GA config | pop=12, elite=2, gen=8, cx=0.7, mut=0.3, sigma=0.1 |
| RS/BO evaluations | 92 |
| Agent overrides | epsilon_decay=15000, buffer=30000 |

### Estimated Time

- GA: 5 seeds × ~78 min ≈ 6.5 hrs (but 4 concurrent evals → ~40 min/seed)
- RS: 5 seeds × ~88 min ≈ 7.3 hrs
- BO: 5 seeds × ~88 min ≈ 7.3 hrs
- Fixed methods: 15 evals × ~1 min ≈ 15 min
- **Sequential total**: ~22 hrs (methods run sequentially, seeds sequentially)

## Progress Log

| Timestamp | Phase | Status | Notes |
|-----------|-------|--------|-------|
| 22:40 | Job start | Workers initializing | Runtime env setup, 4 concurrent evals on worker-0 |
| 22:51 | GA seed 42 | Gen 1/8 | best=0.7912, avg=0.6991, diversity=0.469 |
| 23:01 | GA seed 42 | Gen 3/8 | best=0.8193 (plateau starts), diversity=0.334 |
| 23:41 | GA seed 42 | Gen 6/8 | best=0.8193, diversity collapsed to 0.181 |
| 00:00 | GA seed 42 | **Complete** | gen_best=0.8193, **re-eval=0.7475**, wall=78 min |
| 00:10 | GA seed 123 | Gen 1/8 | best=0.7174, diversity=0.617 (higher initial diversity) |
| 01:10 | GA seed 123 | Gen 7/8 | best=0.8113 (late breakthrough at gen 7) |
| 01:20 | GA seed 123 | **Complete** | gen_best=0.8132, **re-eval=0.7268**, wall=80 min |
| 01:20 | GA seed 456 | Started | — |
| 01:31 | GA seed 456 | Gen 1/8 | best=0.7807, avg=0.6775, diversity=0.518 |
| 01:41 | GA seed 456 | Gen 2/8 | best=0.7807, avg=0.6678, diversity=0.526 |

### Checkpoint @ 01:50 UTC (2 of 5 GA seeds complete)

**Concern: GA re-eval scores are significantly lower than expected.**

| Metric | Phase 0 Diagnostic (seed 42) | Exp1_v2 (seed 42) | Exp1_v2 (seed 123) |
|--------|-------|---------|---------|
| Optimization best | 0.8241 | 0.8193 | 0.8132 |
| Re-evaluation | **0.8216** | **0.7475** | **0.7268** |
| Opt-to-reeval gap | 0.0025 | **0.0718** | **0.0864** |

The optimization-phase fitness is comparable across runs (~0.82), but the re-evaluation drops by ~0.07-0.09 in exp1_v2 vs only 0.003 in Phase 0 diagnostic. Possible causes:
1. **GPU contention**: 0.25 GPUs/task (4 concurrent) vs 0.5 (2 concurrent) in Phase 0 — but re-eval runs as a single task, so this shouldn't matter.
2. **Training variance**: Re-evaluation trains a fresh agent. With 100 episodes, single-run variance is high. The diagnostic's 0.8216 may have been a lucky draw.
3. **RNG state divergence**: Different concurrency patterns shift RNG state before re-eval.

For reference, original exp1 (50 episodes) GA re-evals ranged 0.7879-0.8142 (mean 0.8029). The v2 scores (0.7475, 0.7268) are substantially below this, which is unexpected given double the training episodes.

**Decision: Let it run.** We need all 5 GA seeds to assess whether this is bad luck on 2 seeds or a systematic issue. RS and BO may show similar re-eval drops.

### Job Crash @ ~21:05 UTC

The original job (`raysubmit_bANVQY96V5pdTND4`) died when the head node's raylet process crashed. Root cause: likely resource contention from another job (`raysubmit_mj3hSKcuJSHppLd1`, exp-2-progressive-sensory-development) submitted at 21:04 UTC requesting 0.5 GPU while our job was running at 0.25 GPU/task.

The head node's raylet and dashboard agent died, killing both job drivers. GPU was idle after the crash.

**Recovery**: Restarted Ray cluster (head + worker). Copied GA seeds 42 and 123 results from old Ray package directory to project `tmp/exp1_v2/`. Resubmitted as `raysubmit_ymHCKYPBWaAraB9q` at 22:35 UTC. Seeds 42 and 123 loaded from cache, seed 456 restarted from scratch.

## Results

_Pending — GA 2/5 seeds complete, then RS, BO, and fixed methods remaining._

| Rank | Method | Mean +/- Std | Seeds |
|------|--------|-----------|-------|

**Gate**: Is GA top-2? Does it separate from extrinsic-only?

## Next

_Pending._

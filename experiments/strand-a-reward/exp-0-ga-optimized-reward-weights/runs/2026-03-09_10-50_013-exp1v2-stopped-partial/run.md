# Exp1 v2 — Stopped Partial Results (GA Complete, RS 3/5)

| Field   | Value |
|---------|-------|
| Date    | 2026-03-09 |
| Project | ga-optimized-reward-weights-exp |
| Status  | partial |
| Parent  | 012-exp1v2-resume |

## Why

Run 012 was manually stopped at 10:49 UTC after completing all 5 GA seeds and 3 of 5 Random Search seeds. The remaining methods (RS seeds 789/1337, Bayesian Optimization, Hand-tuned, Uniform, Extrinsic-only) were not evaluated. This entry logs the partial results collected so far.

## What Changed

No code changes from run 012. Batch-parallel chromosome evaluation was active, pinned to worker-0 (192.168.1.134) via `--node-ip`.

## Command

Inherited from run 012:

```
cd /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python \
  scripts/run_exp1_v2.py --ray --gpus-per-task 0.25 --node-ip 192.168.1.134
```

- **Job ID**: `raysubmit_aYxYWh8FzK36L2bi` (stopped at 10:49 UTC)
- **Raw results**: `tmp/exp1_v2/<method>/seed_<N>/results.json`

## Configuration

Same as run 011. See that entry for full configuration table.

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (GA, Random Search, Bayesian Opt, Hand-tuned, Uniform, Extrinsic-only) |
| Seeds | 5 [42, 123, 456, 789, 1337] |
| Episodes per eval | 100 (~50k steps) |
| Eval episodes | 80 |
| Max steps/episode | 500 |
| GPUs per task | 0.25 |
| GA config | pop=12, elite=2, gen=8, cx=0.7, mut=0.3, sigma=0.1 |
| RS/BO evaluations | 92 |

## Results

### Completion Status

| Method | Seeds Completed | Seeds Remaining |
|--------|----------------|-----------------|
| GA | 5/5 (42, 123, 456, 789, 1337) | — |
| Random Search | 3/5 (42, 123, 456) | 789, 1337 |
| Bayesian Opt | 0/5 | all |
| Hand-tuned | 0/5 | all |
| Uniform | 0/5 | all |
| Extrinsic-only | 0/5 | all |
| **Total** | **8/30** | **22** |

### GA Results (5/5 seeds complete)

| Seed | Opt Best | Re-eval Score | Success Rate | Efficiency | Opt→Re-eval Gap |
|------|----------|---------------|--------------|------------|-----------------|
| 42 | 0.8193 | 0.7475 | 0.8250 | 0.8832 | 0.0718 |
| 123 | 0.8132 | 0.7268 | 0.7875 | 0.8650 | 0.0864 |
| 456 | 0.7812 | 0.7321 | 0.7750 | 0.8998 | 0.0491 |
| 789 | 0.8235 | 0.7949 | 0.9500 | 0.8658 | 0.0286 |
| 1337 | 0.8254 | 0.7488 | 0.8375 | 0.8757 | 0.0766 |
| **Mean** | **0.8125** | **0.7500 ± 0.0269** | **0.8350** | **0.8779** | **0.0625** |

#### GA Best Weights per Seed

| Seed | curiosity | exploration | skill_completion | death_penalty | action_entropy |
|------|-----------|-------------|------------------|---------------|----------------|
| 42 | 0.496 | 0.140 | 2.262 | 6.857 | 0.055 |
| 123 | 0.653 | 0.256 | 3.216 | 0.247 | 0.036 |
| 456 | 0.819 | 0.423 | 4.577 | 8.649 | 0.048 |
| 789 | 0.000 | 0.225 | 2.245 | 4.678 | 0.041 |
| 1337 | 0.942 | 0.348 | 4.032 | 6.916 | 0.024 |

### Random Search Results (3/5 seeds complete)

| Seed | Re-eval Score | Success Rate | Efficiency |
|------|---------------|--------------|------------|
| 42 | 0.8233 | 0.9875 | 0.9095 |
| 123 | 0.8113 | 0.9750 | 0.8873 |
| 456 | 0.8186 | 1.0000 | 0.8788 |
| **Mean** | **0.8177 ± 0.0061** | **0.9875** | **0.8919** |

#### RS Best Weights per Seed

| Seed | curiosity | exploration | skill_completion | death_penalty | action_entropy |
|------|-----------|-------------|------------------|---------------|----------------|
| 42 | 0.083 | 0.346 | 2.572 | 5.828 | 0.054 |
| 123 | 0.000 | 0.332 | 2.431 | 7.426 | 0.004 |
| 456 | 0.435 | 0.400 | 3.282 | 5.656 | 0.009 |

### Preliminary Comparison (incomplete — RS has only 3 seeds)

| Rank | Method | Mean Re-eval ± Std | n |
|------|--------|-------------------|---|
| 1 | Random Search | 0.8177 ± 0.0061 | 3 |
| 2 | GA | 0.7500 ± 0.0269 | 5 |

## Analysis

### Key Observations

1. **RS outperforms GA by a significant margin** (0.8177 vs 0.7500, Δ = 0.068). Even the worst RS seed (0.8113) exceeds the best GA seed (0.7949).

2. **GA suffers from large optimization-to-re-evaluation gaps** (mean 0.0625). This suggests GA is overfitting to specific training trajectories during the optimization phase. The evolved weights work well for the specific agent run they were evaluated on, but generalize poorly when a fresh agent is trained with the same weights.

3. **RS shows minimal variance** (std = 0.0061 across 3 seeds) compared to GA (std = 0.0269 across 5 seeds), suggesting RS finds more robust weight configurations.

4. **GA weight solutions show high variability across seeds** — especially `death_penalty_scale` (0.247–8.649) and `curiosity_weight` (0.000–0.942), indicating the GA converges to different local optima depending on the seed.

5. **RS best weights converge on common patterns**: low curiosity (0.000–0.435), moderate exploration (0.332–0.400), moderate skill completion (2.4–3.3), moderate-high death penalty (5.6–7.4), low action entropy (0.004–0.054).

### Caveats

- RS has only 3/5 seeds — the comparison is preliminary
- Missing methods (BO, Hand-tuned, Uniform, Extrinsic-only) may change rankings
- The GA overfitting issue may warrant investigation into whether re-evaluation uses different RNG seeds or different training dynamics

**Gate**: INCOMPLETE — need remaining RS seeds and BO results to make a definitive comparison. Early signal is that GA underperforms RS due to overfitting.

## Next

Resume the experiment to complete RS (2 remaining seeds), BO (5 seeds), and fixed methods (15 evals). If the GA overfitting pattern persists, investigate the re-evaluation protocol.

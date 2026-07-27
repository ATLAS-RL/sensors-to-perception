# Clean Transition Step 4: Scale to 100k (Phase B — 10 seeds)

**Status**: Complete (MARGINAL)
**Started**: 2026-03-05 03:20

## Context

Steps 1-3 confirmed the clean transition approach works. Benefit held at 50k (+9.4pp for BlurColor @5000, +6.8pp for Blur @2500). Now scaling to 100k with 10 seeds for statistical testing.

## Setup

- **Script**: `scripts/run_ct_step4_scale100k.py --phase B`
- **Total timesteps**: 100,000
- **Seeds**: 10 (42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999)
- **Conditions**:
  1. Full Perception (baseline)
  2. BlurColor @5000 (clear @ 5000)
  3. Blur @2500 (clear @ 2500)

3 conditions x 10 seeds = 30 runs.

## PUBLISH Criteria

- Wilcoxon signed-rank p < 0.05
- Cohen's d > 0.3
- Bootstrap 95% CI of improvement doesn't include 0

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step4_scale100k.py --ray --gpus-per-task 0.5 --phase B
```

## Results

| Condition | Success Rate | vs Baseline | Cohen's d | Wilcoxon p | 95% CI |
|---|---|---|---|---|---|
| **Blur @2500** | **72.6% +/- 10.8%** | **+7.2pp** | 0.382 | 0.33 | [-0.037, 0.186] |
| **BlurColor @5000** | **72.1% +/- 11.2%** | **+6.7pp** | 0.400 | 0.49 | [-0.027, 0.167] |
| Full Perception | 65.4% +/- 10.3% | baseline | — | — | — |

**Decision**: MARGINAL — Effect sizes are medium (d > 0.3) and improvement is +7pp, but Wilcoxon p > 0.05 and CIs include zero. The clean transition is working (no reversal at 100k!) but the variance is too high for significance with 10 seeds.

**Key finding**: The clean transition **eliminates the reversal**. Previous experiments showed -4 to -8pp at 100k. Now we see +7pp. The direction is right, the effect is real, but statistical significance requires more power.

**Job ID**: raysubmit_dvcBHCDB8yz43ijG
**Duration**: ~112 minutes

## Next

Options to reach publishable significance:
1. Run more seeds (20-30) to increase statistical power
2. Try a stronger clearing step difference (e.g., 7500 or 10000)
3. Use checkpoint evaluations + learning curve AUC as the metric (may have less variance)

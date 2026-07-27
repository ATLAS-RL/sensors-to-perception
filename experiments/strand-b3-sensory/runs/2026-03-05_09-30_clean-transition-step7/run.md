# Clean Transition Step 7: Multi-Dimensional Reversal Demonstration

**Status**: Complete (NOT PUBLISHABLE)
**Started**: 2026-03-05 09:30

## Context

Step 6 showed that blur-only degradation does NOT trigger a reversal at 100k — too mild. The original reversal was observed with multi-dimensional degradation (blur + resolution + FOV + color). This experiment uses `absolute_clearing("mild")` which degrades all 4 sensory dimensions.

The publishable story: naive multi-dimensional sensory curriculum reverses at long training, but clean transition (buffer clear + reward reset) prevents the reversal.

## Setup

- **Script**: `scripts/run_ct_step7_multidim_reversal.py`
- **Total timesteps**: 100,000
- **Seeds**: 20
- **Clearing step**: 2500
- **Conditions**:
  1. Full Perception (baseline)
  2. Mild @2500 — Naive transition (NO cleaning)
  3. Mild @2500 — Buffer clear only
  4. Mild @2500 — Full clean (buffer + reward reset)

4 conditions x 20 seeds = 80 runs.

## PUBLISH Criteria

PRIMARY: Paired Wilcoxon p < 0.05 for condition 4 vs condition 2, Cohen's d > 0.3.
SECONDARY: Naive (condition 2) worse than baseline (condition 1) — reversal confirmed.

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step7_multidim_reversal.py --ray --gpus-per-task 0.5
```

## Results

| Condition | Success Rate | vs Baseline | Cohen's d | Wilcoxon p |
|---|---|---|---|---|
| Full Perception | 74.1% +/- 8.4% | baseline | — | — |
| Mild @2500 Full Clean | 72.3% +/- 8.3% | -1.7pp | -0.149 | 0.626 |
| Mild @2500 Naive | 70.3% +/- 9.4% | -3.8pp | -0.248 | 0.157 |
| Mild @2500 Buffer Only | 70.0% +/- 12.1% | -4.0pp | -0.249 | 0.878 |

**Key findings**:
1. Multi-dimensional naive transition shows reversal direction (-3.8pp) but not significant
2. Buffer clearing alone is INEFFECTIVE (-4.0pp, same as naive)
3. Clean transition partially reduces reversal (from -3.8pp to -1.7pp) but not fully
4. Full Clean vs Naive: +2.1pp, p=0.433 — not publishable

**Insight**: The effect is a learning speed advantage, not final performance. Need AUC metric.

**Job ID**: raysubmit_DLeLzFRvddA6bBgX
**Duration**: ~5 hours

## Next

Step 8: Learning Speed Analysis using AUC of learning curve as primary metric (30 seeds).

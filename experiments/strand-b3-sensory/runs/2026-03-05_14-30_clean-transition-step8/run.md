# Clean Transition Step 8: Learning Speed Analysis via AUC

**Status**: Complete
**Started**: 2026-03-05 14:30

## Context

Steps 4-7 showed that sensory curriculum accelerates early learning but the advantage fades at 100k as baseline catches up. Final success rate is the wrong metric — it misses the speed advantage. This experiment uses Area Under the Learning Curve (AUC) of checkpoint evaluations as the primary metric.

Key findings motivating this design:
- Effect at 25k: +10-15pp (strong)
- Effect at 50k: +7pp (moderate)
- Effect at 100k: +2-5pp (noisy, not significant)
- The curriculum helps agents learn FASTER, not better
- AUC captures cumulative advantage across all checkpoints

## Setup

- **Script**: `scripts/run_ct_step8_learning_speed.py`
- **Total timesteps**: 100,000
- **Checkpoint interval**: 10,000 (10 checkpoints)
- **Seeds**: 30
- **Conditions**:
  1. Full Perception (baseline)
  2. Blur @2500 Clean (blur-only, best single-dim from Steps 4-5)
  3. Mild @2500 Clean (multi-dimensional, from Step 7)

3 conditions x 30 seeds = 90 runs.

## PUBLISH Criteria

- PRIMARY: AUC Wilcoxon p < 0.05, Cohen's d > 0.3
- SECONDARY: Per-checkpoint analysis showing at which timescales the advantage is significant

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step8_learning_speed.py --ray --gpus-per-task 0.5
```

## Results

### Blur @2500 Clean vs Full Perception (n=30 paired seeds) — PRIMARY

| Metric | FP | Blur @2500 Clean | Diff | Cohen's d | Wilcoxon p |
|---|---|---|---|---|---|
| AUC | 0.6505 ± 0.0736 | 0.6536 ± 0.0675 | +0.0031 | 0.035 | 0.3749 |
| Final success | 70.7% | 73.0% | +2.3pp | 0.163 | 0.1573 |

**AUC: NOT PUBLISHABLE** (d=0.035, p=0.375)

Per-checkpoint (Blur - FP):
- 10k: +9.1% p=0.023 **
- 20k: +1.0% p=0.414
- 30k: -2.4% p=0.745
- 40k-100k: no significant difference

### Mild @2500 Clean vs Full Perception (n=30 paired seeds)

| Metric | FP | Mild @2500 Clean | Diff | Cohen's d | Wilcoxon p |
|---|---|---|---|---|---|
| AUC | 0.6505 ± 0.0736 | 0.6098 ± 0.1101 | -0.041 | -0.387 | 0.9679 |
| Final success | 70.7% | 69.5% | -1.1pp | -0.080 | 0.5940 |

**AUC: NOT PUBLISHABLE** — Mild actually *hurts* (negative AUC, d=-0.387)

Per-checkpoint (Mild - FP):
- 10k: +4.2% p=0.142
- 20k: -8.4% p=0.960
- 30k: -13.4% p=0.993
- 40k: -6.2% p=0.920
- 50k-100k: gradually recovers, no significant difference

**Key insight**: Multi-dimensional degradation (mild = blur+resolution+FOV+color) causes lasting harm — the agent underperforms the baseline for most of training (20k-70k). Only blur-only shows a brief early boost. This contrasts with blur-only which washes out gracefully.

**Job ID 1**: raysubmit_DDtzQCpg92UFvCEC (stuck at 39/90 due to worker disk full, stopped)
**Job ID 2**: raysubmit_sQgSF2WYQ8Yw6ngW (resumed with 39 cached, completed all 90/90)

## Summary

- **Blur @2500 Clean**: Brief early advantage at 10k checkpoint (+9.1pp, p=0.023), washes out completely by 30k
- **Mild @2500 Clean**: Multi-dimensional degradation actively harms learning for most of 100k training
- **Neither condition is publishable at 100k** by any metric (AUC, final, per-checkpoint)
- The AUC metric cannot rescue the result because the early advantage is narrow and late-training noise dominates

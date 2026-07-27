# Clean Transition Step 10: 50k Confirmation (30 seeds)

**Status**: Complete
**Started**: 2026-03-05 19:15

## Context

Step 3 showed +7-9pp advantage at 50k with 5 seeds. This is the critical middle timescale — where the effect is still substantial but beginning to decay. Confirmation with 30 seeds determines whether the advantage is statistically significant at a training length where reviewers would find results meaningful.

Fine-grained checkpoints every 2,500 steps (20 checkpoints) for detailed learning curves showing exactly when the baseline catches up.

Part of the 3-timescale study: 25k (Step 9), 50k (this), 100k (Step 8).

## Setup

- **Script**: `scripts/run_ct_step10_50k_confirmation.py`
- **Total timesteps**: 50,000
- **Checkpoint interval**: 2,500 (20 checkpoints)
- **Seeds**: 30
- **Conditions**:
  1. Full Perception (baseline)
  2. Blur @2500 Clean (blur-only, best single-dim)
  3. Mild @2500 Clean (multi-dimensional)

3 conditions x 30 seeds = 90 runs.

## PUBLISH Criteria

- PRIMARY: Final success rate or AUC Wilcoxon p < 0.05, Cohen's d > 0.3
- SECONDARY: Per-checkpoint analysis showing decay timeline

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step10_50k_confirmation.py --ray --gpus-per-task 0.5
```

## Results

**Job ID 1**: raysubmit_QPWutrC4XNZgLvny (stopped to let Step 9 run first, 13/90 cached)
**Job ID 2**: raysubmit_VsFWvNcUiFqMukeL (resumed with 13 cached, completed all 90/90)
**Completed**: 2026-03-06 04:17

### Full Perception (baseline, n=30)

Mean final success: 62.1% ± 12.1%

### Blur @2500 Clean vs Full Perception (n=30)

| Metric | FP | Blur @2500 Clean | Diff | Cohen's d | Wilcoxon p | Publishable? |
|---|---|---|---|---|---|---|
| AUC | 0.595 | 0.590 | -0.005 | -0.049 | 0.6348 | NO |
| Final success | 62.1% | 62.9% | +0.7pp | 0.039 | 0.3291 | NO |

**No effect at all.** Zero advantage at any checkpoint. The AUC is actually slightly negative (d=-0.049).

### Mild @2500 Clean vs Full Perception (n=30)

| Metric | FP | Mild @2500 Clean | Diff | Cohen's d | Wilcoxon p | Publishable? |
|---|---|---|---|---|---|---|
| AUC | 0.595 | 0.481 | -0.114 | -1.162 | 1.0000 | NO (harmful) |
| Final success | 62.1% | 52.5% | -9.6pp | -0.486 | 0.9924 | NO (harmful) |

**Devastating** — multi-dimensional degradation causes -18 to -26pp deficit at most checkpoints. d=-1.162 is a very large negative effect.

### Per-Checkpoint (Blur @2500 - FP, selected):
- 10k: +5.2% p=0.183 (not significant)
- 25k: -9.7% p=0.983
- 50k: +0.4% p=0.338

## Key Findings

1. **Zero blur advantage at 50k** — the earlier Step 3 result (+7-9pp with 5 seeds) was noise. With 30 seeds, no checkpoint shows significance.
2. **Mild degradation is catastrophically harmful** at 50k (d=-1.162), worse than at 25k or 100k.
3. **The 50k timescale confirms complete washout** — the blur advantage does not survive beyond 10k steps.

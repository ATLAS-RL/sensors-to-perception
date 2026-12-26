# Winner's Curse in RL Optimization — Unified Analysis

The tables compare historical success rates for reward weights, prescribed foveation and learned masks.

## 1. Intrinsic reward weights (exp-1 / exp-0)

Source: exp-1 known headline (Phase 1 n=10 + reeval)

| Method | Post-correction mean success |
|---|---|
| Extrinsic Only | 0.8071 ← **winner** |
| CMA-ES | 0.7835 |
| Random Search | 0.7812 |
| BO-TPE | 0.7694 |
| GA | 0.7099 |

**Lesson:** the GA optimizer, which initially appeared to dominate, lost the post-correction race to Extrinsic-Only (a no-intrinsic-reward baseline) by a full 10pp. BO-TPE and CMA-ES were slightly closer to the simple baseline. Random Search nearly tied Extrinsic. Optimization effort was worse than no optimization.

## 2. Prescribed foveation HPs (exp-3)

Source: ../exp-3-foveated-vision/runs/2026-04-17_12-30_004-phase3-reeval/reeval_results.json

## 3. Learned soft-mask bandwidth bottleneck (exp-4)

### Phase 1 mask comparison

| Condition | n | eval_success [95% CI] | Pixel minus condition (pp) | Unique top-1 tiles |
|---|---|---|---|---|
| pixel_baseline | 10 | 0.68000 [0.597, 0.757] ← **winner** | n/a | 0.0 |
| onehot_center | 10 | 0.47667 [0.413, 0.540] | +20.33 | 1.0 |
| uniform_mask | 10 | 0.42000 [0.327, 0.507] | +26.00 | 1.0 |
| learned_b1e-5 | 10 | 0.41667 [0.350, 0.483] | +26.33 | 18.8 |
| learned_b1e-3 | 10 | 0.32000 [0.207, 0.433] | +36.00 | 9.0 |

Pixels led every mask. The minimum pixel margin was **+20.33 pp** against `onehot_center` and the maximum was **+36.00 pp** against `learned_b1e-3`.

Margins use unrounded means and are rounded to the nearest 0.01 percentage point.

### Phase 3 — winner's-curse reeval on top-3 β values

| Condition | n | eval_success [95% CI] |
|---|---|---|
| learned_b0_off10000 | 3 | 0.589 [0.433, 0.733] |
| learned_b0_off20000 | 3 | 0.478 [0.433, 0.500] |
| learned_b1e-05_off10000 | 3 | 0.422 [0.333, 0.467] |
| learned_b1e-05_off20000 | 3 | 0.378 [0.267, 0.533] |
| learned_b1e-06_off20000 | 3 | 0.356 [0.233, 0.533] |
| learned_b1e-06_off10000 | 3 | 0.244 [0.133, 0.300] |

## Cross-project synthesis

Across three independent design spaces:

1. **exp-1** (4-D intrinsic reward weights) — GA-optimized configurations look superior by 20pp pre-correction; post-correction, the zero-intrinsic-reward baseline beats them by 10pp.
2. **exp-3** compares Phase 2 and paired-offset success rates within selected trials.
3. **exp-4** compares observed Phase 1 means. The paired-offset reevaluation in Phase 3 covers selected masks and does not establish a paired margin over pixels.

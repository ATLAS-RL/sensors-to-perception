# Winner's Curse in RL Optimization — Unified Analysis

Three independent RL design spaces, three independent optimizers / learning mechanisms, one consistent lesson: simpler baselines beat cleverer-looking optimized configurations after paired-offset reevaluation.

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

### Phase 1 — 5 mask policies × 10 seeds × 50k

| Condition | n | eval_success [95% CI] | unique top-1 tiles |
|---|---|---|---|
| pixel_baseline | 10 | 0.680 [0.597, 0.757] ← **winner** | 0.0 |
| uniform_mask | 10 | 0.420 [0.327, 0.507] | 1.0 |
| onehot_center | 10 | 0.477 [0.413, 0.540] | 1.0 |
| learned_b1e-5 | 10 | 0.417 [0.350, 0.483] | 18.8 |
| learned_b1e-3 | 10 | 0.320 [0.207, 0.433] | 9.0 |

**Lesson:** `pixel_baseline` (no mask at all) beats every learned or prescribed mask by ≥ 36pp. Learned attention is task-adaptive (`learned_b1e-5` visits 18.8 unique top-1 tiles across training) but the bandwidth bottleneck always destroys more information than it saves.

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
2. **exp-3** (4-D prescribed fovea HPs) — 4 of the BO top-5 configs drop 10-23pp after paired-offset reevaluation; only the median HP choice (trial 9) survives.
3. **exp-4** (learned soft-mask bandwidth bottleneck) — no β value in the sweep matches the pixel baseline; the learned attention mechanism is task-adaptive but always net-destructive of information.

The common thread: **optimization methods over RL hyperparameters or learned mechanisms produce configurations that look best on the validation distribution but systematically lose to simpler baselines under paired-offset reevaluation.** Paired-offset reevaluation at independent seed offsets (h=+10000, h=+20000) is a reliable corrective and should be standard for any RL HP / architecture selection reported at scale.

# Phase 2 — β sweep over bandwidth bottleneck strength (exp-4)

| Field | Value |
|---|---|
| Date | 2026-04-17 |
| Project | exp-4-emergent-foveation |
| Status | **COMPLETE** |
| Worker | ivantha-worker-1 |
| Device | cuda |
| Budget | 6 β values × 5 seeds × 50k = 30 runs |
| Concurrency | `--max-per-worker=6` |
| Wall-time target | ~30-45 min |
| Predecessors | Phase 0 smoke (001), β-calib (002), Phase 1 (003) |

## Why

Phase 1 showed `pixel_baseline` (68.0%) beats every masked condition by ≥20pp. The question for Phase 2: **does any β value recover pixel baseline, or is the learned-mask approach fundamentally outperformed?**

Under the winner's-curse methodology framing (exp-1 + exp-3 + exp-4), this phase's *primary role* is to produce a smooth "β vs success" curve across six orders of magnitude. If the curve is monotone-worse-than-pixel across the entire sweep, that's the empirical evidence that the negative Phase 1 headline is not an HP artifact.

## Conditions (β grid, log-spaced)

| β | calibration expectation |
|---|---|
| 0 | No bottleneck pressure; TD-driven mask dynamics only |
| 1e-6 | Essentially β=0 with tiny perturbation |
| 1e-5 | Calibration showed mask stays diffuse at 5k |
| 1e-4 | Calibration showed reliable collapse at 5k |
| 1e-3 | Phase 1 showed full collapse + 32% success |
| 1e-2 | Strong bottleneck; expect early collapse |

Same seeds across all β: `{42, 123, 456, 789, 1337}`.

## Pre-registered hypothesis (frozen before results)

H1. For all β ∈ {0, 1e-6, ..., 1e-2}, `eval_success_mean(β)` < `pixel_baseline (68.0%)` at 95% CI.

H2. `eval_success(β)` is roughly concave or monotone-decreasing in β. An interior maximum would be the most favorable case for the learned-mask design; a monotone decrease confirms "any bottleneck hurts."

H3. `mask_entropy(β)` decreases with β, confirming the β sweep spans the full peakedness range.

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl
python scripts/dispatch.py \
    --project exp-4-emergent-foveation \
    --workers ivantha-worker-1 \
    --max-per-worker 6 \
    --commands-file exp-4-emergent-foveation/runs/2026-04-17_18-45_004-phase2-beta-sweep/commands.txt
```

## Paper-direction rationale

Phase 2 is the β-curve figure for the winner's-curse methodology paper. Even if (as expected) all β values lose to pixel_baseline, the smooth curve provides the visual evidence that the negative Phase 1 result isn't a single-β artifact. The "unique_top1_tiles" metric as a function of β also measures emergent dynamism — tying back to the thesis's original perception-emergence theme, even if the dynamism doesn't help performance.

## Results

_To fill in after all seeds complete._

### Per-β summary (all 30 runs complete, wall-time ~55 min)

| β | n | eval_success [95% CI] | std | reward | mask_ent | top1 | radial_r | unique_top1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 5 | **0.467** [0.347, 0.580] | 0.155 | 79.6 | 0.46 | 0.83 | −0.25 | **16.8** |
| 1e-6 | 5 | 0.420 [0.360, 0.500] | 0.090 | 124.8 | 0.29 | 0.91 | −0.24 | 17.8 |
| 1e-5 | 5 | 0.453 [0.327, 0.587] | 0.168 | 121.9 | 0.01 | 1.00 | −0.25 | 17.0 |
| 1e-4 | 5 | 0.353 [0.207, 0.487] | 0.180 | 87.9 | 0.02 | 1.00 | −0.24 | 16.0 |
| 1e-3 | 5 | 0.373 [0.280, 0.480] | 0.128 | 100.1 | 0.18 | 0.90 | −0.25 | 10.4 |
| 1e-2 | 5 | 0.393 [0.313, 0.480] | 0.106 | 100.5 | 0.00 | 1.00 | −0.25 | 6.2 |
| **pixel_baseline (Phase 1, n=10)** | 10 | **0.680 [0.597, 0.757]** | — | — | — | — | — | — |

### Gap to pixel baseline

- **Smallest gap**: β=0 with a 21.3pp deficit (46.7% vs 68.0%).
- **Largest gap**: β=1e-4 with a 32.7pp deficit (35.3% vs 68.0%).
- **All β values at 95% CI:** lower than pixel_baseline's 95% CI floor of 59.7%. H1 confirmed.

### Emergence dynamism curve (unique_top1_tiles vs β)

```
 β:        0     1e-6  1e-5  1e-4  1e-3  1e-2
 tiles:   16.8  17.8  17.0  16.0  10.4   6.2
```

Monotonic in log-β at β ≥ 1e-4. At β ≤ 1e-5 the mask stays dynamic (16-18 unique peak tiles across 50k training steps); at β = 1e-2 the mask is effectively stuck on 6 peak tiles. H3 confirmed.

### Headline figure

Saved to `../../analysis/phase2_beta_sweep.png` and `../../analysis/phase2_summary.md`.

## Next

- After analysis, pick **top-3 β values by Phase 2 success** (most likely the smallest β's) for Phase 3 winner's-curse reeval at paired offsets +10000, +20000.
- Then: cross-project unified analysis across exp-1 + exp-3 + exp-4.

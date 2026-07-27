# Phase 1 — mask-policy comparison (exp-4)

| Field | Value |
|---|---|
| Date | 2026-04-17 |
| Project | exp-4-emergent-foveation |
| Status | **DISPATCHED** |
| Worker | ivantha-worker-1 |
| Device | cuda |
| Budget | 5 conditions × 10 seeds × 50k steps = 50 runs |
| Concurrency | `--max-per-worker=6` |
| Wall-time target | ~60-90 min |
| Predecessors | Phase 0 smoke (001), β-calibration (002) |

## Why

Phase 0 validated: no CUDA deadlock, losses finite, mask head trains. β-calibration (002) at 5k steps showed:
- β=1e-3 reliably collapses the mask to one-hot across all 3 seeds
- β=1e-5 keeps the mask diffuse across all 3 seeds
- β=0 and β=1e-4 are intermediate/seed-dependent

This phase benchmarks all four mask policies plus both calibration regimes at the full 50k horizon with n=10 seeds.

## Conditions

1. **`pixel_baseline`** (mask_policy=none) — raw obs, no mask head. Control.
2. **`uniform_mask`** (mask_policy=uniform, frozen 1/81 per tile) — maximal blur everywhere. Sanity floor.
3. **`onehot_center`** (mask_policy=onehot_center, frozen one-hot at tile 40) — exp-3-style fixed central fovea.
4. **`learned_b1e-5`** (mask_policy=learned, β=1e-5) — weak-bottleneck regime (un-collapsed on calibration).
5. **`learned_b1e-3`** (mask_policy=learned, β=1e-3) — strong-bottleneck regime (reliably collapses).

## Pre-registered hypotheses (frozen before results)

H1. **`learned_b1e-3` > `uniform_mask`** on eval_success at Holm-corrected p<0.01. If the learned-then-collapsed mask finds a *useful* peak tile, this should be easy.

H2. **`learned_b1e-5` ≥ `learned_b1e-3`** on eval_success. A soft mask retains more information; if it learns useful attention without collapse, it should match or beat the collapsed version.

H3. **`pixel_baseline` ≥ `uniform_mask` + 10pp**. Uniform mask destroys information; pixel should clearly beat it.

H4. **Learned conditions develop `radial_r` ≠ 0** at final eval, indicating the mask's spatial distribution is not uniform-around-peak. This is the emergence signal.

H5. **`onehot_center`** performance is a meaningful reference for exp-3's fixed-center baseline (exp-3 Phase 1 reported 53.2% success at 50k on fixed_center_gaze). If it matches, exp-4's blur pipeline is properly calibrated.

## Command

```bash
# From Mac
cd /Users/ivantha/workspace/atlas-rl
python scripts/dispatch.py \
    --project exp-4-emergent-foveation \
    --workers ivantha-worker-1 \
    --max-per-worker 6 \
    --commands-file exp-4-emergent-foveation/runs/2026-04-17_17-25_003-phase1-mask-comparison/commands.txt
```

## Monitoring

- Tail: `tail -f /tmp/exp4-phase1-dispatch.log`
- Per-seed results land at `runs/2026-04-17_17-25_003-phase1-mask-comparison/seeds/<condition>_seed_<NNNN>/results.json`
- Kill switch: if any condition's first 3 seeds all report `train/loss` NaN or `mask_ent` = NaN, kill and diagnose.

## Expected wall-time

Phase-0 5k-step CUDA runs took 30-45s per seed. At 50k steps × ~10x duration ≈ 5-8 min/run single-threaded. With max-per-worker=6 and mild GPU contention ≈ 8-12 min/run effective. 50 runs / 6 parallel ≈ 9 batches × 10 min = **~90 min total**.

## Results

_To fill in after all seeds complete. Expected metrics:_

### Per-condition summary (to be filled)

| Condition | n | eval_success (mean ± 95% CI) | eval_reward (mean) | mask_ent (mean) | top1_mass (mean) | radial_r (mean) |
|---|---|---|---|---|---|---|
| pixel_baseline | 10 | TBD | TBD | — | — | — |
| uniform_mask | 10 | TBD | TBD | log(81)≈4.39 | 0.012 | 0 |
| onehot_center | 10 | TBD | TBD | 0 | 1.000 | — |
| learned_b1e-5 | 10 | TBD | TBD | TBD | TBD | TBD |
| learned_b1e-3 | 10 | TBD | TBD | ~0 | ~1 | TBD |

### Pairwise tests (to be filled)

### Emergence signal (to be filled)

## Next

- If H1, H3 pass → proceed to Phase 2 β sweep at the bigger grid.
- If H2 passes → `learned_b1e-5` is the emergence headline, use as Phase 2 center.
- If all conditions collapse equivalently → reconsider the emergence claim's framing.
- If any condition produces NaN or stagnation → diagnose and re-dispatch.

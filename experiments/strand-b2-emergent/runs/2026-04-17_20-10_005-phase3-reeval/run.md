# Phase 3 — winner's-curse reeval on top-3 β values (exp-4)

| Field | Value |
|---|---|
| Date | 2026-04-17 |
| Project | exp-4-emergent-foveation |
| Status | **COMPLETE** |
| Worker | ivantha-worker-1 |
| Device | cuda |
| Budget | 3 β × 3 base seeds × 2 offsets = 18 runs × 50k steps |
| Concurrency | `--max-per-worker=6` |
| Wall-time target | ~20-25 min |
| Predecessors | Phase 0 (001), β-calib (002), Phase 1 (003), Phase 2 (004) |

## Why

Extends the winner's-curse methodology (exp-1 → exp-3 → exp-4) into a third independent design space. Phase 2 ranked β values by success; this phase reevaluates the top-3 at paired seed offsets +10000 and +20000 to measure the gap between the optimizer's apparent winner and the held-out reality.

## Top-3 selection from Phase 2

| Phase-2 rank | condition | Phase-2 mean success | std | n |
|---|---|---|---|---|
| #1 | learned_b0 | 0.467 | 0.155 | 5 |
| #2 | learned_b1e-05 | 0.453 | 0.168 | 5 |
| #3 | learned_b1e-06 | 0.420 | 0.090 | 5 |

## Design

Base seeds: {42, 123, 456}. Offsets: {+10000, +20000}. → 3 × 3 × 2 = 18 runs × 50k = **ORIG. PHASE-2 SEEDS NOT REUSED**. All reeval runs use seeds disjoint from Phase 2.

## Pre-registered hypotheses (frozen before results)

H1. **Winner's curse applies to learned mechanisms.** For at least 2 of the 3 top-β configs, the reeval mean drops ≥ 5pp relative to Phase 2 mean. This would replicate exp-3's Table-3 pattern in a third, qualitatively different design space (learned component, not prescribed HP).

H2. **Mean gap comparable to exp-3.** Average |reeval − Phase-2| across the 3 configs is within a factor of 2x of exp-3's +8.9pp mean gap. If substantially larger, that's evidence that learned mechanisms have *more* susceptible winner's curse than prescribed HPs.

H3. **Post-correction winner still loses to pixel baseline.** Even the best of 3 after reeval is < pixel_baseline (68.0%) at 95% CI. This completes the "learned attention fails" story.

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl
python scripts/dispatch.py \
    --project exp-4-emergent-foveation \
    --workers ivantha-worker-1 \
    --max-per-worker 6 \
    --commands-file exp-4-emergent-foveation/runs/2026-04-17_20-10_005-phase3-reeval/commands.txt
```

## Results

All 18 reeval seeds complete. Wall-time ~30 min.

### Winner's-curse gap table

| Phase-2 rank | β | Phase-2 mean | Reeval mean [std] | Gap (pp) | Rank survives? |
|---|---|---|---|---|---|
| #1 | 0 | 0.467 | **0.533** [0.115] | **−6.6** (reverse curse) | yes (still #1) |
| #2 | 1e-5 | 0.453 | 0.400 [0.103] | +5.3 | drops to #2 |
| #3 | 1e-6 | 0.420 | 0.300 [0.132] | +12.0 | drops to #3 |

**Mean gap:** +3.6pp across top-3 (vs exp-3 BO's +8.9pp).

### Per-offset breakdown

| β | off+10000 (n=3) | off+20000 (n=3) | Δ (offset fidelity) |
|---|---|---|---|
| 0 | 0.589 | 0.478 | 11.1pp |
| 1e-5 | 0.422 | 0.378 | 4.4pp |
| 1e-6 | 0.244 | 0.356 | 11.2pp |

Paired-offset means track within ~11pp per β — rank order is preserved in both offsets (β=0 > β=1e-5 > β=1e-6).

### Best-of-3 vs pixel_baseline

- Best post-reeval: **β=0 at 53.3%** (n=6, std 0.115)
- Pixel baseline: 68.0% [95% CI 0.597, 0.757]
- Gap: best reeval mean (0.533) falls below pixel_baseline's CI floor (0.597). **H3 confirmed** — learned attention fails to match pixel baseline even after winner's-curse correction.

### Hypothesis outcomes

- **H1 (winner's curse applies to learned mechanisms):** PARTIAL. 2 of 3 top configs show positive gap (+5.3pp, +12pp). β=0 exhibited a reverse curse (reeval +6.6pp higher than Phase 2), consistent with Phase 2 being an unlucky estimate rather than winner's-curse lucky.
- **H2 (gap magnitude comparable to exp-3):** Mean gap +3.6pp is ~0.4× exp-3's +8.9pp. Learned-β's curse is *smaller on average* but *more variable* (range −6.6 to +12) than exp-3's fovea-HP BO. Supports the methodology-paper claim: winner's-curse magnitude depends on design-space structure.
- **H3 (post-correction still loses to pixel):** CONFIRMED. Best reeval (0.533) < pixel baseline CI floor (0.597).

## Next

Run cross-project analysis (exp-1 + exp-3 + exp-4) — headline winner's-curse methodology paper table/figure.

## Next

Produce the unified cross-project analysis (exp-1 + exp-3 + exp-4) that is the headline of the winner's-curse methodology paper.

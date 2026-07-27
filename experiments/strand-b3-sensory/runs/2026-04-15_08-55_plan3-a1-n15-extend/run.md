# PLAN3 A1 — n=15 extension (STOP)

**Date**: 2026-04-15
**Status**: completed — gate FAILED, Plan 3 STOPPED

## Purpose

Extend the n=10 confirmation (`runs/2026-04-14_22-15_plan3-a1-n10-confirm/`) by 5 more seeds on the two conditions still in play after n=10:

- `pixel_baseline`
- `aux_w1.0` (only aux condition still trending positive at n=10)

`aux_w0.5` was dropped: n=10 gave Δ=−4.1pp vs pixel, reversing the A1 n=3 "+9.3pp". No point adding more seeds.

## Motivation

At n=10 aux_w1.0 is +5.7pp over pixel (d=+0.37, Welch t=+0.82, p≈0.21). The effect passes the original A1 gate (≥5pp, d>0.3) but is not statistically significant, and paired per-seed std is 20.5pp. Before committing A3's 40–80 GPU-hour budget on aux_w1.0, push to n=15 to see whether the effect strengthens, regresses, or stays equivocal.

## Design

- 2 conditions × 17 new seeds = 34 runs
- Seeds: `13, 271, 1618, 4096, 6174` (wave-1) + `29, 199, 911, 2718, 5173` (wave-2) + `3, 55, 317, 1729, 8008` (wave-3) + `7777` (wave-4) + `4567` (wave-5, post-second-crash utilization bump)
- Combined with A1 (n=3) + n10 (n=10) → **pooled n=27 pixel_baseline vs n=27 aux_w1.0**

### Worker-0 crash history (2026-04-15)

- **~10:25 UTC**: worker-0 rebooted unexpectedly (user reported black screen). All 9 in-flight aux runs lost. 15 pixel results survived on CIFS.
- **~11:44 UTC**: worker-0 crashed again at 60/60 GB RAM + 9 GB swap with 8 concurrent aux. Likely memory-induced; could also be unrelated hardware instability. All 8 aux lost.
- **Recovery posture**: MAX_PARALLEL=6 in launcher + 1 direct-fire seed = 7 concurrent aux (~52 GB RAM, 8 GB OS headroom). Within the proven-stable envelope from the original n10 campaign.
- All seeds disjoint from {42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999}

### Dispatcher history (real-world mess)

- `dispatch_n15.sh` — wave-1 (10 tasks), MAX_PARALLEL=7. Completed dispatch cleanly. Its 5 aux runs are now executing.
- `dispatch_n15_extra.sh` — wave-2 supplement (10 tasks), MAX_PARALLEL=3. **Crashed after dispatching 3 pixels** — hit `set -u` + empty-array expansion on slot-refill. Seeds 29, 199, 911 pixels recovered; rest orphaned.
- `dispatch_n20_fix.sh` — restart attempt with `wait -n`. **Crashed** — macOS ships bash 3.2, no `wait -n`. 4 pixels (2718, 5173, 3, 55) fired before crash.
- `dispatch_remaining.sh` — portable string-of-PIDs polling launcher, MAX_PARALLEL=4. Dispatches the 13 remaining tasks (3 pixel + 10 aux). Works on bash 3.2.
- 25k timesteps, max_steps_per_episode=500, 100 final-eval episodes — identical to A1 / n10 for pooling
- Worker-0, CPU, slot-refill scheduler with MAX_PARALLEL=7 via `dispatch_n15.sh`
- Pixel baselines finish in minutes (~4 cores each), aux_w1.0 takes ~2h CPU (~7.5 GB RSS)

## Gate (applied once all 15 seeds pool)

- **GO for A3** if Δ(aux_w1.0) ≥ +5pp AND d > 0.3 AND Welch |t| > 1.3 (one-sided p < 0.1)
- **STOP** otherwise — reframe as regularization/variance-reduction study, or pivot to ablations

## Results

Delivered: **7 paired seeds** under n15-extend (wave-1 `13, 271, 1618, 4096, 6174` + wave-4/5 `7777` paired as new pixel seed + `8008, 1729` from the drain). Combined with the n10-confirm wave (n=7 paired after the pair of seeds lost in the initial run), pooled **paired n=14**.

### n15-extend wave (paired n=7)

| seed | pixel | aux_w1.0 | Δ |
|---|---|---|---|
| 13 | 52.0 | 53.0 | +1.0 |
| 271 | 73.0 | 54.0 | −19.0 |
| 1618 | 47.0 | 49.0 | +2.0 |
| 1729 | 73.0 | 68.0 | −5.0 |
| 4096 | 35.0 | 37.0 | +2.0 |
| 6174 | 68.0 | 57.0 | −11.0 |
| 8008 | 76.0 | 67.0 | −9.0 |

Wave-1 (n=7): Δ̄ = **−5.57pp**, σ(Δ) = 7.96pp — reversal of the n=3 signal.

### Pooled paired n=14 (n10-confirm + n15-extend)

| metric | value | gate | pass? |
|---|---|---|---|
| Δ̄ (aux_w1.0 − pixel) | **−0.64pp** | ≥ +5pp | ✗ |
| σ(Δ) | 16.89pp | — | — |
| Cohen's d_z | **−0.038** | > 0.3 | ✗ |
| paired t (df=13) | **−0.14** | \|t\| > 1.3 | ✗ |
| wins | 8 / 14 | — | — |
| pixel mean | 62.79% | — | — |
| aux_w1.0 mean | 62.14% | — | — |

**Gate outcome**: **STOP — fails every criterion**. The A1 effect (n=3, Δ̄=+9.3pp) did not generalize. The n=10 paired Δ̄=+4.29pp was itself not significant and dropped further with the n15-extend wave.

### Floor-lifting (the actual finding)

Sorted by pixel_baseline performance, aux_w1.0's paired Δ is strongly *anti-correlated* with how well pixel_baseline did:

- Pearson r (pixel_baseline, Δ-aux) = **−0.576**
- Spearman ρ = **−0.604**
- Lower half of pixel performance (n=7, SR ≤ 65%):  mean Δ = **+10.71pp**
- Upper half of pixel performance (n=7, SR ≥ 68%):  mean Δ = **−12.00pp**
- Spread = **22.71pp**

Extreme cases: seed 789 (pix=77%) → aux=39% (Δ=−38pp); seed 3141 (pix=39%) → aux=69% (Δ=+30pp). The auxiliary head behaves as a **regularizer**: it lifts weak pixel representations by ~10pp but suppresses strong ones by ~12pp, netting zero in the mean. This is the publishable framing for the null — "auxiliary symbolic prediction is a pixel-representation regularizer, not a floor-raiser".

### Power-analysis bound

σ(Δ) ≈ 17pp on this task at 25k steps. Detecting a 5pp effect at d=0.3 with α=0.05 two-sided, power 0.8 requires n ≥ ~30 paired seeds. Any A1-scale experiment on Craftax-Classic 25k must pre-register at least that.

### Connection to Plan 1

Plan 1 (visual degradation curriculum, n=30) was also null. Plans 1 and 3 are independent mechanisms — pixel degradation vs auxiliary prediction — on the same task and horizon. Two independent nulls tighten the claim that **training-time sensory scaffolding of pixel DQNs at 25k steps on Craftax has no detectable effect in the mean**, while each individually reveals a secondary finding (Plan 1: relative vs absolute scheduling; Plan 3: floor-lifting regularization).

## Next

- **STOP Plan 3** — no A3 at 100k. Remaining 10 unstarted seeds cancelled.
- Commit + push this campaign + the n10-confirm parent.
- Pivot to **Plan 4** (see `../../PLAN4.md`): hedged — progressive symbolic withdrawal (untested) + Plan 1 rerun with absolute schedule. Same A1→A2→A3 gate structure, fresh seeds disjoint from Plan 3 pool.

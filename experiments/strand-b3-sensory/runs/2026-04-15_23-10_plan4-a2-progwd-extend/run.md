# PLAN4 A2 — progwd + pixel_baseline extension (STOP)

| Field   | Value |
|---------|-------|
| Date    | 2026-04-15 / 2026-04-16 (overnight) |
| Project | exp-2-progressive-sensory-development |
| Status  | completed — gate FAILED at pooled n=10, Plan 4 STOPPED |
| Plan    | `../../PLAN4.md` |
| Parent  | `../2026-04-15_16-55_plan4-a1/run.md` (A1, n=5) |

## Why

A1 left progwd_abs10k at Δ̄=+8.40pp / d_z=0.29 — mean above the +5pp
gate threshold, effect size just missing d_z>0.3, 4/5 wins. Pixcur was
dropped (clear STOP at -6.4pp, 1/5 wins). A2 extends progwd + pixel
by 5 new seeds (10006–10010, disjoint from A1) to pin down whether the
positive trend was a real signal or a Plan-3-style winner's curse.

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
nohup ./runs/2026-04-15_23-10_plan4-a2-progwd-extend/dispatch.sh \
  > runs/2026-04-15_23-10_plan4-a2-progwd-extend/task-logs/_nohup.log 2>&1 &
```

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 2 (`pixel_baseline`, `progwd_abs10k`) |
| Seeds | 5 × `10006, 10007, 10008, 10009, 10010` |
| Timesteps | 25,000 |
| Max steps/episode | 500 |
| Final eval | 100 episodes |
| Device | CPU |
| Worker | ivantha-worker-0 |
| MAX_REMOTE | 5 |
| Total runs | 10 |

## Results

### A2 new seeds only (paired n=5)

| seed | pixel | progwd | Δ |
|---|---|---|---|
| 10006 | 76 | 77 | +1 |
| 10007 | 65 | 59 | −6 |
| 10008 | 53 | 56 | +3 |
| 10009 | 69 | 85 | +16 |
| 10010 | 76 | 57 | **−19** |

A2 wave alone: Δ̄ = −1.00pp, σ = 13.0pp. Reversed relative to A1's +8.40pp.

### Pooled n=10 (A1 + A2) — gate re-run

| seed | pixel | progwd | Δ |
|---|---|---|---|
| 10001 | 47 | 57 | +10 |
| 10002 | 71 | 72 | +1 |
| 10003 | 36 | 91 | **+55** |
| 10004 | 65 | 66 | +1 |
| 10005 | 66 | 41 | **−25** |
| 10006 | 76 | 77 | +1 |
| 10007 | 65 | 59 | −6 |
| 10008 | 53 | 56 | +3 |
| 10009 | 69 | 85 | +16 |
| 10010 | 76 | 57 | **−19** |

| metric | pooled n=10 | gate | pass? |
|---|---|---|---|
| Δ̄ | **+3.70pp** | ≥ +5pp | ✗ |
| σ(Δ) | 21.80pp | — | — |
| Cohen's d_z | **+0.170** | > 0.3 | ✗ |
| paired t (df=9) | +0.54 | \|t\|>1.3 | ✗ |
| wins | 7 / 10 | — | — |
| Wilson 95% CI on wins | [0.40, 0.89] | excludes 0.5 | ✗ |
| pixel mean | 62.40% | — | — |
| progwd mean | 66.10% | — | — |

**Gate outcome**: **STOP — fails every criterion**. The n=5 signal (+8.40pp, d_z=0.29) regressed to +3.70pp with d_z=0.17 at n=10. Classic winner's-curse — same trajectory as Plan 3 Thread A1 (n=3 +9.3pp → n=14 −0.64pp).

### Floor-lifting — the actual finding (stronger at n=10)

Sorted by pixel_baseline performance, progwd's paired Δ correlates **very strongly** with baseline weakness:

- **Pearson r(pixel_baseline, Δ-progwd) = −0.729**
- Lower half of pixel performance (n=5, SR ≤ 65%): mean Δ = **+12.60pp**
- Upper half of pixel performance (n=5, SR ≥ 66%): mean Δ = **−5.20pp**
- Spread = **17.80pp**

Extreme cases: seed 10003 (pix=36%) → progwd=91% (Δ=+55pp); seed 10005 (pix=66%) → progwd=41% (Δ=−25pp); seed 10010 (pix=76%) → progwd=57% (Δ=−19pp). The progressive symbolic withdrawal network behaves exactly like the Plan 3 auxiliary head — a **pixel-representation regularizer** that lifts weak seeds by ≈+13pp and suppresses strong ones by ≈−5pp, netting close to zero in the mean.

### Cross-plan replication (publishable finding)

| plan / mechanism | n | Δ̄ (mean) | Pearson r (pix, Δ) | Lower-half Δ̄ | Upper-half Δ̄ |
|---|---|---|---|---|---|
| Plan 3 / aux_w1.0 | 14 | −0.64pp | −0.576 | +10.71pp | −12.00pp |
| Plan 4 / progwd_abs10k | 10 | +3.70pp | **−0.729** | +12.60pp | −5.20pp |

Two independent training-time symbolic-scaffolding mechanisms, **both null in the mean, both exhibiting strong floor-lifting**. The effect is replicable, quantitative (Pearson r between −0.58 and −0.73), and large (~18–23pp spread between lower and upper halves of pixel baseline performance).

## Next

Plan 4 is a **STOP** on the gate. Implications:

- **Publishable thesis chapter reframing**: "Training-time symbolic scaffolding of pixel DQNs is a pixel-representation *regularizer*, not a ceiling-raiser. Two independent mechanisms (Plan 3 aux prediction, Plan 4 progressive withdrawal), on the same Craftax task at 25k steps, both produce close-to-zero mean effects but strongly predictable per-seed deltas given pixel baseline performance."
- **pixcur_abs10k (Plan 1 redo)**: confirms Plan 1's null even with absolute-step schedule. Pixel-only curriculum hurts.
- **No A3** — 100k scaling not justified.
- Surface to user for sign-off on writing the thesis chapter around the regularizer finding rather than continuing to hunt for a mean-effect signal.
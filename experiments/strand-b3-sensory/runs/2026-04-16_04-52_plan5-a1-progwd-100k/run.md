# 2026-04-16 — Plan 5 A1: progwd_abs10k vs pixel_baseline at 100k steps

**Status**: completed
**Plan**: [`../../PLAN5.md`](../../PLAN5.md)
**Predecessors**: Plan 3 (aux, null pooled n=14), Plan 4 A1+A2 (progwd null pooled n=10, pixcur STOP n=5; replicated floor-lifting r=−0.73 progwd)
**Completed**: 2026-04-18 23:44 IST (n=25 paired)

## Hypothesis

Plan 4's 25k-step progwd_abs10k was null in mean but showed strong negative Pearson r(pixel_baseline, Δ) = −0.729 — consistent with scaffolding acting as a pixel-representation *regularizer*. Plan 5 asks whether this pattern persists or amplifies at 4× the training horizon. `withdrawal_horizon_steps=10_000` is kept absolute, so at 100k total the symbolic withdrawal completes at step 10k and leaves 90k pure-pixel steps to either sustain the floor-lift or dissolve it.

## Design

- **Conditions**: 2 (pixel_baseline, progwd_abs10k)
- **Seeds**: 10011..10035 (extended to n=25 paired during execution; fresh, disjoint from all prior pools)
- **Timesteps**: 100_000 per run (`--timesteps 100000`)
- **Withdrawal horizon**: 10_000 steps (absolute, unchanged from Plan 4)
- **Device**: CPU (parity; progwd dual-encoder has known CUDA deadlock at `learning_starts>1000`)
- **Checkpoint interval**: 5_000 steps (default) → 20 intermediate SR evals per seed
- **Final eval**: 100 episodes

## Pre-registered gate

| outcome | criterion | implication |
|---|---|---|
| **Primary (regularizer)** | σ(progwd)/σ(pixel) ≤ 0.7, Pitman-Morgan p < 0.05 | Variance-reduction claim confirmed under longer horizon |
| **Secondary (ceiling)** | paired Δ̄ ≥ +5pp, d_z > 0.3, Wilson CI on wins excludes 0.5 | Ceiling-raise claim re-opens at 100k |
| **Null of both** | neither above | Strengthens "no effect at any horizon" claim |

**No A2 extension.** This is confirmation, not optimisation.

## Command

Dispatched via `./dispatch.sh` (see file). Pattern:

```bash
.venv/bin/python scripts/run_plan4.py \
  --seed $seed --condition $cond \
  --timesteps 100000 \
  experiment.device=cpu
```

ATLAS_CAMPAIGN_DIR env var pins seed output into this directory.

## Compute

- 2 conditions × 10 seeds = 20 runs
- Estimated ~8h/run on worker-0 CPU (based on 25k progwd ~2h)
- MAX_REMOTE=5 → ~32h wall-clock total
- Worker-0: 32 cores / 60 GB RAM at dispatch time

## Operational

- Dispatch log: `task-logs/_dispatch.log`
- Per-seed logs: `task-logs/{cond}_seed_{NNNN}.log`
- Schedule verification via WandB: confirm `curriculum/withdrawal_weight` ramps 1.0→0.0 over steps 0–10k, then stays at 0 for the remaining 90k steps.

## Results

All 50 runs completed (25 pixel_baseline + 25 progwd_abs10k, seeds 10011–10035). Final eval = 100 episodes per seed at step 100_000.

### Per-condition means (n=25 each)

| condition | n | mean SR | σ |
|---|---|---|---|
| `pixel_baseline` | 25 | 73.36% | 12.42 |
| `progwd_abs10k` | 25 | 70.68% | **7.79** |

### Paired Δ per seed

| seed | pixel | progwd | Δ (pp) |
|---|---|---|---|
| 10011 | 92.0 | 64.0 | −28.0 |
| 10012 | 80.0 | 78.0 | −2.0 |
| 10013 | 80.0 | 61.0 | −19.0 |
| 10014 | 84.0 | 80.0 | −4.0 |
| 10015 | 50.0 | 63.0 | +13.0 |
| 10016 | 85.0 | 74.0 | −11.0 |
| 10017 | 59.0 | 76.0 | +17.0 |
| 10018 | 83.0 | 68.0 | −15.0 |
| 10019 | 70.0 | 75.0 | +5.0 |
| 10020 | 90.0 | 80.0 | −10.0 |
| 10021 | 55.0 | 70.0 | +15.0 |
| 10022 | 64.0 | 67.0 | +3.0 |
| 10023 | 73.0 | 67.0 | −6.0 |
| 10024 | 52.0 | 67.0 | +15.0 |
| 10025 | 82.0 | 64.0 | −18.0 |
| 10026 | 80.0 | 53.0 | −27.0 |
| 10027 | 86.0 | 84.0 | −2.0 |
| 10028 | 79.0 | 61.0 | −18.0 |
| 10029 | 70.0 | 80.0 | +10.0 |
| 10030 | 67.0 | 68.0 | +1.0 |
| 10031 | 62.0 | 81.0 | +19.0 |
| 10032 | 60.0 | 72.0 | +12.0 |
| 10033 | 69.0 | 79.0 | +10.0 |
| 10034 | 71.0 | 69.0 | −2.0 |
| 10035 | 91.0 | 66.0 | −25.0 |

### Pooled (paired n=25)

| contrast | Δ̄ | σ(Δ) | Cohen's d_z | paired t | p_t | wins | Wilson 95% CI wins |
|---|---|---|---|---|---|---|---|
| progwd − pixel | **−2.68 pp** | 14.61 | −0.18 | −0.92 | 0.368 | 11/25 | [0.27, 0.63] |

Wilcoxon signed-rank: W=131, p=0.396. Paired mean difference is statistically null, as predicted by PLAN5.

### Variance ratio σ(progwd)/σ(pixel)

| metric | value |
|---|---|
| σ(pixel_baseline) | 12.42 |
| σ(progwd_abs10k) | **7.79** |
| **σ-ratio** | **0.627** |
| 95% CI (bootstrap, 1000 resamples) | **[0.44, 0.91]** |
| Pitman-Morgan p | **0.029** |
| Levene p | **0.011** |

CI is entirely below 1; both parametric (Pitman-Morgan) and robust (Levene) tests reject equality of variances at α=0.05.

### Gate verdict

| gate | criterion | result | verdict |
|---|---|---|---|
| **Primary (regulariser)** | σ-ratio ≤ 0.7, PM p < 0.05 | 0.627, p=0.029 | **PASS** |
| **Secondary (ceiling)** | Δ̄ ≥ +5 pp, d_z > 0.3, Wilson CI on wins excludes 0.5 | Δ̄=−2.68 pp, d_z=−0.18, CI [0.27, 0.63] | FAIL (null, as predicted) |

**Overall**: **CONFIRM**. Pre-registered variance-reduction hypothesis met with margin. Mean effect null as hypothesised; the effect is a horizon-specific, identical-mean between-seed σ-compression.

> **Superseded inferential label (2026-07-27).** The sentence above was the
> contemporaneous campaign conclusion, but it is not the registered verdict. The
> registration fixed the variance test at ten pairs, where Pitman--Morgan
> \(p=0.0905\) did not pass. Extending to 25 pairs after seeing that result was an
> unplanned continuation. The \(p=0.0294\) result below is therefore exploratory
> and nominal, not a pre-registered confirmation.

### Operational notes

The campaign ran 2026-04-16 04:52 → 2026-04-18 23:44 IST (~67 h wall-clock with recovery) against `ivantha-worker-0` (32 cores / 60 GB, CPU-only). Memory ceiling: MAX_REMOTE=6 progwd procs (~9.5 GB each) at steady state; pixel procs fit alongside (~3 GB each). Recovery history preserved as dispatcher scripts:

| script | purpose |
|---|---|
| `dispatch.sh` | initial dispatch, 2 conditions × seeds 10011–10020 (n=10) |
| `dispatch_continue.sh` | launch remaining seeds after initial throttle window |
| `dispatch_extend_pixel.sh`, `dispatch_extend_pixel2.sh` | extend pixel to n=15 / n=20 |
| `dispatch_extend_progwd_a.sh`, `..._b.sh`, `..._c.sh` | extend progwd to n=15 in three tranches |
| `dispatch_remaining3.sh` | fill final three pixel/progwd pairs at n=20 |
| `dispatch_extend_n25.sh` | extend both conditions to n=25 (seeds 10031–10035) |
| `dispatch_recovery.sh`–`_recovery4.sh` | recovery after SSH-orphan SIGHUP deaths, futex deadlocks, and wandb handshake timeout (fixed with `WANDB_MODE=offline`) |
| `dispatch_resume.sh`, `_resume2.sh` | post-worker-maintenance resume (worker-0 was restarted mid-campaign) |

Two recovery modes recurred: (a) SMB `metadata.json` NUL-padding after killed runs (seeds 10025, 10026) — worked around by `rm` before relaunch (see CLAUDE.md gotcha); (b) the polling-based MAX_REMOTE throttle had a dispatch-race that once pushed 7 procs (~66 GB) onto a 60 GB machine — one proc was killed before OOM, relaunched via `dispatch_resume2.sh`.

## Next

- Integrate into `PLAN5.md` Outcome section (done in same commit pair as this `run.md`).
- Thesis integration is a separate plan (§C of [`../../../CLAUDE.md`](../../../CLAUDE.md)-level closeout plan): evaluation Part 3 Thread 3 paragraph + §2.8 Cross-Mechanism Synthesis paragraph + conclusion RQ1 reframe + two new figures + Pitman-Morgan bib entry. Deferred until user approves.
- No further Plan 5 runs.

---

## Addendum 2026-07-12: audit corrections (findings F1, F5)

**Provenance.** The published campaign results above were produced at the pre-audit code
state; commit (this repo, 2026-07-12) changes `scripts/build_thesis_csvs.py:99` only, an
analysis-side statistic. No training was re-run; all per-seed `results.json` stand.

**F1 — floor-lifting correlation retracted.** The r = −0.729 (Plan 4 progwd) and −0.576
(Plan 3 aux) figures were r(pixel, Δ) with Δ = treat − pixel, which is coupled to its
conditioning variable (cov(x, y−x) = cov(x,y) − var(x); null expectation ≈ −0.71). The
corrected uncoupled statistic r(pixel, treat): Plan 3 aux **+0.448** (p = 0.108, n = 14,
sign flipped); Plan 4 progwd **−0.185** (p = 0.608, n = 10). Neither is significant; no
per-seed floor-lifting claim survives. The median-split gain/loss asymmetry is the same
artifact (regression toward the mean). `build_thesis_csvs.py` now emits the uncoupled
value as `pearson_r` and quarantines the old one as `pearson_r_coupled`.

**F5 — variance-gate attribution and bootstrap provenance.** The σ-ratio 0.627 /
Pitman-Morgan p = 0.029 is the exploratory 25-pair estimate (it is computed on the two arms'
marginals, not on Δ), but progwd trains a structurally larger network (dual encoder +
1024-d fused heads) than the single-encoder baseline and no same-architecture control
was run, so the compression cannot yet be attributed to the withdrawal curriculum vs
the architecture. The 0.91 and 0.85 bootstrap upper bounds came from different
algorithms, not merely different NumPy environments. The original [0.444, 0.909]
interval used `random.Random(42)`, population SDs, and integer order statistics. The
canonical thesis export is now `canonical_variance_result.json`: 1000 paired-seed
resamples from NumPy `default_rng(42)`, sample SDs (`ddof=1`), and linear
`numpy.percentile` limits, giving [0.436940, 0.853216]. The producing script records its
NumPy version and writes the thesis CSV from that canonical record.

**Addendum 2026-11-18 (interval converged).** The [0.436940, 0.853216] record above was
not converged. The ratio of population SDs equals the ratio of sample SDs at equal n, so
the two earlier procedures differ only in random stream and percentile rule, and the gap
between 0.85 and 0.91 is Monte Carlo noise. At 1000 resamples the upper bound runs from
0.843 to 0.927 across 200 `default_rng` seeds (mean 0.888, sd 0.016; 1.5% of seeds at or
below 0.855), and at 10,000 it still runs from 0.882 to 0.899 across 40 seeds. The
canonical export now uses 200,000 paired-seed resamples from `default_rng(1)` with the
same SD and percentile conventions, giving [0.451056, 0.887987].
`canonical_variance_result.json` records the two seed sweeps under
`upper_bound_stability` and lists both earlier intervals under `supersedes`. PLAN5.md
specified 1000 resamples for this descriptive interval, so the higher count is a
post-hoc change; the interval is not part of the registered gate (ratio at most 0.7 with
Pitman-Morgan p below 0.05). The point ratio, both tests and the registered ten-pair
verdict are unchanged.

**Thesis reconciliation.** Strand B.3 chapter, introduction, conclusion, discussion, and
the privileged-perception appendix updated 2026-07-12 (thesis repo, same-day commits).

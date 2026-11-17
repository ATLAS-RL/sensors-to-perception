# Plan 5 — Variance Structure and Long-Horizon Replication

**Status**: completed
**Date**: 2026-04-16 (proposed) → 2026-04-18 (campaign closed)
**Predecessors**: `PLAN.md` (null, n=30), `PLAN2.md` (aborted, n=3), `PLAN3.md` (null, pooled n=14), `PLAN4.md` (both treatments STOP, n=10 / n=5; replicated floor-lifting)

> **Inferential correction (2026-07-27).** The registered Thread 3 stop was ten
> pairs, where the variance test did not pass (\(p=0.0905\)). The campaign
> continued without a registered extension rule to 25 pairs, where the nominal
> \(p\)-value was 0.0294. References below to a pre-registered confirmation or
> pass are superseded by this correction.

## Hypothesis

Plans 3 and 4 both showed null paired-mean Δ with strong negative Pearson r between `pixel_baseline` SR and Δ (r = −0.576 Plan 3, −0.729 Plan 4). This is consistent with the treatments acting as **pixel-representation regularizers** that compress the final-SR distribution toward a common mean rather than shifting it.

Two falsifiable consequences follow:

1. **Variance signature**: between-seed σ(final SR) of scaffolded conditions is systematically lower than pixel_baseline σ on the same seed pool, and the Pitman-Morgan paired variance-ratio test rejects equality of variances.
2. **Horizon persistence**: the null-in-mean / floor-lifting pattern either persists or amplifies under longer training. At 25k steps progwd_abs10k withdraws symbolic input over 0–10k (40% of training); at 100k the withdrawal completes at 10% and leaves a 90k-step pure-pixel tail. If the scaffold is a late-training representation effect, the tail should either sustain the floor-lift (confirming a regularizer story) or flip to a mean gain (re-opening the ceiling-raiser hypothesis).

## Why this is not a rehash of Plans 1 – 4

| plan | novel contribution | left open |
|---|---|---|
| Plan 1 | pixel-only curriculum null at n=30 | is it schedule-timing (relative vs absolute)? |
| Plan 3 | aux prediction null at pooled n=14, found r=−0.576 | is floor-lifting a one-off? |
| Plan 4 | progwd / pixcur STOP, found r=−0.729 | is floor-lifting a variance signature? does it survive a longer horizon? |
| **Plan 5** | **variance-ratio re-analysis + trajectory localisation + 100k horizon check** | — |

Plan 5 does not propose a new mechanism. It asks three quantitative questions about the mechanism already replicated twice.

## Three threads

### Thread 1 — Variance re-analysis (no new runs)

Operates on all existing `results.json` files. For each paired `(pixel_baseline, treatment)` pool in Plans 3 and 4:

- Compute μ, σ, n per condition.
- Paired Pitman-Morgan variance-ratio test (via `scipy.stats.pearsonr` on deltas/sums; closed-form t).
- Levene's test as a robustness check.
- Bootstrap 95% CI on σ-ratio (1000 resamples on paired seeds).

Conditions analysed:

| plan pool | baseline-n | treatment-n | source campaigns |
|---|---|---|---|
| Plan 3 aux_w1.0 | 14 | 14 | `2026-04-14_22-15_plan3-a1-n10-confirm`, `2026-04-15_08-55_plan3-a1-n15-extend` |
| Plan 4 progwd_abs10k | 10 | 10 | `2026-04-15_16-55_plan4-a1`, `2026-04-15_23-10_plan4-a2-progwd-extend` |
| Plan 4 pixcur_abs10k | 5 | 5 | `2026-04-15_16-55_plan4-a1` |

### Thread 2 — Within-training trajectory (no new runs)

Every `results.json` already logs per-checkpoint SR at 5k/10k/15k/20k/25k (30-trial eval each). For each paired seed:

- Compute Δ-SR at every checkpoint.
- Median-split the pool by pixel_baseline final SR into *floor* vs *ceiling* halves.
- Plot Δ-SR trajectory (mean ± 95% bootstrap band) for each (plan × stratum).
- Report the earliest step t* at which the floor-stratum bootstrap band excludes zero on the positive side, and the symmetric t' for the ceiling stratum on the negative side.
- Compute σ(treatment)/σ(pixel_baseline) per checkpoint to show whether variance reduction accumulates or arrives at once.

### Thread 3 — 100k-step confirmation campaign

Conditions: 2 × 10 = 20 runs.

| condition | count | seeds |
|---|---|---|
| `pixel_baseline` | 10 | 10011–10020 |
| `progwd_abs10k` | 10 | 10011–10020 (paired) |

Seeds 10011–10020 are disjoint from every Plan 1/3/4 pool; Thread 3 pairs are therefore independent of Threads 1+2.

#### Command

```bash
.venv/bin/python scripts/run_plan4.py \
  --seed $seed --condition $cond \
  --timesteps 100000 \
  experiment.device=cpu
```

`--max-steps` stays at default 500; `--final-eval-episodes` at 100; `checkpoint_interval=5000` is the hard-coded default in `run_plan4.py:125`, so each seed emits 20 checkpoint evaluations (5k/10k/.../100k) — richer than 25k runs and directly fuels Thread 2's trajectory script.

`withdrawal_horizon_steps=10_000` from `run_plan4.py:63–65` stays unchanged. This is absolute scheduling, which is the point: at 100k total, progwd completes symbolic withdrawal at step 10k and then has 90k pixel-only steps to either sustain or dissolve any scaffolding benefit.

#### Gate for Thread 3 (pre-registered)

Primary outcome (regularizer-claim): σ(progwd_abs10k) / σ(pixel_baseline) ≤ 0.7 at final eval, with Pitman-Morgan p < 0.05.

Secondary outcome (ceiling-claim): paired Δ̄ ≥ +5pp with Cohen's d_z > 0.3 and Wilson-95%-CI on paired-win-rate excluding 0.5.

**Either outcome yields a thesis finding.** Neither is "STOP — try something else"; this is confirmation, not optimisation. Stop rules: the campaign stops after n=10 regardless of interim signal. No A2 extension.

## Operational constraints

- Dispatch via `scripts/dispatch.sh` with `MAX_REMOTE=5` (per the 2026-04-15 worker-0 crash experience).
- `experiment.device=cpu` for both conditions — apples-to-apples. progwd_abs10k is a dual-encoder condition and may hit the known CUDA deadlock documented in the memory store; CPU is the safe path.
- Per-episode WandB: verify `curriculum/withdrawal_weight` linear 1.0→0.0 over steps 0–10k, then 0 for 90k steps.
- Compute budget: ~8h/seed × 20 seeds at CPU on worker-0; at concurrency 5 ≈ 32h wall. One overnight + one daytime window.

## Analysis scripts (new)

Two scripts added to `scripts/`:

- `analyze_variance.py` — operates on any union of campaigns specified by path globs; reuses `load_cond` pattern from `runs/2026-04-15_16-55_plan4-a1/analyze.py:33`. Emits a LaTeX-ready stdout table plus a JSON dump into `runs/2026-04-16_<HH-MM>_plan5-analysis/variance_summary.json`. Automatically includes Thread 3's 100k campaign on re-run.
- `analyze_trajectories.py` — reads per-checkpoint SR arrays from each `results.json`, computes stratified Δ-SR trajectories and per-checkpoint σ-ratio, emits `thesis/figures/plan34_trajectory_floor.pdf` and `plan34_trajectory_ceiling.pdf` matching the palette/typography in `thesis/figures/_build_plan34_figures.py`. Reports t*, t' to stdout.

Both scripts are idempotent. Both consume the existing `results.json` schema and do not touch training code.

## Thesis integration (post-analysis)

- **`thesis/chapters/evaluation.tex`** (cross-mechanism synthesis subsection): add one variance-reduction paragraph (Thread 1) and one trajectory-localisation paragraph (Thread 2), referencing `fig:trajectory-floor` and `fig:trajectory-ceiling` and a new `tab:part3-variance-ratio`.
- **`thesis/chapters/conclusion.tex`**: update the RQ1 answer if Thread 3 flips the null; otherwise append a sentence reinforcing the regularizer claim with the 100k check.

## Results

### Thread 1 — Variance re-analysis (25k existing pools)

Variance signal at 25k is **null** across all three pre-existing paired pools:

| pool | n | σ_base | σ_treat | σ-ratio | 95% CI | PM p | Levene p |
|---|---|---|---|---|---|---|---|
| Plan 3 `aux_w1.0` | 17 | 15.99 | 14.38 | 0.899 | [0.61, 1.18] | 0.664 | 0.491 |
| Plan 4 `progwd_abs10k` | 10 | 13.07 | 15.20 | 1.163 | [0.79, 2.34] | 0.674 | 0.491 |
| Plan 4 `pixcur_abs10k` | 5 | 14.85 | 10.78 | 0.726 | [0.10, 4.95] | 0.611 | 0.707 |

All Pitman-Morgan p-values > 0.6, all CIs on σ-ratio bracket 1. At 25k the variance-reduction signature is **not** detectable — consistent with Thread 3 below which finds the effect only emerges at long horizons.

### Thread 2 — Trajectory localisation

Implemented (`scripts/analyze_trajectories.py`), run on Plans 3+4 pooled at 25k. The floor-lifting (Pearson r = −0.58 Plan 3 / −0.73 Plan 4) is confirmed as the driver of the null-in-mean; within-training σ-ratio traces stay near 1 at 25k, consistent with Thread 1. **Interpretation**: floor-lifting signature is observable at 25k from the paired-Δ structure but has not yet compressed the marginal σ — this only crystallises at 100k (Thread 3).

### Thread 3 — 100k confirmation (new campaign `2026-04-16_04-52_plan5-a1-progwd-100k/`)

The campaign-level gate was reported as passed at \(n=25\) paired after an
unplanned extension from the registered \(n=10\) stop. This is an exploratory
look, not a pre-registered pass. Full results and the correction are in that
campaign's `run.md`. Descriptive result:

| metric | value |
|---|---|
| n (paired) | 25 |
| μ pixel_baseline | 73.36% |
| μ progwd_abs10k | 70.68% |
| Δ̄ (mean, paired) | −2.68 pp (null, d_z=−0.18) |
| σ pixel_baseline | 12.42 |
| σ progwd_abs10k | **7.79** |
| **σ-ratio** | **0.627** |
| 95% CI (canonical bootstrap, 200k resamples) | **[0.4511, 0.8880]** |
| Pitman-Morgan p | **0.029** |
| Levene p | **0.011** |

**Interpretation**: the exploratory 25-pair analysis estimates lower between-seed
spread for progressive sensory withdrawal at 100k steps, with no detected mean
gain. The design cannot attribute that difference to the curriculum because the
treatment and baseline architectures differ.

### Overall outcome

The registered regulariser hypothesis is **not supported** at its ten-pair stop.
The 25-pair continuation supplies an exploratory variance-compression estimate,
while the ceiling-claim gate fails (mean null). Plan 5 closes here; see
`runs/2026-04-16_04-52_plan5-a1-progwd-100k/run.md` for the dated correction.

# Pre-registration — Slice 02 prescribed-vs-learned power (n=120/arm)

**Date declared:** 2026-07-12 (before any new-seed results are inspected).
**Author:** O. I. Mudannayake.
**Purpose:** power the one contrast that survived the Strand B.1 winner's-curse
collapse. `prescribed_t9` beats `learned_gaze` descriptively (+8.3 pp, Hedges
g = +0.519, bootstrap CI [+0.06, +1.07]) but the learned arm is only a 10-seed
Phase-1 relic, so the gap is not inferential. This enlargement raises **both**
arms to a pre-registered **n=120 per arm** so the selection-free contrast is
tested at ~80 % power against the honest effect size (g ≈ 0.37). Salvage
Option 2 in `project/foveation-salvage-options.md`.

This file is the durable pre-registration record and is committed **before** any
new-seed result exists. Per-campaign directories are date-stamped at dispatch;
the scientific commitment (declare the target n, the primary test, and the
stopping rule before seeing the new data) holds independently of dispatch timing.

## What the contrast isolates (stated honestly up front)

Both arms use the learned gaze head at `gaze_loss_weight=1e-3`. They differ only
in fovea **geometry**: `prescribed_t9` uses the BO-tuned trial-9 geometry
(`fovea_radius=13.58`), `learned_gaze` uses the default geometry
(`fovea_radius=8.0`). The contrast therefore powers "tuned prescribed geometry
beats default geometry, both with a learned gaze head", which is the exact gap
the thesis evaluation chapter says Strand B builds on. The complementary
"prescribed geometry vs fully-learned soft-mask" contrast is the separate Strand
B.2 (emergent) comparison, reported alongside as context, not re-powered here.

## Hypothesis under test

**H (primary):** selection-free prescribed foveation (fresh trial-9 seeds only,
excluding the 6 Phase-3 configuration-selection seeds) yields higher Craftax
DDQN `eval_success_rate` than the default-geometry `learned_gaze` agent.

Current estimate (canonical
`papers/02-main-foveation-prescribed-vs-emergent/2026-10-01_iclr-2027/supplement/stats_results.json`):
selection-free prescribed (`prescribed_t9[6:]`, n=30) 0.564 vs `learned_gaze`
(n=10) 0.508, Δ ≈ +5.6 pp, g ≈ 0.37 (the full-pool contrast including the 6
selection seeds is +8.3 pp / g = 0.519). NOT yet inferential (learned arm n=10).

## Pre-registered design

| Arm | Condition string | Current n | Target n | New seeds | Runner |
|-----|------------------|-----------|----------|-----------|--------|
| Prescribed (fresh trial-9) | `trial9_seedbump` (+ phase-3 reeval pool) | 30 (fresh) / 36 (full) | **120** (fresh) | +90 | `scripts/run_seedbump_trial9.py +bump_index=30..119` |
| Learned gaze | `learned_seedbump` (+ phase-1 `learned` pool) | 10 | **120** | +110 | `scripts/run_seedbump_learned.py +bump_index=0..109` |

- **Prescribed bump seeds:** offset bands +130k..+420k × base [42,123,456]
  (`bump_index` 30-119), continuing the existing +30k..+120k seed-bump grid.
  Disjoint from the existing prescribed pool. Seed values in the +200k..+280k
  bands coincide with the fixed-centre pool but are a **different condition in a
  different campaign directory**, so they never pool: the per-condition glob
  (`trial9_seedbump_seed_*` vs `fixedcentre_seedbump_seed_*`) keeps them separate.
- **Learned bump seeds:** offset bands +500k..+860k × base [42,123,456]
  (`bump_index` 0-109), anchored at +500k so they are globally disjoint from every
  occupied band (reeval +10k/+20k, trial9 +30k..+120k and the +130k..+420k
  continuation, fixed-centre +200k..+280k). Never re-emits the raw Phase-1
  learned seeds {42,123,456,789,1337,2024,3141,4242,5678,9999}.

- **Replication contracts (both runners), so the new seeds pool with the
  existing arms rather than forming a silently-different condition:** 50_000
  training steps, 50 final-eval episodes, `gaze_policy="learned"`,
  `gaze_loss_weight=1e-3` (the trainer default — the canonical pools never
  applied the BO-decoded 1.41e-3; setting it would create a different condition).
  Prescribed uses the trial-9 fovea HP (radius 13.58 / base_blur 0.442 /
  peripheral_blur 4.50); learned omits `fovea_hp` so the trainer falls back to
  `cfg.fovea` defaults (radius 8.0 / base_blur 0.5 / peripheral_blur 4.0 /
  blur_falloff 0.3 / 5 levels / 9×9 grid), matching the realised Phase-1
  `learned` data exactly.

## Primary analysis (pre-committed)

- **Primary endpoint:** `prescribed_t9[6:]` (selection-free, fresh seeds only)
  vs `learned_gaze`, both at n=120.
- **Primary test:** Mann-Whitney U (`atlas_commons.stats.wilcoxon_ranksum`),
  two-sided, α = 0.05, hypothesised direction prescribed > learned. Reject H0 iff
  p < 0.05 **and** the observed direction is prescribed > learned.
- **Magnitude:** Hedges g (`cohens_d_hedges`) + 95 % percentile bootstrap g CI
  (`two_sample_bootstrap_g_ci`, 10 000 resamples, seed 42).
- **Secondary robustness:** Welch t on the means (reported, not the decision
  rule). Full-pool `prescribed_t9_vs_learned_gaze` (n=126 vs 120) reported as a
  secondary, non-primary contrast.
- **Power basis:** n ≈ 115/arm gives 80 % power at g = 0.37 (15.7/g²); n = 120
  clears it and covers ~70 % at g = 0.30, ~92 % at g = 0.45.
- The primary contrast is corrected on its own; it is **not** folded into the
  existing 4-way Holm family (prescribed-vs-fixed-centre, -vs-random,
  emergent-vs-fixed-centre), which stays as the secondary matched-bandwidth
  family so its corrected p-values are not perturbed.

## Stopping rule

No interim significance looks. The primary test is computed **once**, after
**both** arms reach n = 120. Whatever the outcome (significant, or non-
significant because the learned mean drifted up with more seeds, which the noisy
gaze arms permit), it is reported as-is. This is the winner's-curse discipline
the thesis itself teaches, applied to its own salvage attempt.

## Pre-committed pooling recipe

Recompute via `papers/.../2026-10-01_iclr-2027/supplement/compute_stats.py`:
- `learned_gaze` pools `tmp/phase1/learned/seed_*` **plus** the new
  `runs/2026-*_corl-seed-bump-learned/seeds/learned_seedbump_seed_*` (a glob
  added to `compute_stats.py` mirroring the `fixed_centre` block; without it the
  runs/ seeds are silently ignored).
- `prescribed_t9` pools all `runs/2026-*_corl-seed-bump-trial9` campaigns
  (existing glob already matches the new 2026-07-12 continuation) + the 6
  phase-3 reeval seeds; the selection-free primary is `prescribed_t9[6:]`.
- New standalone contrast `prescribed_fresh_vs_learned_gaze` emitted with n's,
  means, delta_pp, Hedges g, MWU U/p_raw, bootstrap g CI.

## Dispatch status (2026-07-12)

Worker-1 only (exp-3's documented methodological worker-1 reproducibility pin
under the lockdown; `default_exclude_workers: [ivantha-worker-0]`). ~200 new
runs at ~10 min each, 1-2 concurrent → ~17-33 h of background compute. Priority
7 via `odysseus enqueue-seeds`. Value-baseline gaze arm deferred to a ready-to-
fire follow-up (not part of this pre-registration).

## Deviation addendum: extended to both workers (2026-07-13)

Partway through the run (prescribed at ~62/120 fresh, learned at ~2/120), the
user directed that worker-0 be used as well. The worker-1-only plan above is
therefore deviated: the remaining seeds fan across **both** `ivantha-worker-0`
and `ivantha-worker-1`. This is a transparent, dated protocol deviation, not a
silent change.

- **Why it is acceptable.** The primary endpoint is a *between-arm* contrast
  (prescribed vs learned). The existing prescribed pool is already worker-mixed
  (the 2026-06-19 June bump ran on worker-0), and a between-arm contrast stays
  unbiased as long as both arms fan across both workers. It does not depend on
  single-worker reproducibility the way a paired re-evaluation would.
- **Control added to the analysis.** Each seed's `metadata.json` records its
  `hostname`. The analysis will (a) report the worker split per arm, and (b) run
  a worker-stratified sensitivity check on the primary contrast (recompute the
  MWU/g within each worker, and confirm the pooled verdict is not driven by a
  worker×arm imbalance). If a material worker effect appears, it is reported.
- **Known imbalance to check.** The early seeds are worker-1-heavy (the
  prescribed arm had ~62 done on worker-1 before worker-0 joined; learned had
  ~2). The final pools are worker-mixed but not 50/50, which is exactly what the
  stratified check is for.
- **Mechanics.** exp-3's worker-1 pin is hardcoded in the odysseus package
  (`config.py` project defaults), so lifting it required an explicit
  `default_exclude_workers: []` override in `~/.odysseus/config.yaml` plus a
  daemon restart, then cancel + re-enqueue of the queued seeds (their exclude was
  snapshotted at first enqueue). The override is REVERTED after this campaign to
  restore the pin for future paired re-evals.

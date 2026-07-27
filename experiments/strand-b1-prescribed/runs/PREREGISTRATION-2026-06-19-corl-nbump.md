# Pre-registration — Slice 02 foveation n-bump (n=18/n=10 -> n=36/arm)

**Date declared:** 2026-06-19 (before any new-seed results are inspected).
**Author:** O. I. Mudannayake.
**Purpose:** raise the two core arms of the prescribed-vs-fixed-centre foveation
headline to a pre-registered **n=36 per arm** so the +10.8 pp gap is tested at
~80-90 % power (g ~= 0.63), directly attacking the "not significant post-Holm"
problem flagged in `project/todo.md` §0 and `papers/02-.../README.md`.

This file is the durable pre-registration record. Per-campaign `run.md` files
(written at dispatch) reference it. It is dated independently of dispatch timing
because the scientific commitment — declare target n and stopping rule **before**
seeing the new data — must hold even though dispatch is currently blocked on
worker-1 being offline.

## Hypothesis under test

H: prescribed foveation (trial9 fovea HP + learned gaze) yields higher Craftax
DDQN `eval_success_rate` than the fixed-centre baseline. Current estimate
(canonical `papers/02-.../closed/2026-05-29_corl-2026/scripts/stats_results.json`):
prescribed_t9 0.640 (n=18) vs fixed_centre 0.532 (n=10), Δ = +10.8 pp, g ~= 0.63,
NOT significant after Holm correction.

## Pre-registered design

| Arm | Condition string | Current n | Target n | New seeds | Runner |
|-----|------------------|-----------|----------|-----------|--------|
| Prescribed-fovea | `trial9_seedbump` (+ phase-3 reeval pool) | 18 | **36** | +18 | `scripts/run_seedbump_trial9.py +bump_index=12..29` |
| Fixed-centre | `fixedcentre_seedbump` (+ phase-1 pool) | 10 | **36** | +26 | `scripts/run_seedbump_fixedcentre.py +bump_index=0..25` |

- **Prescribed bump seeds:** offset bands +70k..+120k × base [42,123,456]
  (`bump_index` 12-29), continuing the existing +30k..+60k seed-bump grid.
- **Fixed-centre bump seeds:** offset bands +200k..+280k × base [42,123,456]
  (`bump_index` 0-25); anchored at +200k so they are disjoint from both the raw
  Phase-1 seeds {42,123,456,789,1337,2024,3141,4242,5678,9999} and every trial9
  offset band. Verified disjoint (smoke check, 2026-06-19).
- **Replication contracts (both runners):** 50_000 training steps, 50 final-eval
  episodes; prescribed uses trial9 fovea HP + learned gaze at glw=1e-3 (default,
  matching the existing pool); fixed-centre uses `cfg.fovea` defaults +
  `gaze_policy="fixed_center"` at centre tile 40 (matching the realised Phase-1
  `fixed_center` data, NOT the drifted source default of 100 eval episodes).

## Stopping rule

- **No interim looks.** New-seed `eval_success_rate` values are not inspected,
  and the headline is not recomputed, until **both** arms reach n=36.
- No optional stopping, no seed bumps beyond the pre-registered n=36 per arm.
  (Optional-stopping optics on a winner's-curse-methodology portfolio would be
  self-defeating — see `project/todo.md` §"Do NOT run".)

## Pre-committed analysis

When both arms complete: pool ALL `*_corl-seed-bump-trial9` campaign dirs +
phase-3 reeval (prescribed) and `*_corl-seed-bump-fixedcentre` + `tmp/phase1/
fixed_center` (fixed-centre); recompute mean, BCa CI, Hedges g, and the
Holm-corrected primary contrast at n=36 in `papers/02-.../scripts/compute_stats.py`
(its `len(bump)==12` assertion and `glob[-1]` selection must be generalised
first). The +10.8 pp point estimate **may shrink again** at larger n (it fell
+19.5 -> +10.8 pp at the last bump); the outcome is decided by the data.

## Dispatch status (2026-06-19)

Both runners are implemented and smoke-tested; dispatch is **blocked**: exp-3 is
hard-pinned to `ivantha-worker-1` (`default_exclude_workers: [ivantha-worker-0]`),
and worker-1 is offline (hard hang, requires the physical reset button — see
`~/knowledge/troubleshooting/worker_1_psu_transient_hangs.md`). Awaiting a
routing decision (reset worker-1 vs reroute to worker-0).

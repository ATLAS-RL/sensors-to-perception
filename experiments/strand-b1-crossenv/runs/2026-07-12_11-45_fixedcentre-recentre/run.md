# Run: fixed_centre re-run with corrected centre tile (audit F3)

**Campaign:** `2026-07-12_11-45_fixedcentre-recentre`
**Date:** 2026-07-12 | **Status:** CLOSED (15/15 done, 0 failed; ran serial on worker-0, worker-1 hard-hung throughout)
**Supersedes:** the `fixed_centre` arm of [`2026-06-20_01-40_slice02-crafter-crossenv`](../2026-06-20_01-40_slice02-crafter-crossenv/run.md)

## Why

The 2026-07-11 code audit (finding F3; see `project/research-log/2026-07-12-code-audit-fixes/`)
found that the "centre" tile was computed as `num_tiles // 2`, which is the geometric centre
only for odd grids (Craftax 9x9 -> 40). On Crafter's even 8x8 grid it yields tile 32 =
(row 4, col 0), the **left edge**. The 2026-06-20 campaign's `fixed_centre` arm therefore
foveated the left edge for the whole rollout, via both the env default
(`crafter_wrapper.py:152/:177`, from `_FoveationCore.center_tile`) and the per-step driver
(`configs/default.yaml` `gaze.fixed_tile_idx: 32`, sent through `set_gaze` every step).
The `prescribed_t9` arm uses the learned gaze head; tile 32 only set the pre-first-`set_gaze`
reset default, so its per-seed results stand.

## Provenance

- Published 2026-06-20 numbers were produced at code state `eca6def` (src/ unchanged through
  `8010b5c`). No commit between the original campaign and this one touches `src/` except the fix.
- Fix commit: `87047a5` — centre tile `(g//2)*g + g//2` (= 36 on 8x8), config 32 -> 36,
  agent/trainer fallbacks 40 -> 36, regression tests (17/17 pass).
- This campaign: only the `fixed_centre` arm, the same 15 pre-registered seeds, same budget
  (50k steps, 50 eval episodes), same command template as 2026-06-20.
- Env snapshots: `env.lock` (Mac), `env-worker-0.lock` (worker-0: torch 2.12.1, crafter 1.8.3).
  Worker python env is the same venv used by the 2026-06-20 campaign (worker-to-worker rsync'd
  then; untouched since per venv mtimes).
- **worker-1 is DOWN** (tailnet offline since ~11:07, the known PSU-transient hard-hang; needs
  the physical reset button). Paused in odysseus (`pause-worker`) so admission does not burn
  attempts; campaign runs serial on worker-0 (max_per_worker=1), ~15 x ~8 min = ~2 h.

## Arms / seeds

- `fixed_centre`, gaze pinned to tile **36** = (4, 4) (true centre; one of the four central
  tiles of the even grid), default fovea HPs — otherwise identical to 2026-06-20.
- Seeds: `[42,123,456,789,1337,2026,7,99,314,1618,2718,161,8128,5040,496]` (the pre-registered
  list; no substitutions).

## Analysis plan (declared before results)

Two contrasts, computed by `scripts/analyze_crossenv.py` + paired stats:

1. **Headline (paired, primary):** corrected `fixed_centre` (this campaign) vs the existing
   `prescribed_t9` per-seed results from 2026-06-20, paired by seed, n=15. Same estimators as
   the original run.md: paired mean diff, Hedges g, BCa 95% CI, sign test, Wilcoxon, paired t.
2. **Bug-effect estimate (paired, secondary):** corrected `fixed_centre` vs the old tile-32
   `fixed_centre` (2026-06-20), paired by seed, n=15. Quantifies what mis-centring cost the
   baseline.

Cross-campaign caveat: the two arms in contrast 1 were produced ~3 weeks apart at different
code SHAs (`eca6def` vs `87047a5`); the only results-affecting delta is the centre-tile fix
(verified via `git log eca6def..87047a5 -- src/`). Worker assignment differs (worker-0 only vs
both workers); treated as noise, same regime as the original campaign. Training is CUDA
non-deterministic, so pairing shares environment seeds, not trajectories — identical to the
original design.

## Results

All 15 seeds completed on worker-0, 0 failed, 0 substitutions. Stats computed by
`analyze_recentre.py` (this dir; cross-campaign variant of `scripts/analyze_crossenv.py`,
same estimators), output in `analysis.json`.

**Contrast 1 — headline, prescribed_t9 vs corrected fixed_centre (paired, n=15):**

| arm | final success (mean +/- sd) |
|---|---|
| `prescribed_t9` (2026-06-20) | 0.415 +/- 0.204 |
| `fixed_centre` tile 36 (this campaign) | 0.425 +/- 0.212 |

Paired delta = **-0.011** (-1.1 pp), Hedges g = -0.05, BCa 95% CI [-0.143, +0.096],
Wilcoxon p = 0.98, paired t p = 0.87, prescribed wins 7/15 (sign test p = 1.0).

**Contrast 2 — bug effect, corrected fixed_centre vs old tile-32 fixed_centre (paired, n=15):**

Corrected 0.425 +/- 0.212 vs tile-32 0.461 +/- 0.174; paired delta = -0.036 (-3.6 pp),
g = -0.18, BCa 95% CI [-0.164, +0.088], Wilcoxon p = 0.44, corrected wins 8/15
(sign test p = 1.0). The mis-centred and true-centre baselines are statistically
indistinguishable; if anything the edge tile scored (non-significantly) higher.

## Conclusion

The cross-environment null is **robust to the recentring**. Against the correctly
centred baseline the prescribed geometry shows no advantage (-1.1 pp, p = 0.98); the
published -4.7 pp (vs the mis-centred baseline) mildly overstated the prescribed
deficit because the buggy left-edge baseline happened to score higher, itself within
noise (contrast 2). Fixed-gaze placement does not measurably matter on Crafter, which
is consistent with the broader reading: the Craftax foveation gain does not transfer,
and prescription helps in an environment-specific way. Thesis headline updates
-4.7 pp / p = 0.61 -> **-1.1 pp / p = 0.98** (direction and conclusion unchanged).

The corrected contrast is now canonical for the thesis and slice-02; the old
`fixed_centre` arm is quarantined as superseded (see the 2026-06-20 run.md addendum).

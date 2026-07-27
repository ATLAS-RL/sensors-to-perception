# Run: Slice 02 Crafter cross-environment replication

**Campaign:** `2026-06-20_01-40_slice02-crafter-crossenv`
**Date:** 2026-06-20 | **Status:** CLOSED — 30/30 seeds done, 0 failures.
**Pre-registration:** [`PREREGISTRATION.md`](PREREGISTRATION.md) (declared before full data collection).

## Purpose

Test whether exp-3's headline contrast — *prescribed foveation beats fixed-centre* (+10.8 pp pooled n=18 on Craftax-Classic) — replicates when the **same DDQN learner** runs on a **second environment, Crafter**. Removing the documented single-environment tier-1 blocker for the Slice 02 (ICLR 2027) flagship was the goal; the cross-env test was designed to learn this now rather than from a reviewer.

## Method

- **New standalone sub-project** `exp-3-crafter-crossenv/` (vendored, mirrors the `paired-offset-reevaluation/` precedent): exp-3's DDQN agent / dueling-Q-with-gaze-head / replay buffer / trainer / runner / composite reward vendored verbatim as the `src/` package; exp-7's Crafter foveation (`_FoveationCore`, `FoveatedCrafterEnv`) vendored for the environment. A new `CrafterFoveatedEnv` adapter bridges Crafter's legacy 4-tuple + `info["achievements"]` dict to the gymnasium 5-tuple + Craftax-shaped `info` the trainer expects.
- **Geometry change:** 64-tile (8×8) gaze grid, centre tile 32 (exp-3 used 81-tile / 9×9 / centre 40). Confirmed healthy 64-way learned gaze head (entropy ≈ 4.1 ≈ ln 64).
- **Two arms, 15 seeds each, 50k steps, 50 eval episodes:**
  - `prescribed_t9`: learned gaze + exp-3 trial-9 winner fovea HPs (radius 13.577, base_blur 0.442, periph 4.503), gaze_loss_weight 1e-3.
  - `fixed_centre`: gaze pinned to centre, default fovea HPs.
- Seeds: `[42,123,456,789,1337,2026,7,99,314,1618,2718,161,8128,5040,496]` (pre-registered).
- **Reward:** exp-3's composite intrinsic+extrinsic, with `tracked_items` expanded to Crafter's 22 achievements.

## Result — NULL (does not replicate)

| Arm | n | eval success rate (mean ± sd) |
|---|---|---|
| prescribed_t9 | 15 | 0.415 ± 0.204 |
| fixed_centre | 15 | 0.461 ± 0.174 |

- **Paired difference (prescribed − fixed-centre): −0.047** (slightly favours fixed-centre).
- Hedges g = **−0.20**; BCa 95% CI on the paired diff = **[−0.18, +0.05]** (includes 0).
- Sign test: prescribed wins **6/15** seeds (p = 0.61). Wilcoxon p = 0.61; paired t p = 0.44.
- Per-seed spread is wide (prescribed 0.08–0.70; fixed 0.22–0.84) — the endpoint is **not** saturated, so it discriminates; the effect is simply absent.

**The Craftax +10.8 pp prescribed-foveation advantage does not transfer to Crafter.** This is consistent with exp-7's independent finding that prescribed foveation is null/negative on Crafter (Δ-IRIS), and with exp-7's observation that prescribed foveation inflates cross-seed variance. Foveation's benefit appears **Craftax-specific**, not a robust cross-environment effect.

## Implications for Slice 02

- Cross-env replication **fails**, so it does **not** remove the single-environment blocker by replication. Honest negative.
- Pivots the Slice 02 narrative toward the prescription-vs-learnability **dissociation** (the emergent soft-mask control failing at every β, exp-4), which does not depend on the foveation point estimate, rather than a "two-env replicated win" claim.
- Decision deferred to the publication-strategy review; the data is the data, per the portfolio's own thesis.

## Limitations

- The trainer's `results.json` stores only `eval_success_rate`, not per-achievement counts, so the pre-registered **secondary Crafter-score** (per-achievement geo-mean) could not be computed without re-instrumenting eval. Primary endpoint (any-achievement success rate) is reported and is discriminative.
- 50k-step budget (matched to exp-3's seedbump); gaze_loss_weight at the trainer default 1e-3 (exp-3's as-run value, not the searched 1.41e-3).

## Infrastructure notes

- **Both workers used** (new odysseus project `exp-3-crafter-crossenv`, no worker pin). worker-0 (4 slots) + worker-1 (3 slots).
- **worker-1 venv:** torch install failed 3× on flaky PyPI downloads; fixed by worker-to-worker rsync of worker-0's working 5.2 GB venv over the fleet SSH mesh (identical venv path + generic cpython-3.11 symlink → relocatable).
- **worker-0 thermal:** Ryzen 9 9950X (uncapped) hit 94 °C CPU driving 4 concurrent CPU-bound Crafter envs (GPU training confirmed throughout — NN resident in GPU memory). Reduced worker-0 `max_per_worker` 4→2 (daemon restart, running tasks survived) → cooled to ~80 °C, both GPUs still training. **worker-0 concurrency restored to 4 after the campaign.**
- Per-seed `results.json` + `.odysseus_progress.json` sidecar; logs under `~/.odysseus/logs/`.

---

## Addendum 2026-07-12: fixed_centre arm superseded (audit F3)

**Provenance.** These results were produced at code state `eca6def` (src/ unchanged
through `8010b5c`). The 2026-07-12 audit found the "centre" tile was computed as
`num_tiles // 2` = 32 = (row 4, col 0), the LEFT EDGE of the 8x8 grid, via both the
env reset default and `gaze.fixed_tile_idx: 32` (sent per-step). The `fixed_centre`
arm above therefore foveated the left edge for the whole rollout and understates a
true centre-locked baseline. The `prescribed_t9` arm (learned gaze) is unaffected
beyond the pre-first-`set_gaze` reset frame; its per-seed results stand.

Fix: commit `87047a5` (centre 36 = (4,4), config + core + fallbacks + regression
tests). Corrected re-run of the fixed_centre arm at the same 15 pre-registered seeds:
[`../2026-07-12_11-45_fixedcentre-recentre/`](../2026-07-12_11-45_fixedcentre-recentre/run.md)
— its run.md carries the superseding paired stats (headline contrast vs the standing
prescribed_t9 results, plus the corrected-vs-tile-32 bug-effect estimate). The NULL
direction of this campaign is expected to survive or strengthen (a mis-centred
baseline is a weaker baseline and still won).

**Outcome (same day, 15/15 done).** The null survived but the anticipated direction
of the correction did not: the true-centre baseline scored 0.425 +/- 0.212, the
mis-centred tile-32 arm 0.461 +/- 0.174 (paired -3.6 pp, Wilcoxon p = 0.44,
indistinguishable), so mis-centring had not weakened the baseline; fixed-gaze
placement does not measurably matter on Crafter. Corrected headline: prescribed
-1.1 pp vs corrected fixed_centre (g = -0.05, Wilcoxon p = 0.98), superseding the
-4.7 pp / p = 0.61 above. Conclusion unchanged: the Craftax gain does not transfer.

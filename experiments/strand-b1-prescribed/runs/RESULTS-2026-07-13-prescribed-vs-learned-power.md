# Results — Slice 02 prescribed-vs-learned power (n=120/arm)

**Date:** 2026-07-13. Pairs with `PREREGISTRATION-2026-07-12-prescribed-vs-learned-power.md`.
Analysis run once **both** arms reached the pre-registered n=120 (the pre-committed
stopping rule; no interim looks were acted on).

## Headline: the pre-registered primary is NULL (and sign-flipped)

    prescribed-fresh 0.550 (n=120)  vs  learned-gaze 0.567 (n=120)
    Delta = -1.7 pp   Hedges g = -0.128  [-0.386, +0.125]   MWU U = 6764.5   p = 0.418

The observed direction is prescribed < learned, the opposite of the hypothesised
prescribed > learned, so H0 is not rejected on either criterion (p >= 0.05 **and**
wrong sign). The descriptive +5.6 pp / g = +0.367 edge seen at the underpowered
n=30-vs-10 snapshot was a winner's-curse artifact on the 10-seed learned arm:
powering the learned arm from n=10 to n=120 raised its mean 0.508 -> 0.567, which
erased and then reversed the gap. This is the exact risk the pre-registration named
("the learned mean may drift up with more seeds, which the noisy gaze arms permit").

## Worker-stratified sensitivity check (pre-committed deviation control)

Both arms were fanned across worker-0 and worker-1 (the reproducibility pin was
temporarily lifted; documented deviation). Within-worker primary contrast:

| Worker | prescribed | learned | Delta | g | MWU p |
|--------|-----------|---------|-------|-----|-------|
| worker-0 | 0.554 (n=57) | 0.579 (n=69) | -2.5 pp | -0.204 | 0.296 |
| worker-1 | 0.547 (n=63) | 0.561 (n=41) | -1.4 pp | -0.099 | 0.821 |

Same sign on both boxes, both non-significant, small |g| on each. There is a mild
~2 pp worker main effect (both arms score slightly higher on worker-0) but it hits
both arms symmetrically, so the between-arm contrast is unaffected. **The pooled
null is not a worker x arm artifact; adding worker-0 did not bias the result.**

## Secondary / context (full recompute at n=120)

- `prescribed_t9` (n=126) vs `learned_gaze` (n=120): Delta = -0.8 pp, g = -0.062, p_holm = 1.0 (NS)
- `prescribed_t9` vs `fixed_centre`: Delta = +2.8 pp, g = +0.189, p_holm = 1.0 (NS)
- `prescribed_t9` vs `random_gaze`: Delta = +1.5 pp, g = +0.099, p_holm = 1.0 (NS)
- `pixel_baseline` 0.680 dominates every foveation variant (prescribed -12.1 pp, g = -0.833)

No foveation variant separates from plain pixels, and prescribed geometry does not
beat a default-geometry learned gaze head.

## Dispatch incident: worker-0 results stranded (odysseus #14)

All 200 tasks exited 0 (`done=200 failed=0`), but worker-0's `runs/` is a plain
local directory rather than the Mac-mount symlink worker-1 uses, so worker-0's 108
completed `results.json` stranded on its local disk and the Mac undercounted
(learned 41, prescribed 81) until a manual `rsync` recovered them (-> learned 110,
prescribed 120, both arms at target). Filed `ATLAS-RL/odysseus#14`; the worker-1
reproducibility pin was restored after the campaign.

## Interpretation

**Salvage Option 2 fails.** The one contrast that survived the Strand B.1
winner's-curse collapse does not survive proper powering: the powered result is a
clean, pre-registered, worker-robust null. Reported as the honest bound per the
pre-registration's ns branch. The methodological win stands: pre-registration plus
full powering caught what would otherwise have shipped as a false-positive headline
at n=30/10. There are no thesis-chapter edits from this (results freeze); the
outcome lands in the papers / viva narrative as a null, not a new claim.

## Provenance

- Canonical stats: `papers/02-main-foveation-prescribed-vs-emergent/2026-10-01_iclr-2027/supplement/stats_results.json` (regenerated at n=120).
- Per-seed table: same directory, `per_seed_success.csv`.
- Data: `exp-3-foveated-vision/runs/*_corl-seed-bump-{learned,trial9}/`.

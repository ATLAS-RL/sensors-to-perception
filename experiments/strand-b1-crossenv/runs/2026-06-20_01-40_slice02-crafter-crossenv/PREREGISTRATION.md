# Pre-registration — Slice 02 Crafter cross-environment replication

**Campaign:** `2026-06-20_01-40_slice02-crafter-crossenv`
**Declared:** 2026-06-20, before any full-campaign data collection.
**Purpose:** Test whether exp-3's headline contrast — *prescribed foveation beats fixed-centre* — replicates when the **same DDQN learner** runs on a **second environment (Crafter)** instead of Craftax-Classic. This removes the documented single-environment tier-1 blocker for the Slice 02 (ICLR 2027) flagship.

## Design (fixed in advance)

- **Two arms** (same DDQN learner, composite reward, 64-tile / 8×8 Crafter foveation geometry):
  - `prescribed_t9` — `gaze_policy="learned"`, exp-3 trial-9 winner fovea HPs (`fovea_radius=13.577, base_blur=0.442, peripheral_blur=4.503, blur_falloff=0.3, num_blur_levels=5`), `gaze_loss_weight=1e-3`.
  - `fixed_centre` — `gaze_policy="fixed_center"` (gaze pinned to centre tile 32), default fovea HPs.
- **Target n = 15 seeds per arm** (30 runs total). Pre-registered seed list (workspace-canonical first 10 + 5 extension):
  `[42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618, 2718, 161, 8128, 5040, 496]`.
- **Training budget:** `total_timesteps` per the campaign config (default 50k; may be raised once, before the full sweep, on the engineering-viability gate below — see "Pilot gate"). Episode cap = trainer `max_steps_per_episode` (binding), Crafter `length` set large.
- **Compute:** odysseus project `exp-3-crafter-crossenv`, eligible on **both** workers (no worker pin).

## Primary endpoint (fixed in advance)

- **Primary contrast:** `prescribed_t9 − fixed_centre` on **final eval success rate** (`final/eval_success_rate` = fraction of final-eval episodes that unlock ≥1 Crafter achievement) — the direct analog of exp-3's headline success metric.
- **Reported with:** Hedges *g* effect size, BCa 95% CI, and a paired/independent sign test. This is the single primary endpoint.
- **Secondary (descriptive, not the headline):** Crafter score (geometric mean of per-achievement success rates), `eval_avg_reward`, cross-seed σ.

## Stopping / looking rules (fixed in advance)

- **No interim looks at the prescribed-vs-fixed-centre effect.** The full n=15/arm is collected before the primary contrast is computed; no effect-direction-based early stopping.
- **Pilot gate is an engineering smoke, not an interim effect look.** A 4-run pilot (seeds `[42, 123]` per arm — the first 2 of the 15) checks only *whether the agent learns on Crafter at the chosen budget* (non-trivial eval success and/or distinct achievements unlocked across the pilot). Its decision space is: (a) proceed to the full sweep at the current budget, or (b) raise `total_timesteps` once and restart the campaign. Neither branch depends on the prescribed-vs-fixed-centre direction. The pilot's 4 runs are **pooled** into the final n=15 (they are seeds 42, 123), so the pilot consumes no extra n and introduces no optional-stopping on the effect.

## Outcome interpretation (fixed in advance)

- **Replicates** if `prescribed_t9 > fixed_centre` on the primary endpoint with a CI excluding 0 (or, given exp-3's own n=18 non-significance, a same-direction effect of comparable magnitude is reported honestly as directional support).
- **Fails to replicate** if the effect is null or reversed; this is reported as a negative cross-env result (which still informs the prescription-vs-learnability framing).
- Either way, the result is reported as-is. No metric swapping, no n extension beyond 15 without a new pre-registration.

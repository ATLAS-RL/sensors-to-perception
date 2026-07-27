# Plan 4 — Progressive Sensory Curriculum (hedged) — STOP

**Status**: completed — gate FAILED at pooled n=10, thesis reframe recommended
**Date**: 2026-04-15 / 2026-04-16
**Predecessors**: `PLAN.md` (null, n=30), `PLAN2.md` (aborted, n=3), `PLAN3.md` (null, pooled n=14)

## Outcome summary (2026-04-16)

- **pixcur_abs10k** (Plan-1 redo with absolute schedule): **STOP** at A1, n=5. Δ̄ = −6.40pp, 1/5 wins. Plan 1's null holds regardless of schedule timing.
- **progwd_abs10k** (symbolic-input withdrawal): A1 trended positive (+8.40pp, d_z=0.29 — marginal miss). A2 extension to n=10 regressed the pooled mean to +3.70pp, d_z=0.17 — **STOP** on all three gate criteria.
- **Replicated floor-lifting** across Plan 3 (aux) + Plan 4 (progwd): Pearson r(pixel_baseline, Δ-treatment) = −0.58 (Plan 3, n=14) / −0.73 (Plan 4, n=10). Lower-half pixel seeds gain +11 to +13pp; upper-half lose −5 to −12pp.
- **Publishable finding**: training-time symbolic scaffolding is a pixel-representation *regularizer*, not a ceiling-raiser. Cross-mechanism replication strengthens the claim.

See `runs/2026-04-15_16-55_plan4-a1/run.md` and `runs/2026-04-15_23-10_plan4-a2-progwd-extend/run.md` for full tables.

## Hypothesis

A training-time curriculum on the *observation space* scaffolds a pixel-only
policy that would not form under pixel-only training. Evaluation is always
pixel-only at 63×63, so any gain is a pure representational effect.

Plan 4 is a **hedge**: two independent mechanisms, one schedule lesson from
Plan 1 carried through to both. If neither beats the gate, the three-plan null
becomes the thesis chapter's headline (training-time sensory scaffolding has
no effect on Craftax pixel DQNs at 25k steps).

## Why this is not a rehash of Plans 1 – 3

| plan | mechanism | symbolic role | pixel degradation | result |
|---|---|---|---|---|
| Plan 1 | pixel-only curriculum | — | blur/res/FOV/colour (relative schedule) | null, n=30 |
| Plan 2 | symbolic distillation | teacher / replacement | — | aborted, n=3 |
| Plan 3 | auxiliary prediction | MSE target | — | null, pooled n=14 |
| **Plan 4 — progwd** | **dual-encoder** | **direct input, faded absolute** | — | untested |
| **Plan 4 — pixcur** | **pixel-only curriculum** | — | **resolution only, absolute schedule** | re-opens Plan 1 |

**Plan 1 lesson encoded**: the curriculum in both treatments is anchored to
**absolute training step**, not to a fraction of total_timesteps. Plan 1's
relative schedule was confounded by epsilon-decay and buffer-turnover timing
(also absolute). The horizon `10_000` steps means the same thing at 25k or
100k total.

## Conditions (A1)

3 conditions × 5 seeds = 15 runs, 25_000 steps each, worker-0 CPU.

| condition | mode | mechanism |
|---|---|---|
| `pixel_baseline` | `pixel_baseline` | control — fresh seeds, not shared with Plan 3 pool |
| `progwd_abs10k` | `progressive_withdrawal` | `ProgressiveWithdrawalNetwork`; symbolic weight linearly 1.0→0.0 over steps 0→10k; 0 thereafter |
| `pixcur_abs10k` | `pixel_resolution_curriculum` | pixel obs downsampled+upsampled (AREA/NEAREST); effective px linearly 16→63 over 0→10k |

Seeds: `10001, 10002, 10003, 10004, 10005`. Disjoint from every prior plan-3
pool.

## Gate (A1, pooled n=5)

**GO** if at least one treatment satisfies **all three**:
1. Δ (treatment − pixel_baseline) ≥ +5 percentage points (paired mean).
2. Cohen's d_z > 0.3.
3. Wilson 95% CI on per-seed paired wins excludes 0.5 (i.e. the sign of Δ is not consistent with a coin flip).

**STOP** if both treatments fail. Either treatment passing advances to A2;
the loser is dropped at the gate.

## Stage plan

| stage | n per cond | conds | timesteps | ≈ wallclock | action |
|---|---|---|---|---|---|
| A1 | 5 | 3 | 25_000 | ~6 h | gate; drop losers |
| A2 | 10 (extend +5) | winner + pixel | 25_000 | ~6 h | re-gate at pooled n=10 |
| A3 | 10 | winner + pixel | 100_000 | ~40 h | publication-grade run |

## Analysis protocol

Identical to Plan 3:

- Extract `eval_success_rate` from each seed's `results.json`.
- Paired Δ = (treatment − pixel_baseline), matched on seed.
- Report Δ̄, σ(Δ), Cohen's d_z, paired t, one-sided p, Wilson 95% CI on paired-wins rate.
- Also report treatment-vs-treatment (progwd vs pixcur) so the rel/abs
  schedule comparison is recorded regardless of the absolute gate outcome.

## Operational constraints

- Worker-0 had **3 crashes** on 2026-04-15 at concurrencies 7–9. Hard cap
  `MAX_REMOTE = 5` for Plan 4 dispatch. No direct-fire bumping.
- Dispatch log must use `exec >> "$LOG"` at launcher top to guarantee all
  `echo`s flush to the dispatch log (Plan 3's v4 launcher had a silent-echo
  bug that masked what was actually running).
- Both treatments log their schedule-variable per episode to WandB:
  `curriculum/withdrawal_weight` (progwd) and `curriculum/current_px`
  (pixcur). Visually verify schedules in the UI before claiming a run is
  nominal.

## Results

_To fill in after A1 lands._

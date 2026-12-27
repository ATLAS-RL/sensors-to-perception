# Strand B.3 — Progressive sensory development

Thesis Strand B.3 of *From Sensors to Perception: Prescription, Search, and the Winner's Curse in
Pixel-Based Reinforcement Learning*.

## What this tests

Does degrading an agent's early sensory input, then sharpening it over training, help? A Double DQN
on Craftax-Classic runs under biologically inspired sensory curricula, holding reward weights fixed
at the [Strand A `hand_tuned` values](../../README.md#fixed-rewards-in-b1-to-b3) (`curiosity=1.0, exploration=0.5, skill=2.0, death=5.0, entropy=0.05`) so
that only the perceptual schedule varies.

The programme also tests two privileged-perception mechanisms: an auxiliary symbolic-prediction
path, and progressive withdrawal of symbolic input to value updates.

## What progressive withdrawal changes

In Plans 4 and 5, [`progwd_abs10k`](scripts/run_plan4.py) changes **value updates only**. The [student loop](exp2/distillation/trainer.py) stores current and next symbols in replay but calls `select_action(obs)` with pixels alone. The [agent](exp2/distillation/agent.py) uses `forward_pixel_only` for greedy actions from the start, including checkpoint and final evaluation. Random exploration also needs no symbols.

For each update at environment step `t`, the current Q estimate, online next-action choice for the Bellman target and target valuation use replayed symbols with weight `max(1 - t / 10000, 0)`. From step 10,000 the symbolic features contribute zero. The dual encoder and wider head remain.

## Canonical result

**Null in mean. The registered variance test did not pass.**

The pre-registered Plan 5 variance test stopped at ten pairs and failed: Pitman–Morgan
*p* = 0.0905.

An **unplanned continuation** to 25 pairs produced an exploratory SD ratio of **0.627**, nominal
*p* = 0.0294, with a canonical 200,000-resample paired-bootstrap interval of [0.4511, 0.8880].
An earlier 1,000-resample interval, [0.4369, 0.8532], was a low draw of an unconverged estimator
and is kept only as provenance in `canonical_variance_result.json`.

That later result **does not replace the registered verdict**, for two reasons. It was not
pre-registered, and it is **capacity-confounded**: the `progwd_abs10k` condition uses a dual encoder
with a symbolic MLP branch and 1,024-dimensional fused heads, whereas the baseline uses a single
512-dimensional encoder. No same-architecture control was run, so architecture and curriculum cannot
be separated.

The thesis therefore reports B.3's variance finding as **exploratory and capacity-confounded**, not
as a confirmed variance-reduction effect.

## Retracted analysis — do not reuse

**The Plan-3/4 per-seed "floor-lifting" correlations were retracted on 2026-07-12.**

The retracted statistic was *r*(pixel, Δ) — the correlation between a seed's baseline score and its
paired delta. Those two quantities are **coupled by construction**, because the baseline is
subtracted inside the ordinate. Their null expectation is roughly **−0.71**, so a negative
correlation is what noise alone produces. It is not evidence that an intervention lifts the worst
runs.

Recomputed without the coupling, *r*(pixel, treatment) is non-significant for both mechanisms:

| Mechanism | *r* | *p* | *n* |
|---|---|---|---|
| Auxiliary prediction | +0.448 | 0.108 | 14 |
| Progressive withdrawal | −0.185 | 0.608 | 10 |

The Plan-4 "floor-lifting *r* ≈ −0.73" reading is withdrawn as a coupling artefact. Dated addenda
are in `runs/2026-04-16_04-52_plan5-a1-progwd-100k/run.md`. The same retraction applies to Strand
B.4 — see [`../strand-b4-cfs/README.md`](../strand-b4-cfs/README.md).

## GA provenance

`runs/2026-02-16_00-00_007-sensory-ga-optimization/` records a completed exploratory search
(population 12, 15 generations) over a 13-gene sensory-schedule space, and run 009 records its
top-five reevaluation. Those results informed the later hand-crafted ordering but **did not match
full perception**. The confirmatory bilevel study was deferred; the later Plan 3–5 programme uses
fixed schedules instead of a new confirmatory GA. The separate cross-space optimiser comparison is
Strand A, in [`../strand-a-reward/`](../strand-a-reward/).

## Plans, in order

| File | What it covers |
|---|---|
| [`PLAN.md`](PLAN.md) | Original 7-experiment sweep proposal; superseded as the research questions sharpened |
| [`PLAN2.md`](PLAN2.md) | First refinement |
| [`PLAN3.md`](PLAN3.md) | Auxiliary-prediction study; null in pooled mean (n=14) |
| [`PLAN4.md`](PLAN4.md) | Main 25k-step campaign; null in mean (see the retraction above) |
| [`PLAN5.md`](PLAN5.md) | 100k variance-reduction confirmation; closed 2026-04-18 |

## Layout

- `exp2/sensory/` — `schedule.py` (`SensorySchedule` with sigmoid interpolation), `wrapper.py`
  (`DevelopmentalObservationWrapper`, the 4-dimension visual transform pipeline), `conditions.py`,
  `schedule_shapes.py` (linear, step, cosine, exponential).
- `exp2/agents/` — dueling Double DQN, CNN encoder (63×63×3 → 512-d), standard and prioritized
  replay.
- `exp2/distillation/` — `DistillationDQNAgent` for the Plan 3 auxiliary-prediction conditions.
- `exp2/training/` — trainer with checkpoint evals, multi-seed runner with resumability.
- `runs/` — frozen campaign outputs, per-seed under
  `runs/<campaign>/seeds/<condition>_seed_<NNNN>/results.json`.

## Running it

```bash
uv sync && uv sync --all-extras

uv run python scripts/run_plan4.py training.total_timesteps=50000   # short smoke
uv run python scripts/run_plan3_aux.py
uv run python scripts/analyze_variance.py

uv run pytest tests/ -v
```

**Known deadlock.** The auxiliary conditions (`aux_w*`) deadlock `DistillationDQNAgent` past
`learning_starts=1000` when CUDA and the full Craftax environment are both in play. They were run on
CPU as a result. `pixel_baseline` on GPU is unaffected. Because treatment and device are coupled for
that comparison, its compute total mixes CPU and GPU time — the thesis flags this as a confound
rather than treating the arms as equivalent.

## Provenance

Source repository `exp-2-progressive-sensory-development` at commit `3136b23`, the thesis's
canonical pin for the registered-versus-exploratory variance record. See
[`../../PROVENANCE.md`](../../PROVENANCE.md).

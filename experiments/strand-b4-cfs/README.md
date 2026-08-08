# Strand B.4 — Cortical frequency scaffolding

Thesis Strand B.4 of *From Sensors to Perception: Prescription, Search, and the Winner's Curse in
Pixel-Based Reinforcement Learning*.

## What this tests

Strand B.3's pixel-blur curricula came back null. This strand tests the **wrong-domain hypothesis**:
maybe a spatial blur was simply the wrong axis, and a *frequency* curriculum grounded in cortical
rather than retinal development would work.

Two binary transforms form a 2×2 factorial:

1. **Neither** — the unmodified `pixel_baseline`.
2. **Input only** — a DCT-based discrete frequency-band curriculum, coarse-to-fine, as an analogue
   of the V1 magnocellular→parvocellular pathway.
3. **Network only** — kernel-mask receptive-field growth on the first convolutional layer, as an
   analogue of dendritic arborisation.
4. **Coupled** — both, phase-locked on a shared schedule. This was the key novel condition.

It also extends the winner's-curse reevaluation methodology to a fourth design space.

## Canonical result

**The pre-registered gate was not met.** `cfs_coupled` was required to reach Hedges' *g* ≥ +0.3 with
Holm-corrected *p* < 0.05. It scored ***g* = −0.492** — worse than the pixel baseline, not better.
Both single-axis conditions have higher point estimates than the coupled condition. This is a
negative result for the tested coupled formulation, not an isolated effect of phase-locking.

**Phase 6 probes, but does not isolate, the modest `cfs_net` point difference.** With ρ pinned at
2.5 — capacity constrained but *static*, with no growth schedule — the mean effect against
`pixel_baseline` is **0.00 pp** (Hedges' *g* = 0.000) at n=30, 25k steps. The scheduled arm's point
estimate is 1.33 pp higher, but the prospective trigger for the ablation was not crossed and the
direct contrast is non-significant. The result cannot attribute the point difference to growth.

## Conditions

`pixel_baseline`, `cfs_input`, `cfs_net`, `cfs_coupled`, plus two replication anchors:
`blur_baseline` (the Strand B.3 replication) and `cbs_baseline` (Sinha et al., NeurIPS 2020,
feature-smoothing).

Phase 2 ran Optuna BO-TPE over the two single-axis 4-D schedule-HP spaces, 48 trials each.
`cfs_coupled` was **not** searched: its Phase-1 *g* = −0.49 failed the gate, making it a
known-negative start.

## Retracted analysis — do not reuse

**The Phase 4 floor-lifting taxonomy was retracted on 2026-07-12 (audit F2).**

The retracted *r* values — `cfs_net` −0.704, `cfs_input` −0.660, `cfs_coupled` −0.499, against
anchors near −0.1 — were *r*(pixel, Δ), a statistic **coupled to its own conditioning variable**,
with a null expectation of about −0.71. The apparent ordering tracked how seed-decoupled each
treatment was from the baseline, not any floor-lifting.

Recomputed uncoupled as *r*(pixel, treatment) at n=30:

| Condition | *r* | Significance |
|---|---|---|
| `cfs_net` | +0.136 | ns |
| `cfs_input` | +0.121 | ns |
| `cfs_coupled` | +0.239 | ns |
| `blur_baseline` | **+0.434** | *p* = 0.017 |
| `cbs_baseline` | **+0.416** | *p* = 0.022 |

**No condition floor-lifts.** See the addendum in `runs/phase4_analysis.md`.

The same retraction voided the Phase 6 "dissociation" claim, which had held that capacity alone
preserves floor-lifting at *r* = −0.749. Corrected, that is −0.234 (static, ns) against +0.136
(growth, ns). A static mask with zero mean effect at coupled *r* ≈ −0.75 is precisely what the
artefact's null predicts. The same coupling retraction applies to Strand B.3 — see
[`../strand-b3-sensory/README.md`](../strand-b3-sensory/README.md).

## Known stale artefact

`runs/phase4_wc_catalogue.json` Panel C carries pre-run-014 Strand A reference bars (GA
reward-weight gap `0.039`). The canonical value used by Strand A and the thesis is **+0.096** in
composite-fitness units. The `cfs_net` and `cfs_input` bars in the same file (`+0.0219`, `+0.0100`)
are correct. Regenerate Panel C against run-014 before reusing this JSON. The thesis figure draws
from its own data file, already at +0.096, and is unaffected.

## Layout

```
exp6/
├── sensory/       SensorySchedule (extended), DevelopmentalObservationWrapper (+DCT),
│                  frequency.py (DCT band-pass)
├── agents/        Double DQN + replay
│   └── networks/  CNNEncoder (kernel-mask schedule), DuelingQNetwork
├── training/      trainer with schedule hooks, deterministic pixel-only eval
├── environments/  CraftaxWrapper
├── rewards/       extrinsic-only, per the Strand A winner's-curse finding
├── analysis/      statistics, winners_curse, floor_lifting, aggregate
└── utils/         seed list (re-export shim over atlas_commons.runtime.seed_lists)
```

Phase-by-phase execution, gate decisions, and compute budget are in [`PLAN.md`](PLAN.md).

## Conventions

- **Seed list**, first 10, shared with Strands A and C:
  `[42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618]`, extended deterministically to n=30 for
  Phase 1.
- **Extrinsic-only reward.** Intrinsic modules are disabled here, following Strand A's
  winner's-curse-corrected finding that extrinsic-only wins.

**DCT versus blur interaction.** In `cfs_input`, the DCT stage *replaces* the Strand B.3 blur stage
rather than augmenting it. In `blur_baseline`, DCT is disabled. In `cfs_coupled`, only DCT plus the
kernel mask apply, with no blur. The observation-pipeline branches are mutually exclusive per
condition, and must stay that way.

## Running it

```bash
uv sync && uv sync --all-extras
uv run pytest tests/ -v
uv run python scripts/analyze_phase{1,2,3}.py runs/<phase-dir>
```

## Fitness

```
fitness = 0.4 * success_rate + 0.3 * efficiency + 0.3 * normalized_reward
```

This is the Phase-2 configuration-search and Phase-3 reassessment objective. The headline treatment
gates are success-rate contrasts.

## Provenance

Source repository `exp-6-cortical-frequency-scaffolding` at commit `c6e55b7`, the thesis's audited
pin. See [`../../PROVENANCE.md`](../../PROVENANCE.md).

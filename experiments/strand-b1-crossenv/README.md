# Strand B.1 cross-environment — Crafter replication

Cross-environment replication of Strand B.1, for the thesis *From Sensors to Perception:
Prescription, Search, and the Winner's Curse in Pixel-Based Reinforcement Learning*.

## What this tests

Does Strand B.1's headline — prescribed foveation beating a fixed-centre comparator — survive a
change of environment? The prescribed-foveation Double DQN is ported from Craftax-Classic to
**Crafter** (Hafner, 2021), a second open-world substrate.

The learner is held constant on purpose. The entire Strand B.1 `exp3/` tree is vendored **verbatim**
behind a Crafter env-seam adapter, so only the environment and the foveation geometry change:
Craftax 63×63 with a 9×9 grid becomes Crafter 64×64 with an 8×8 grid. If the result moves, it is the
substrate that moved it.

## Canonical result

**Null. The transfer does not reproduce a point advantage.**

At n=15 per arm, prescribed scores **0.415** against a corrected fixed-centre baseline at **0.425**:
a paired difference of **−1.1 pp**, Hedges' *g* = −0.05, Wilcoxon *p* = 0.98.

This is the audit-corrected figure, and it supersedes an earlier −4.7 pp / *p* = 0.61 contrast that
was measured against a mis-centred baseline (see below). Both readings are null; the correction
changes the magnitude, not the verdict.

A useful side finding: the mis-centred and true-centre baselines are themselves statistically
indistinguishable (paired −3.6 pp, *p* = 0.44). **Fixed-gaze placement does not measurably matter on
Crafter** — which is itself evidence about how much the geometry is doing.

This result supplies the thesis's "environment-specific" qualifier on the B.1 gain.

## Audit findings

**Correction of 26 December 2026.** The [June run note, line 33](runs/2026-06-20_01-40_slice02-crafter-crossenv/run.md#L33) cites a separate Δ-IRIS experiment as evidence of a null effect and increased variance. We withdraw that corroboration. Its 100k-frame summaries (Runs 003, 005 and 015) describe random collection before the first actor update. Neither their spread nor the comparison after recentring measures a trained policy. The separate checkpoint evaluation and multi-epoch study address different comparisons. This correction leaves the Double DQN results above unchanged.

**F3 — the centre tile was the left edge.** Until the 2026-07-12 fix (commit `87047a5`), the
"centre" tile on the 8×8 grid was computed as `64 // 2 = 32`, which is (row 4, col 0) — the **left
edge**, not the centre. The correct centre is **36** = (row 4, col 4), by the formula
`(g//2)*g + g//2`.

The 2026-06-20 campaign's `fixed_centre` arm therefore foveated the wrong location. The corrected
re-run is `runs/2026-07-12_11-45_fixedcentre-recentre/`. The `prescribed_t9` arm uses learned gaze
and was unaffected beyond the pre-first-`set_gaze` reset frame.

## Arms

| Arm | Gaze policy | Fovea HP | Fixed tile |
|---|---|---|---|
| `prescribed_t9` | `learned` | Strand B.1 trial-9 values, scaled to 64/8 | — |
| `fixed_centre` | `fixed_center` | config defaults | 36 (true centre) |

**Hyperparameter trap, load-bearing.** The `prescribed_t9` arm uses Strand B.1's BO-TPE **trial-9**
values — the true post-winner's-curse winner: `fovea_radius=13.577`, `base_blur=0.442`,
`peripheral_blur=4.503`, `blur_falloff=0.3`, `num_blur_levels=5`, scaled to `native_size=64` and
`grid_size=8`. Do **not** call `crafter_fovea_hp()` with its defaults: its `base_blur=0.946` and
`peripheral_blur=5.63` are the *pre*-winner's-curse values that dropped 14 pp under reevaluation.
The run script and smoke test construct `FoveaHP` explicitly with the trial-9 values.
`gaze_loss_weight` stays at the trainer default `1e-3`, not the searched `1.41e-3`.

## The environment seam

`exp3/environments/crafter_foveated_env.py::CrafterFoveatedEnv` is the highest-risk part of this
port. It is a duck-typed stand-in for Strand B.1's `FoveatedObservationWrapper`, re-presenting
Crafter in the shape the vendored trainer and reward stack expect:

- `reset() → (obs, info)` (gymnasium 2-tuple); the inner env returns obs only, so an initial
  all-zero-achievement `info` is synthesised.
- `step() → (obs, reward, terminated, truncated, info)`, translated from the inner legacy 4-tuple.
  Crafter's `done == True` means death, so `terminated = is_dead` and `truncated = False`. The
  trainer's `max_steps_per_episode` loop is the binding episode cap.
- `info` carries the Craftax-shaped keys the reward stack reads: `inventory`, `success`, `is_dead`,
  `new_achievement_this_step`, `episode_achievements`, `achievements`, `step`, `health`.
- The adapter **owns** the foveation and exposes `set_gaze` / `get_gaze` / `NUM_TILES` (= 64), so
  the trainer must not wrap it again.

**Observation normalisation.** Strand B.1's Craftax wrapper emitted float32 in [0, 1]; Crafter emits
uint8 in [0, 255]. The vendored agent casts to float *without* dividing by 255, and the CNN only
auto-divides for uint8 input — so feeding raw uint8 would have silently changed the encoder's input
distribution. The adapter normalises to float32 [0, 1] at its output boundary, keeping the learner's
input contract identical to Strand B.1.

## Layout

```
exp3/
├── environments/
│   ├── crafter_foveated_env.py   env-seam adapter (CrafterFoveatedEnv)
│   ├── crafter_wrapper.py        FoveatedCrafterEnv + DummyCrafterEnv
│   └── craftax_wrapper.py        vendored for provenance; NOT used, and jax-heavy
├── sensory/crafter_fovea.py      _FoveationCore + FoveaHP
├── training/{trainer,runner}.py  minimally edited: env seam, progress, resume
└── agents/ rewards/ design_spaces/ utils/ analysis/ baselines/   verbatim
configs/    agent/dqn (64-tile gaze, 64×64 encoder), reward/intrinsic, task/crafter
scripts/    run_crossenv.py, quick_test.py, analyze_crossenv.py
```

## Running it

```bash
uv venv && uv pip install -e ".[dev]"

python scripts/quick_test.py    # CPU smoke via DummyCrafterEnv, ~30s, no crafter needed
pytest -q                       # unit tests, no GPU

python scripts/run_crossenv.py seed=42 condition=prescribed_t9 \
    --output-dir runs/<campaign>/seeds/prescribed_t9_seed_0042 \
    --total-timesteps 50000 --final-eval-episodes 50 --device auto

python scripts/analyze_crossenv.py runs/<campaign>
```

`crafter` and its OpenGL dependencies were installed only on the training machines. Without it,
`DummyCrafterEnv` is used automatically, which is enough for the smoke path and the unit tests but
not for real training.

## Provenance

Source repository `exp-3-crafter-crossenv` at commit `6eabcd2`. The thesis pins `eca6def`
(prescribed and original arms) and `87047a5` (corrected-centre arm); `eca6def` is an ancestor of
`87047a5`, so this single export covers both. See [`../../PROVENANCE.md`](../../PROVENANCE.md).

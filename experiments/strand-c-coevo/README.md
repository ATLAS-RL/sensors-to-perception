# Strand C — Joint reward × sensory coevolution

Thesis Strand C of *From Sensors to Perception: Prescription, Search, and the Winner's Curse in
Pixel-Based Reinforcement Learning*.

## What this tests

Strand A found that extrinsic-only rewards win on the 5-D reward-weight space **under a fixed
sensor**. This strand asks whether that result is *conditional on perception*: are intrinsic rewards
a perception-compensation mechanism, visible only when sensing is non-trivial?

The test is a joint 18-D search — 5-D reward weights crossed with 13-D sensory schedules — run by
seven thesis methods: four black-box searchers and three fixed baselines under the same
winner's-curse methodology. If intrinsic rewards compensate for degraded perception, they should
win once the sensor is allowed to vary.

## Canonical result

**Extrinsic-only has the highest realised fresh-run point mean; C-H1 is not evaluable as
registered.**

Post-reevaluation on the 18-D joint space:

| Method | Post-reeval fitness |
|---|---|
| Extrinsic Only | **0.807** |
| BO | 0.795 |
| GA | 0.765 |
| Random Search | 0.754 |
| CMA-ES | 0.745 |

The surviving exploratory comparison is unmatched: Extrinsic versus GA differs by +0.0418 fitness
units, with raw Welch *p* = 0.024 and Holm *p* = 0.094. No unmatched contrast survives correction.
The intended common-random blocks were never executed, so C-H1 cannot be evaluated as registered.
C-H5, that CMA-ES closes the GA gap, is not supported descriptively.

## Interaction diagnostics

**C-H3 and C-H4 are unresolved.** The descriptive values change with the measurement axis and must
be quoted with that axis attached:

- Under the **pre-registered naive sensory mean**, the row-level interaction is η² = 0.0020.
- Under the **post-hoc polarity-aware richness axis**, it is η² = 0.0056.

The correction was necessary because the old naive mean was **not monotone in richness**:
`summarize_x_halves` now negates the blur genes and drops the timing and shape genes.

The C-H4 descriptive difference changes from −0.048 to −0.126 under the corrected axis
(*g* impoverished = −0.444, *g* full = −0.318). Neither value has a trajectory-calibrated test.
The row-permutation *p*-values and associated power curve are retired because the 40 optimiser-run
trajectories, not the 3,200 adaptively chosen rows, are the independent experimental units. C-H2's
former paired result is withdrawn for the same missing-block reason as C-H1.

## Superseded / withdrawn

The historical paired Wilcoxon comparison reported Extrinsic minus GA = +0.042 with *p* = 0.014
and was once used to call H1 supported. Do not reuse that inference. Repeated seed labels did not
define common random blocks because the seed path never reached Craftax, so the paired test and its
verdict are withdrawn.

## Executed budget differs from plan

Worth knowing before comparing against the plan document. The planned budget was 150 evaluations per
black-box optimiser (Strand A's 92 was underbuffered in 18-D), with GA `population_size=20` and
CMA-ES `popsize=20`.

**What actually ran** was a reduced protocol: `B=80` with `E_train=50`, to contain four-way
concurrent wall-time on a single RTX 3090. The full-budget `B=150` / `E_train=100` validation subset
landed only 5 of 9 tasks. **The thesis headline uses the executed B=80 numbers.**

## Design and phases

- **Design space.** 18-D joint = the 5-D `RewardWeightSpace` from Strand A (imported as an editable
  dependency) × the 13-D `SensoryScheduleSpace` ported from Strand B.3.
- **Methods.** Seven thesis methods, four searchers and three fixed baselines, with PBT deferred:
  `ga`, `random_search`,
  `bayesian_opt`, `cma_es`, `extrinsic_only`, `uniform`, `hand_tuned`.
- **Winner's-curse reevaluation.** Paired offsets +10,000 / +20,000 on the top-1 per (method, seed),
  reusing the Strand A scripts verbatim.
- **Phase 3 mechanism study.** Two-way ANOVA on the Phase 1 evaluations, plus a factorial slice on
  the top-5 configurations across four sensor regimes.

The campaign completed 2026-04-20: 70 Phase-1 cells, 80 Phase-2 reevaluation cells, and 200 Phase-3
factorial cells.

## Layout

```
exp5/
├── analysis/         statistics + interaction_analysis.py (Phase 3)
├── baselines/        the 7 optimisers
├── design_spaces/    DesignSpace protocol + reward_weights + sensory_schedules + joint
├── evaluation/       craftax + mock evaluators; joint.py
├── sensory/          ported verbatim from Strand B.3
└── utils/            WandB logging helpers
```

The DDQN agent, trainer, environment wrappers, and reward stack come from Strand A's editable
dependency (`from exp0.* import ...`), not from local packages. This repository is argparse-driven,
not Hydra-driven; optimiser parameters live as argparse defaults in `scripts/`.

Pre-registered hypotheses H1–H5 and falsification criteria are in [`PLAN.md`](PLAN.md).

## Running it

```bash
uv sync --all-extras                               # also installs the Strand A substrate editable

uv run python scripts/quick_test.py                # no-JAX MockEvaluator smoke
uv run pytest tests/ -v

uv run python scripts/run_campaign.py --budget 150 --training-episodes 100 \
    --eval-episodes 80 --max-steps 500 --device cuda
uv run python scripts/reevaluate.py --results-dir tmp/phase1 --seed-offsets 10000,20000
uv run python scripts/run_phase3_factorial.py
uv run python scripts/analyze_phase{1,3}.py
```

There is no Phase 2 analyser; Phase 2 folds into the Phase 1 outputs.

## Fitness

```
fitness = 0.4 * success_rate + 0.3 * efficiency + 0.3 * normalized_reward
```

Shared across Strands A, B.1, B.2, B.4, and C for comparability.

## Provenance

Source repository `exp-5-reward-sensory-coevolution` at commit `d9afe6c`, the thesis's audited pin.
The repository name retains its historical numbering. See
[`../../PROVENANCE.md`](../../PROVENANCE.md).

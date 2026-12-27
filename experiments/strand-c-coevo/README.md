# Strand C — Joint reward × sensory search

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

Observed fresh-run point means on the 18-D joint space. Search-method values average the two
reassessment scores within each of ten selected outputs; Extrinsic Only is a separate ten-run
Phase-1 reference sample.

| Method | Reassessment / separate reference |
|---|---|
| Extrinsic Only | **0.807** |
| BO | 0.795 |
| GA | 0.765 |
| Random Search | 0.754 |
| CMA-ES | 0.745 |

Uniform and Hand-tuned were the other two fixed Phase-1 baselines (means 0.658 and 0.631). They were
not part of the four search-versus-Extrinsic contrast family summarised here.

The surviving exploratory comparison is unmatched: Extrinsic versus GA differs by +0.0418 fitness
units, with raw Welch *p* = 0.024 and Holm *p* = 0.094. No unmatched contrast survives correction.
The intended common-random blocks were never executed, so C-H1 cannot be evaluated as registered.
C-H5, that CMA-ES closes the GA gap, is not supported descriptively.

## Interaction diagnostics

**C-H3 and C-H4 are unresolved.** The following estimates describe candidates visited during search.

Run `uv run python scripts/analyze_phase3.py --out tmp/interaction-audit`. The report and `anova.json` describe the 3,200 search evaluations in `tmp/phase1`. Each evaluation has equal weight. The JSON gives the post hoc richness grid at top level and the original 13-gene mean under `registered_axis`. In each count matrix, reward quartiles index rows and sensory quartiles index columns, both low to high.

| Sensory score | Rows per cell | Previous SS (share) | Nested SS (share) |
| --- | ---: | ---: | ---: |
| Registered mean | 183 to 220 | 0.14342 (0.00204) | 0.14607 (0.00208) |
| Post hoc richness | 175 to 217 | 0.39176 (0.00557) | 0.36558 (0.00520) |

The interaction measures how much the residual sum of squares falls when a separate mean per occupied cell replaces additive quartile effects. All 16 cells are occupied on both grids. The ranks rise from 7 to 16, leaving 3,184 residual degrees of freedom. Each share divides by the centred total fitness sum of squares (70.29121). The adjusted main effects each control for the other and need not add to the joint fit.

The `legacy_` fields reproduce the previous cell sum of squares minus both marginal sums, clipped at zero. Unequal counts invalidate that shortcut here. The original `tmp/phase3-analysis/anova.json` used the registered axis. C-H3 remains unresolved because the rows cluster within 40 optimiser trajectories. The historical row shuffle and simulations in `scripts/analyze_h3_power.py` cannot calibrate this study.

The correction was necessary because the old naive mean was **not monotone in richness**:
`summarize_x_halves` now negates the blur genes and drops the timing and shape genes.

The row-permutation *p*-values and associated power curve are retired because the 40 optimiser-run
trajectories, not the 3,200 adaptively chosen rows, are the independent experimental units. C-H2
is withdrawn because its registered selected-configuration usage analysis was not executed; the
Phase-3 one-axis substitution study does not estimate that hypothesis.

The report counts each contributing method and run label as one optimizer trajectory. Shuffling sensory labels across rows destroys the sensory main effect as well as any interaction and ignores dependence within trajectories. Only the separate simulation shuffles labels on synthetic outcomes. Disregard the row tests, power estimates and C-H3/C-H4 verdicts in the original `tmp/phase3-analysis/` archive. The separate Phase 3 substitutions have their own controls.

## Superseded / withdrawn

The historical paired Wilcoxon comparison reported Extrinsic minus GA = +0.042 with *p* = 0.014
and was once used to call H1 supported. Do not reuse that inference. Repeated seed labels did not
define common random blocks because the seed path never reached Craftax, so the paired test and its
verdict are withdrawn.

The exported `scripts/analyze_ranking_stability.py` and its generated
`tmp/phase2-analysis/{paired_vs_extrinsic,ranking_bootstrap}.{json,md}` outputs encode that retired
paired analysis. They remain in the snapshot as historical artefacts, not as current analysis
entry points or evidence. Historical `PLAN.md` and `runs/*/run.md` narratives are likewise retained
verbatim; where they conflict with this README, this canonical result and the audited thesis
supersede them.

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
- **Fresh-run reassessment.** Numerical offsets +10,000 / +20,000 on the top-1 per
  (method, seed-label), reusing the Strand A scripts. The offsets reset Python, NumPy, and Torch,
  but did not reach Craftax; Extrinsic Only came from a separate Phase-1 sample, so the
  method-versus-baseline comparisons are unmatched.
- **Interaction summary.** Exploratory two-way ANOVA projection of the Phase-1 evaluations; the
  adaptively chosen rows are clustered within optimiser trajectories.
- **Phase 3 mechanism study.** Exploratory one-axis substitutions on the top-5 configurations,
  across four reward settings and four sensor regimes.

The April campaign produced 70 Phase-1 records, 80 Phase-2 reassessments and 200 Phase-3 records in 40 cells.

## C-H4 reward quartiles

Run `uv run python scripts/analyze_phase3.py` and read the H4 table in `tmp/phase3-audit/analysis.md` or the full-precision `h4_conditional.json` beside it. The historical `tmp/phase3-analysis/` remains unchanged.

The executed analysis cut the mean of five normalised reward genes into **global** quartiles across 3,200 search evaluations. The thesis described **within-regime** quartiles computed separately in each sensory half. On each axis, rows below the median are labelled impoverished and the rest full. The registered naive axis averages all 13 sensory genes. The post hoc corrected axis reverses the two blur genes and omits five timing and shape genes.

Hedges’ g measures Q4 minus Q1 fitness, ordered by mean reward weight. All eight contrasts are negative. The magnitude gap, |g impoverished| minus |g full|, changes from +0.048 to +0.064 on the naive axis and from +0.126 to +0.118 on the corrected axis when switching from global to within-regime cutoffs. Rows cluster within 40 optimiser trajectories. C-H4 remains unresolved.

Linear quantiles put cutoff ties in the higher bin. The original binning helper puts effectively constant inputs in the first bin. No saved score tied a cutoff. The audit requires at least two rows in each of Q1 and Q4 and positive pooled sample SD. Otherwise it leaves g unestimated. The historical helper used the outermost occupied bins and returned zero for zero pooled SD. Neither fallback affected these rows.

## Phase 3 budget audit

Of 200 saved runs, 199 used 50 training episodes, 80 evaluation episodes and a 500-step cap per episode. In `top1_bayesian_opt_s2026__sensor_full_perception`, label 42 used 2 training episodes, 2 evaluation episodes and a 50-step cap. The two scored episodes totalled 100 steps. Pooling its 0.3000 with the other scores produced the historical mean of 0.71077 and Hedges’ g of −0.58068.

The other four scores average **0.81346**, a sensitivity only. The sensor control averages 0.81523 over five runs. Leave the five-run contrast unestimated. Among complete default substitutions, extrinsic-only reward had the higher mean in three of five comparisons and full perception in four of four. These seven directions in nine comparisons cannot establish component necessity, compensation or equivalence. C-H2 remains withdrawn.

Run `uv run python scripts/analyze_phase3.py --factorial-only` from this directory. It writes `tmp/phase3-audit/{factorial_summary.json,analysis.md}` separately from the original `tmp/phase3-analysis/`. The audit checks the recorded budget, completed evaluation count and run labels before estimating effects. For another protocol specify `--training-episodes`, `--eval-episodes`, `--max-steps` and `--seeds` explicitly.

This correction supersedes the substitution claims in the [April campaign record](runs/2026-04-20_03-00_004-phase3-factorial/run.md) and the [publication summary](runs/2026-04-20_12-30_007-publication-summary/run.md). Historical scores used the original sensory schedules during evaluation.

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
uv run python scripts/analyze_phase1.py
uv run python scripts/analyze_phase3.py
```

There is no current canonical Phase-2 analyser; Phase 2 folds into the Phase-1 outputs. The retained
`analyze_ranking_stability.py` is the retired historical analysis identified above.

## Fitness

```
fitness = 0.4 * success_rate + 0.3 * efficiency + 0.3 * normalized_reward
```

This is the A/C-lineage objective used for the joint search and for the fitness point means above.
It is not a thesis-wide shared outcome metric.

## Provenance

Source repository `exp-5-reward-sensory-coevolution` at commit `d9afe6c`, the thesis's audited pin.
The repository and release-directory names retain the historical “coevolution” label; the executed
method scores one joint vector at a time and does not maintain reciprocally adapting populations.
See [`../../PROVENANCE.md`](../../PROVENANCE.md).

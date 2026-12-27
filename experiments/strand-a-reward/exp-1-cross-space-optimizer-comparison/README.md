# Strand A — Cross-space optimiser comparison

Part of thesis Strand A of *From Sensors to Perception: Prescription, Search, and the Winner's Curse
in Pixel-Based Reinforcement Learning*. See [`../README.md`](../README.md) for how this and the GA
substrate fit together.

## What this tests

Seven thesis methods, four black-box searchers and three fixed baselines, against two design spaces:
the 5-gene reward-weight space from
[`../exp-0-ga-optimized-reward-weights/`](../exp-0-ga-optimized-reward-weights/), and the 13-gene
sensory-schedule space from Strand B.3. The question is whether **any** search method beats a fixed
extrinsic-only baseline once the winner's curse is corrected by paired reevaluation.

This is where the thesis's winner's-curse methodology originates; Thread T
([`../../thread-t-reeval/`](../../thread-t-reeval/)) generalises it into a standalone protocol.

The DDQN agent, intrinsic-reward stack, and trainer are **not** vendored here. They come from the
GA substrate as an editable dependency, imported as `from exp0.* import ...`.

## Random Search and the Uniform control

[Random Search](exp1/baselines/random_search.py) draws each normalised gene independently from its configured Gaussian. The [sampler](../exp-0-ga-optimized-reward-weights/exp0/ga/chromosome.py) clips values outside [0, 1] to the nearest endpoint. For example, the [blur end gene](exp1/design_spaces/sensory_schedules.py) has mean zero, so half its draws become exactly zero. The separate [Strand C implementation](../../strand-c-coevo/exp5/baselines/random_search.py) draws uniformly across all 18 normalised coordinates.

**Uniform** evaluates a single fixed candidate. Phase 1 uses decoded weights (1, 1, 1, 1, 0.1) because action entropy is capped at 0.1. Phase 2 fixes all thirteen normalised genes at 0.5.

To recover a Random Search winner, initialise NumPy’s `default_rng` with the seed in `results.json`. Draw in the saved `best_chromosome.gene_configs` order using each gene’s `initial_mean` and `initial_std`. Clip each draw and take the candidate at the first maximum of the one-based fitness history. This reproduces all ten winners in [Phase 1](tmp/phase1-full/random_search/) and all ten in [Phase 2](tmp/phase2/random_search/) to floating-point precision.

## Canonical result

**Both phases invert after fresh-run reassessment. Search does not beat not searching.**

**Phase 1** (reward-weight space, run 014, balanced n=10, pair-averaged):

| Method | Post-reeval fitness |
|---|---|
| Extrinsic Only | **0.812** |
| CMA-ES | 0.785 |
| BO | 0.768 |
| Random Search | 0.761 |
| GA | 0.721 |

Holm-corrected, Extrinsic beats GA (0.049), BO (0.0015), and Random Search (0.049). CMA-ES is
directionally consistent but not separable (0.085). **The four searchers are a statistical tie.**
The GA carries the largest search-to-fresh gap, +0.096 — roughly twice any other searcher's — but
that is a descriptive ordering and does not identify a cause.

**Phase 2** (13-D sensory-schedule space, run 015, n=10): Uniform 0.8116 ≈ Extrinsic 0.8097 >
Random Search / CMA-ES / BO near 0.80 > GA 0.7824 (rank 6). Uniform-versus-GA gives a large
Hedges' *g* = +0.87 — but **no Phase-2 pair survives Holm correction** (minimum 0.26; searcher pairs
all at 1.0). The 13-D replicate is therefore **directional, not a certified separation**. H2, that
the GA's structure closes the gap to BO, is **not supported**.

A five-run-per-method Crafter smoke test establishes code-path portability, not transfer. Random
Search and Extrinsic Only share the top point estimates, the GA moves upward, and Uniform was not
tested. Against the paired-reevaluation source, Extrinsic Only changes by less than 0.001 fitness
units.

**Phase 3** covers horizon, mechanism and transfer. Horizon and mechanism retain scaffold configs
only. The transfer axis ran in May 2026 as four cross-substrate campaigns (runs 016--019) on
MinAtar and Procgen, dispatched by `scripts/enqueue_phase3_*`; the release ships 177 seed
directories from those campaigns. Those results feed the methodology paper, not a thesis table.

## Audit findings

**F11/F12 (2026-07-12) — Phase 1 inference was recomputed.** The pre-audit headline
(0.8071 / 0.7835 / 0.7812 / 0.7694 / 0.7099) came from a single reevaluation pass and is
**superseded** by the pair-averaged figures above. The old Random-Search-above-BO mid-cluster
ordering flips under pair-averaging, though it is not significant either way (Holm 0.69).

The extended n=15 pools (GA, BO, CMA-ES with the five noise-audit seeds) give the same order, with
CMA-ES also Holm-separable. **Use the balanced n=10 for any claim**; the thesis does.

## The reevaluation noise model

Audited 2026-05-31. Any analysis built on this pipeline must account for two properties.

**It is non-deterministic at a fixed seed.** The same `(candidate, reeval_seed)` retrained twice
differs by roughly **5.3 pp on average, and by up to 34 pp**, measured over 20 shared seeds. The
cause is almost certainly CUDA non-determinism, since `torch.use_deterministic_algorithms` is not
set. Treat "the same seed" across two arms as an independent rerun, **not** a reproduction.

**About 12% of runs collapse catastrophically.** Roughly 13–15 of ~120 reevaluation runs land at
fitness 0.48–0.70 against a normal 0.78–0.82, scattered randomly across candidates and arms.

**Consequence.** At n=6 seeds per arm, one or two collapse runs dominate that arm's bootstrap CI
width, so per-candidate coverage and width comparisons are noise-dominated. The 2026-05-31
paired-versus-contiguous coverage headline was **retracted** for exactly this reason: which arm
"covered better" only tracked where the collapse runs happened to land. A credible coverage contest
needs many more seeds, deterministic training or explicit collapse handling, and clean equal-n arms.

## Methods and additional modules

The thesis executes four searchers and three fixed baselines through a shared
`optimize(eval_fn, budget)` interface. The source tree also carries two multi-fidelity methods used
by the later methodology paper and an unimplemented PBT stub:

| Module | Method |
|---|---|
| `ga.py` | DEAP: tournament selection, blend crossover, Gaussian mutation |
| `random_search.py` | Independent clipped Gaussian draws in both phases |
| `bayesian_opt.py` | Optuna TPE |
| `cma_es.py` | pycma |
| `extrinsic_only.py`, `uniform.py`, `hand_tuned.py` | Fixed-point sanity baselines |
| `bohb.py`, `hyperband_tpe.py` | Multi-fidelity methods; implemented and run for the methodology paper, not reported in the thesis |
| `pbt.py` | Population-Based Training stub; deferred and never executed |

## Layout

```
exp1/
├── analysis/         AUC and trajectory helpers (shared stats live in common/)
├── baselines/        thesis methods plus later multi-fidelity modules and a PBT stub
├── design_spaces/    DesignSpace protocol + reward_weights / sensory_schedules
├── environments/     Craftax and dummy-env wrappers
├── evaluation/       fitness interface + winner's-curse reeval helpers
├── sensory/          Phase 2 observation wrappers and schedule definitions
└── utils/            WandB logging and common helpers
```

Revised hypotheses H1–H5, phase breakdown, and compute budget are in [`PLAN.md`](PLAN.md).

## Running it

```bash
uv sync --all-extras                                      # pulls the GA substrate editable

uv run python scripts/quick_test.py                       # smoke, no JAX
uv run python scripts/run_campaign.py experiment=phase1_weights
uv run python scripts/reevaluate.py                       # full paired-offset sweep
uv run python scripts/analyze_phase1.py
make                                                      # lint + tests
```

Per-seed results land at `tmp/<phase>/<optimizer>/seed_<NNNN>/results.json`. The runner skips
existing files, so restarts are safe.

## Fitness

```
fitness = 0.4 * success_rate + 0.3 * efficiency + 0.3 * normalized_reward
```

This is the objective used for both design-space searches in this study.

## Provenance

Source repository `exp-1-cross-space-optimizer-comparison` at commit `e8f6376`, the thesis's audited
pin. See [`../../../PROVENANCE.md`](../../../PROVENANCE.md).

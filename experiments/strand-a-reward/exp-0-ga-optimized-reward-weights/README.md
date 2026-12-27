# Strand A — GA-optimised intrinsic reward weights

Part of thesis Strand A of *From Sensors to Perception: Prescription, Search, and the Winner's Curse
in Pixel-Based Reinforcement Learning*. See [`../README.md`](../README.md) for how this and the
optimiser comparison fit together.

## What this tests

Genetic-algorithm optimisation of intrinsic-reward weights for a Double DQN agent on
Craftax-Classic, over a 5-gene reward-weight space. This is the original Strand A codebase.

The genes, with their bounds: `curiosity` [0, 2], `exploration` [0, 1], `skill_completion` [0, 5],
`death_penalty` [0, 10], `action_entropy` [0, 0.1] — all stored normalised to [0, 1].

## Random Search

The [original plan](PLAN.md) proposed uniform sampling. The frozen [optimizer docstring](exp0/baselines/random_search.py) repeats that description. In the executed code, the [chromosome factory](exp0/ga/chromosome.py) draws independent Gaussian genes and clips them to [0, 1]. The [two-phase comparison](../exp-1-cross-space-optimizer-comparison/README.md#random-search-and-the-uniform-control) used this factory in both spaces.

## Status: closed substrate

The GA-versus-baselines hypotheses were refuted at Run 014: extrinsic-only wins once the winner's
curse is corrected. Active reward-search research moved to
[`../exp-1-cross-space-optimizer-comparison/`](../exp-1-cross-space-optimizer-comparison/), which
superseded this project's plan.

This tree now serves as a **dependency supplier** to the rest of the thesis:

- The [`hand_tuned` control](exp0/baselines/fixed_weights.py) supplies the [five coefficients used in B.1 to B.3](../../../README.md#fixed-rewards-in-b1-to-b3). The `ga_evolved` entry has different values.
- Its 5-D `RewardWeightSpace`, DDQN agent, trainer, environment wrappers, and reward stack are
  imported as an editable dependency by the optimiser comparison and by Strand C
  ([`../../strand-c-coevo/`](../../strand-c-coevo/)), via `from exp0.* import ...`.

Because so much of the thesis imports this package rather than vendoring it, changes here would
propagate widely. It is preserved as a frozen substrate.

## Layout

- `exp0/ga/` — `chromosome.py` (the 5-gene `RewardWeightChromosome`), `operators.py` (tournament,
  roulette and rank selection; uniform, one-point and blend crossover; Gaussian, polynomial and
  adaptive mutation), `evolution.py` (`EvolutionEngine` with DEAP integration and elite
  preservation).
- `exp0/agents/` — Double DQN, dueling architecture, CNN encoder (63×63 RGB → 512-d), experience
  replay.
- `exp0/rewards/` — `intrinsic.py` (RND curiosity, count-based exploration, skill completion, death
  penalty, action entropy) and `composite.py`
  (`total = extrinsic + Σ weight_i · intrinsic_i`).
- `exp0/baselines/` — `random_search.py`, `bayesian_opt.py` (Optuna TPE), `fixed_weights.py`
  (hand-tuned, uniform, extrinsic-only).
- `exp0/training/` — `trainer.py` with `evaluate_chromosome()`, `evaluator.py`, `runner.py`
  (multi-seed orchestration with resumability).
- `exp0/environments/` — `craftax_wrapper.py` (Craftax JAX → Gymnasium) and `dummy_env.py`, a
  no-JAX test environment.
- `configs/` — Hydra tree.
- `runs/` — frozen campaign outputs. The runner also creates resumable
  `tmp/expN/<method>/seed_XXXX/results.json` paths during execution, but that generated `tmp/`
  tree was not retained in this historical snapshot.

The original phase plan is in [`PLAN.md`](PLAN.md), retained for history and superseded by the
optimiser comparison.

## Running it

```bash
uv sync --all-extras                     # install + dev tools
uv run python scripts/quick_test.py      # smoke test, no JAX or Craftax needed
make                                     # lint + tests
```

## Fitness

```
fitness = 0.4 * success_rate + 0.3 * efficiency + 0.3 * normalized_reward
```

This is the objective used for the reward-weight search in this study.

## Provenance

Source repository `exp-0-ga-optimized-reward-weights` at commit `192d91a`, the thesis's audited
pin. See [`../../../PROVENANCE.md`](../../../PROVENANCE.md).

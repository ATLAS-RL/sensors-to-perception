# exp-5-reward-sensory-coevolution — PLAN

**Status:** scaffolding complete; Phase 0 smoke pending.

## Context

exp-1's Phase 1 found that, on the 5-D reward-weight space **under a fixed sensor**, extrinsic-only rewards win after winner's-curse correction (GA's raw advantage was 2–3× the winner's-curse gap of any other search method). exp-5 asks: **is that conditional on perception?** Are intrinsic rewards a perception-compensation mechanism, observable only when sensing is non-trivial?

Tests this directly by searching the joint 18-D space = 5-D reward weights (exp-0) × 13-D sensory schedules (exp-2), applying the same winner's-curse methodology, and decomposing fitness variance into reward / sensory / interaction effects via 2-way ANOVA.

## Hypotheses (pre-registered, falsifiable)

- **H1 — Methodology stability.** Post-winner's-curse ordering from exp-1 is qualitatively preserved on 18-D: RS and BO retain advantage over GA. *Falsified if:* GA's post-correction gap becomes comparable.
- **H2 — Compensation.** Top-k configs have non-trivial sensory schedules; extrinsic-only does **not** generalise to top-k on the joint space. *Falsified if:* top-5 have near-`full_perception` schedules and near-zero intrinsic weights.
- **H3 — Interaction.** Reward × sensory interaction variance on Phase 1 evals exceeds 30% of either main effect (2-way ANOVA). *Falsified if:* interaction term indistinguishable from 0 at α=0.05.
- **H4 — Conditional positivity.** Under forced-impoverished sensors, reward-weight variation produces larger |Hedges' g| than under `full_perception`. *Falsified if:* reward effect is flat across sensor regimes.
- **H5 — Curse of dimensionality.** CMA-ES closes or reverses the GA gap at 18-D with adequate `popsize` (≥20). *Falsified if:* CMA-ES does not outperform GA under equalised compute.

## Design

### Joint design space

- `exp5/design_spaces/joint.py` composes `RewardWeightSpace` (5-D from exp-0) and `SensoryScheduleSpace` (13-D).
- `dimensionality = 18`; `bounds()` and `sample()` concatenate; `decode(x) → (RewardWeightChromosome, SensorySchedule)`.

### SensoryScheduleSpace

- `exp5/design_spaces/sensory_schedules.py` — 13 genes: 4 dims × 3 params (start, end, midpoint) + 1 shared sigmoid steepness `k`.
- Bounds (match exp-2): blur_sigma ∈ [0,5], resolution ∈ [0,63], fov ∈ [0,1], color_alpha ∈ [0,1], midpoints ∈ [0,1], k ∈ [1,20].
- `decode(x ∈ [0,1]^13) → SensorySchedule`.

### Co-evolution evaluator

- `exp5/evaluation/joint.py`: wraps exp-0's `FitnessEvaluator`, accepts `(chromosome, schedule)`, applies `DevelopmentalObservationWrapper` (ported from exp-2) to Craftax env.
- Fitness formula unchanged: `0.4·success + 0.3·efficiency + 0.3·reward`.

### Optimizer layer

7 optimizers copied from exp-1 verbatim (PBT deferred). Budget tuning for 18-D:
- Default **budget = 150** (vs. exp-1's 92). GA `population_size=20, mutation_sigma=0.15`; CMA-ES `sigma0=0.3, popsize=20`.
- Fixed baselines (`extrinsic_only`, `uniform`, `hand_tuned`) run once. In joint space, `extrinsic_only` uses `full_perception` sensors.
- Added fixed baseline: `impoverished_sensor_extrinsic_only` (H4 sanity probe).

## Phases

All phases dispatched to worker-1 only (RTX 3090 24GB). Default `--max-per-worker 2`; raise to 4 only after Phase 0 confirms VRAM headroom.

### Phase 0 — Scaffold & smoke (~1 day, ~5 GPU-h)

1. Repo created; editable dep on exp-0 resolves.
2. `JointDesignSpace`, `SensoryScheduleSpace`, `CoevolutionEvaluator` implemented + tested.
3. Mac MockEvaluator smoke passes.
4. worker-1 smoke: `random_search × seed=42 × budget=4 × cuda`.
5. Sanity reproduction: `extrinsic_only × seed=42 × full_perception` matches exp-1 Phase 1 seed=42 result within ±0.02.

### Phase 1 — Joint-space optimizer campaign (~5–6 wall-days, ~115 GPU-h)

- 4 black-box × 10 seeds × 150 evals = 6 000 evals.
- 3 fixed baselines × 10 seeds × 1 eval = 30 evals.
- Per-eval wall time estimate: ~55s (40s exp-1 baseline + ~15s sensory wrapper overhead). Validate in Phase 0.
- Monitor every 12 GPU-h: WandB dashboard, completion heatmap, nvidia-smi.

### Phase 2 — Winner's-curse reeval (~1 day, ~5 GPU-h)

- 4 black-box methods × 10 seeds × 2 offsets = 80 reeval runs.
- Reuse exp-1's `reevaluate.py` / `reevaluate_single.py` verbatim.
- Produce Table 3 (exp-1-comparable format); explicit H1 verdict.

### Phase 3 — Mechanism (~2–3 days, ~25 GPU-h)

- **3a Factorial.** Top-5 configs × {reward-variants, sensor-regimes} × 5 seeds = 175 runs.
- **3b 2-way ANOVA.** Decompose Phase 1 evals into reward-main / sensory-main / interaction.
- **3c Conditional Hedges' g.** Per sensor regime, pairwise effect-size of reward variation.
- Artefacts: Fig 1 anytime curves, Fig 2 decoded top-5 schedules, Fig 3 interaction plot, Table 1 leaderboard (post-reeval), Table 2 ANOVA.

### Phase 4 (optional) — Horizon robustness

- Top-3 configs at 500k training steps × 3 seeds. Only if H2/H3 accepted.

## Compute budget

| Phase | GPU-h | Wall-days (worker-1, 2× conc.) |
|-------|-------|-------------------------------|
| 0 | ~5 | 1 |
| 1 | ~115 | 2.4 (5–6 with analysis buffer) |
| 2 | ~5 | 0.25 |
| 3 | ~25 | 1 |
| 4 (optional) | ~2 | 0.1 |
| **Total** | **~150** | **~8–9 days wall** |

## Risks

- **R1.** 18-D underbudget → mitigation: budget=150, popsize bump. If still flat, Phase 1b at budget=250 for top-2.
- **R2.** Sensory wrapper overhead breaks wall-time estimate → profile in Phase 0; cache fidelity lookup if >50%.
- **R3.** aux_w + CUDA deadlock from exp-2 → **not applicable** (standard DDQN only).
- **R4.** ANOVA Gaussianity assumption → bootstrap CI + permutation test supplement.
- **R5.** 18-D reorders optimizers vs exp-1 → reframe as paper headline; Phase 3 stands regardless.

## Verification

- Phase 0 gate: pytest green, Mac smoke passes, worker-1 smoke writes `results.json`, sanity reproduction within ±0.02 of exp-1.
- Phase 1 gate: all 4×10 + 30 results.json present, anytime curves monotonically non-decreasing.
- Phase 2 gate: 80 reevaluation.json present, Table 3 reproduced.
- Phase 3 gate: explicit accept/reject verdict for each of H1–H5 with test + effect size + CI.

# Modified Plan 01 — Optimizer Comparison Across Design Spaces

**Supersedes:** `project/initial_plans/plan_01_reward_weights.md`
**Date:** 2026-04-14
**Thesis:** *From Sensors to Perception: Evolving Open-World Game Agents with Reinforcement Learning*
**Spans:** Part 1 (reward weights, `exp-0-ga-optimized-reward-weights/`) and Part 2 (sensory schedules, `exp-2-progressive-sensory-development/`)
**Status:** Proposed (post-Run 014)

---

## 1. Motivation for the Revision

### 1.1 What changed

The initial plan (`plan_01_reward_weights.md`) framed Part 1 as a standalone GA-vs-baselines study with the working hypothesis "GA outperforms Random Search and Bayesian Optimization for tuning intrinsic reward weights in Craftax." Run 014 (`exp-0-ga-optimized-reward-weights/runs/2026-03-09_16-55_014-exp1v2-resume-worker1/`) refuted every pre-registered hypothesis (H1–H5) at n=5 seeds, with three reversed at large effect (Hedges' g ≤ −2.5). The most striking outcome:

| Rank | Method | Mean Fitness | Std | Hedges' g vs GA |
|------|--------|-------------|-----|-----------------|
| 1 | Bayesian Opt (TPE) | 0.823 | 0.003 | −3.46 |
| 2 | Extrinsic Only | 0.815 | 0.008 | −2.96 |
| 3 | Random Search | 0.810 | 0.012 | −2.59 |
| 4 | GA | 0.750 | 0.027 | — |
| 5 | Hand-Tuned | 0.643 | 0.130 | +1.03 |
| 6 | Uniform | 0.615 | 0.082 | +1.99 |

Continuing the original PLAN.md execution (Exp 2 GA hyperparameter sweep, Exp 3 operator ablation, etc.) would expend compute defending a hypothesis the data has already falsified.

### 1.2 What also changed: the thesis title

The thesis title shifted to *"From Sensors to Perception: Evolving Open-World Game Agents with Reinforcement Learning."* This repositions Part 1 (reward weights) from the thesis's headline contribution to a methodological prerequisite for Part 2 (sensory schedules — the actual "From Sensors to Perception" arc). Any publication derived from Part 1 alone would be orthogonal to the thesis title.

### 1.3 The revised thesis claim

A unified, cross-design-space optimizer comparison is the right framing because:

1. It honors the negative Part 1 result rather than burying it
2. It serves the thesis title: *evolving* open-world agents requires choosing *how* to evolve them, and that choice depends on the design space
3. It uses Part 2's existing 13-gene sensory schedule space as the second testbed — which the team is building anyway
4. It transforms Part 1 from "validate GA" into "show which optimizer wins, and on what kinds of design spaces" — a stronger AutoRL contribution

---

## 2. Research Question (Revised)

**Primary:** *Which black-box optimizer family is best suited for evolving the configuration of open-world RL agents, and does the answer depend on the structure of the design space?*

**Sub-questions:**

- **RQ1 (low-dim, continuous, smooth):** On the 5-gene reward-weight space, do surrogate-model methods (BO, CMA-ES) systematically beat population-based methods (GA, PBT) and random search?
- **RQ2 (mid-dim, structured, schedule-like):** On the 13-gene sensory schedule space, does GA's recombination operator close the gap or invert the ranking, given the space's mixed continuous + ordering structure?
- **RQ3 (mechanistic):** Is GA's underperformance on RQ1 driven by selection bias on noisy fitness evaluations? Does multi-evaluation fitness averaging recover GA's competitiveness?
- **RQ4 (transfer):** Are optimal weights / schedules environment-specific, or do they transfer across Craftax variants and across to MiniHack?
- **RQ5 (sanity):** Does any tuned-intrinsic configuration meaningfully beat a properly-tuned extrinsic-only baseline at standard training budgets? At extended budgets?

**Pre-registered hypotheses** (revised, with directions informed by Run 014 — these are open hypotheses, not strawmen):

| ID | Hypothesis | Falsifiable prediction |
|----|------------|------------------------|
| H1 | BO and CMA-ES dominate on the 5-gene space | Both achieve mean fitness ≥ GA + 0.05 with n=10, p < 0.05 corrected |
| H2 | GA closes or reverses the gap on the 13-gene schedule space | At n=10, GA's Hedges' g vs BO is ≥ 0 on the schedule space, contrasted with the negative g on reward weights |
| H3 | Multi-evaluation fitness averaging (k=3) reduces GA's overfitting gap | Internal-vs-revaluation gap shrinks from 0.063 to ≤ 0.020 |
| H4 | Optimal reward weights transfer across Craftax-Classic and Craftax-Symbolic | Weights tuned on one variant retain ≥ 80% of fitness when evaluated on the other |
| H5 | Tuned-intrinsic beats extrinsic-only only at extended training budgets | Gap is ≤ 1% at 50k steps; ≥ 5% at 250k steps for at least one method |

---

## 3. Cross-Design-Space Framing

### 3.1 The two design spaces

| Property | Reward Weights (Part 1) | Sensory Schedules (Part 2) |
|----------|------------------------|---------------------------|
| Dimensionality | 5 continuous genes | 13 mixed (continuous schedule params + categorical ordering) |
| Bounds | Per-gene `[0, max]` | Per-dimension schedule shape + onset/duration |
| Smoothness | Likely smooth (Run 014 weight consensus suggests basin of attraction) | Unknown — schedules with discrete orderings may be non-smooth |
| Per-evaluation cost | ~50k env steps (short) to 250k+ (extended) | Same |
| Structure exploitable by recombination? | Limited (independent additive contributions) | High (sensory dimensions have natural groupings; orderings recombine cleanly) |
| Expected best optimizer (a priori) | BO / CMA-ES | GA — *if* the structure hypothesis holds |

The contrast between these two spaces is the paper's spine: **"BO wins where the landscape is smooth and low-dim; GA wins where structure is exploitable. We show this empirically by running the same optimizer roster on both spaces drawn from the same thesis."**

### 3.2 Why this is publishable

- Closes a real gap in the AutoRL literature (Parker-Holder et al. 2022 survey) — no systematic cross-design-space optimizer comparison exists for RL configuration
- Provides actionable guidance for practitioners: "Use BO for ≤10D continuous; consider GA for structured/schedule-like spaces"
- The cross-space comparison is the *novelty* — neither space alone would suffice
- Negative results (GA loses on weights) become *evidence*, not failure

---

## 4. Optimizer Roster

Final roster, based on the analysis in §3 and standard AutoML practice:

| # | Optimizer | Family | Why included |
|---|-----------|--------|--------------|
| 1 | Random Search | Baseline | Standard floor; surprisingly competitive in HPO literature |
| 2 | GA (DEAP, default config) | Population | Original Part 1 method; thesis's core proposal for Part 2 |
| 3 | Bayesian Opt — TPE (Optuna) | Surrogate (tree) | Run 014 winner on weights; standard HPO baseline |
| 4 | **CMA-ES (pycma)** | Population + adaptive | *New.* Gold standard for continuous BBO at d ≤ 20; conspicuously missing from Run 014 |
| 5 | **PBT (population-based training)** | Online population | *New.* Direct competitor to GA in RL; addresses "but PBT works" reviewer pushback |
| 6 | Extrinsic Only | Sanity baseline | Critical control flagged by Burda et al. 2018; absent in most intrinsic-reward papers |
| 7 | Uniform | Sanity baseline | Keep for completeness |
| 8 | Hand-tuned | Sanity baseline | Keep for the methodology section's "domain expert" comparison |

**Hyperband / BOHB (multi-fidelity)** — deferred to Tier 3. Worth adding only if Tier 1+2 results land flat.

---

## 5. Phased Execution Plan

### Phase 0 — Sanity & Setup (Week 1)

**Goal:** Add CMA-ES and PBT to the optimizer interface; verify they integrate with the existing dispatch and fitness pipeline; reproduce Run 014's GA / BO / RS numbers locally.

| Task | Owner | Compute | Deliverable |
|------|-------|---------|-------------|
| Wrap pycma in `src/baselines/cma_es.py` | dev | none | `optimize(eval_fn, budget=92)` interface matching others |
| Wrap PBT in `src/baselines/pbt.py` | dev | none | Same interface; document the population-snapshot semantics |
| Smoke test CMA-ES + PBT on dummy_env | dev | <1 GPU-h | `tests/test_optimizers.py` passes for all 8 methods |
| Reproduce Run 014's GA seed=42 result | dev | 1 GPU-h | Within 1% of `tmp/exp1/ga/seed_42/results.json` |
| Pre-register revised hypotheses (H1–H5) in PLAN.md | lead | none | Timestamped commit |

**Exit gate:** All 8 optimizers run cleanly on dummy_env; Run 014 reproduces.

---

### Phase 1 — Reward-Weight Space at Confirmation Scale (Weeks 2–3)

**Goal:** Bring the Part 1 comparison up to publication standard (n=10 seeds, all 8 optimizers, anytime curves, multi-eval fitness fix).

| Task | Compute | Deliverable |
|------|---------|-------------|
| Run all 8 optimizers × 10 seeds on Craftax-Classic, 50k-step budget | ~120 GPU-h on worker-1 (RTX 3090, 6 concurrent) | `tmp/exp1_v3/<method>/seed_<s>/results.json` |
| Capture per-evaluation fitness traces (not just final) | included | Anytime curves: best-so-far vs # evals |
| Implement multi-eval fitness averaging (k=3) for GA | <1 day | `src/ga/evolution.py` flag `fitness_eval_repeats` |
| Re-run GA with k=3 averaging at n=10 | ~30 GPU-h | Comparison: GA-k1 vs GA-k3 fitness gap |
| Surrogate-quality analysis on BO | none (post-hoc) | R² of TPE's surrogate vs true fitness on held-out points |

**Statistical analysis (frozen before any plot is final):**

- Primary metric: mean fitness over 10 seeds, reported with 95% bootstrap CIs (10k resamples)
- Effect sizes: Hedges' g and Cliff's delta for all pairwise comparisons
- Multiple-comparison correction: Holm-Bonferroni across the 28 method-pairs (8 choose 2)
- Anytime metric: AUC of best-so-far curve, normalized to [0, 1] over [0, 92] evals
- Critical-difference diagram (Demšar) across the 8 methods

**Exit gate:** Tables and figures for the reward-weight half of the paper are final; H1 and H3 verdicts reported.

---

### Phase 2 — Sensory-Schedule Space (Weeks 4–6)

**Goal:** Run the same 8-optimizer roster on Part 2's 13-gene schedule space. This is the paper's novel half.

| Task | Compute | Deliverable |
|------|---------|-------------|
| Confirm `exp-2-progressive-sensory-development/`'s evaluator exposes the same `evaluate(chromosome) → fitness` interface used by Part 1 | <1 day | Adapter in `src/baselines/sensory_evaluator.py` |
| Tune per-optimizer hyperparameters via small pilot (RS-of-RS, BO-of-BO) — fairness check | ~50 GPU-h | Documented HP-of-HP for each method |
| Run all 8 optimizers × 10 seeds on schedule space, 50k-step inner budget | ~150 GPU-h | `tmp/exp_sched/<method>/seed_<s>/results.json` |
| Repeat anytime + statistical analysis from Phase 1 | none | Schedule-space critical-difference diagram |
| Cross-space comparison figure | none | Side-by-side rankings, with arrows showing rank changes |

**Exit gate:** H2 verdict reported. Cross-space figure final.

---

### Phase 3 — Mechanism, Transfer, and Horizon (Weeks 7–8)

**Goal:** Three targeted experiments that turn the comparison into a *paper* rather than a benchmark dump.

#### 3.1 Mechanism: why the rankings differ

| Task | Compute | Purpose |
|------|---------|---------|
| Inject controlled noise (σ ∈ {0, 0.05, 0.1, 0.2}) into reward-weight fitness; re-run BO and GA | ~40 GPU-h | Demonstrate BO's noise robustness; confirm GA's failure is fitness-noise overfitting |
| Plot internal-vs-revaluation gap as a function of generation | none | Selection-bias visualization |

#### 3.2 Transfer: weights across environments

| Task | Compute | Purpose |
|------|---------|---------|
| Run Phase 1 winners on Craftax-Symbolic (free — same JAX backend) | ~60 GPU-h | H4 verdict; weight transfer matrix |
| Optional: 1 MiniHack task | ~30 GPU-h | Strengthens cross-environment claim |

#### 3.3 Horizon: does extrinsic-only still win at scale?

| Task | Compute | Purpose |
|------|---------|---------|
| Top 2 optimizers + extrinsic-only on Craftax-Classic at 250k steps, n=5 seeds | ~80 GPU-h | H5 verdict; addresses "your finding is short-horizon-only" reviewer |

**Exit gate:** All 5 hypotheses adjudicated. Paper's discussion section drafted from results.

---

## 6. Compute Budget Summary

| Phase | GPU-hours | Worker time @ 6 concurrent | Calendar (with buffer) |
|-------|-----------|---------------------------|------------------------|
| 0 — Setup | ~5 | <1 day | 1 week |
| 1 — Reward weights | ~150 | 25 worker-hours | 2 weeks |
| 2 — Sensory schedules | ~200 | 33 worker-hours | 3 weeks |
| 3 — Mechanism + transfer + horizon | ~210 | 35 worker-hours | 2 weeks |
| **Total** | **~565 GPU-h** | **~95 worker-hours** | **~8 weeks** |

For comparison, Run 014 alone consumed ~20 GPU-h. The revised plan is ~28× that, but eliminates ~200 GPU-h of compute that would have been spent on the now-cut Exp 2/3/4/7. Net additional compute vs. the original plan: roughly comparable, with a far stronger paper as output.

---

## 7. Cuts from Original PLAN.md

| Original experiment | Status under revised plan | Justification |
|---------------------|---------------------------|---------------|
| Exp 2: GA hyperparameter sensitivity (60 runs) | **Cut.** | GA-only sensitivity is uninteresting once GA is no longer the headline. Keep one figure showing GA is HP-sensitive (motivates BO/CMA-ES). |
| Exp 3: Operator ablation (35 runs) | **Cut.** | Same reasoning. |
| Exp 4: Gene sensitivity (75 runs) | **Partially folded.** Replaced by post-hoc surrogate-derived gene importances from BO (1 figure, 0 extra runs). |
| Exp 5–6: (TBD in original PLAN.md) | **Cut.** | Out of scope under revised framing. |
| Exp 7: Fitness function ablation | **Folded** into Phase 3.1 (mechanism / fitness noise). |

Compute freed by cuts: ~200+ runs at ~50k steps each ≈ 100+ GPU-hours, redirected to Phases 1–3.

---

## 8. Thesis Chapter Mapping

The paper does not replace any thesis chapter; it draws from two chapters and is a slice the thesis can cite as published work.

| Thesis chapter | Source material for paper |
|----------------|---------------------------|
| Ch. 4 — Reward-weight evolution (Part 1) | §5.1 reward-weight space description; Phase 1 results |
| Ch. 5 — Sensory schedule evolution (Part 2) | §5.2 schedule space description; Phase 2 results |
| Ch. 6 — Cross-design-space comparison (NEW) | The paper itself, condensed |
| Ch. 7 — Methodology lessons | The methodological discussion (fitness noise, n-too-small, gate-decision pitfalls) |

The new Chapter 6 explicitly bridges Parts 1 and 2 and provides the methodological argument for whichever optimizer Part 2 ultimately uses for its headline runs.

---

## 9. Required Cleanups Before Submission

These are not optional; they are blockers for both the thesis and the paper.

1. **Abstract correction.** Current `thesis/abstract.tex` claims *"Single-seed Part 1 results confirm that GA-evolved reward weights significantly outperform random search at the population level (p < 0.0001, Cohen's d ≈ 1.26)."* This is the n=1 Exp 006 result. Run 014 (n=5) reverses it. Update to reflect the n=10 Phase 1 result, applying the same epistemic standard the abstract correctly applies to Part 2's 3-seed-vs-30-seed lesson.
2. **Pre-registration.** Commit the revised H1–H5 to a timestamped file before Phase 1 runs begin. Reviewers will check.
3. **Reproducibility artifacts.** Each phase's `runs/` directory must include `config.yaml`, `diff.patch`, `env.lock`, dispatch logs, and a complete `run.md`. WandB enabled throughout.
4. **Open the framework.** After paper acceptance, release `src/baselines/` + `src/ga/` + `src/training/` as a standalone benchmark with a leaderboard scaffold. This is the artifact contribution that justifies a D&B (Datasets & Benchmarks) submission if the main-track paper bounces.

---

## 10. Risks and Contingencies

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| GA also loses on the schedule space (H2 fails) | Medium | Paper still works — the conclusion becomes "use BO/CMA-ES across both spaces; GA is not the right tool for AutoRL configuration." Honest negative finding. |
| BO and CMA-ES tie on both spaces | Medium-high | Report as "two-method dominance"; differentiate on per-eval cost and HP-of-HP brittleness. |
| PBT integration is complex (it expects an inner training loop, not a black-box optimize call) | High | Treat PBT as Tier 2 — defer if Phase 0 timeline slips. |
| Extrinsic-only continues to dominate at 250k steps (H5 fails) | Medium | This becomes a stronger claim, not a weaker one — "intrinsic rewards in Craftax do not pay back their HPO cost at any tested budget." |
| Paper's scope balloons past 8 weeks | Medium | Use the Tier 1/2/3 cut points already specified. Tier 1 alone supports a workshop submission. |
| Reviewer demands additional environments beyond Craftax + MiniHack | Medium | Have Procgen on standby — JAX-compatible, low integration cost. |

---

## 11. Venue Strategy

| Outcome | Submission target |
|---------|-------------------|
| Tier 1 only completes (Phase 0 + Phase 1) | NeurIPS workshops (ALOE, AutoRL); AutoML-Conf workshop track |
| Tier 1 + 2 (through Phase 2) | AutoML-Conf main; RLC main; TMLR |
| Tier 1 + 2 + 3 (full plan) | NeurIPS / ICML main; NeurIPS D&B if framework released |

Recommended target: **AutoML-Conf 2026** (typical deadline late spring). The 8-week timeline aligns. RLC is a backup with later deadlines.

---

## 12. What Success Looks Like

- One paper submitted to AutoML-Conf or RLC, drawn from Phases 1–3
- Three updated thesis chapters (4, 5, 6) using the same data
- Public benchmark release: 8 optimizers × 2 design spaces × 2+ environments, with a reproducible dispatch pipeline
- Honest, defensible negative results documented (GA on weights; possibly extrinsic-only at short horizons) — these are *contributions*, not embarrassments
- Methodological lesson about fitness noise + selection bias that generalizes beyond this thesis

---

## 13. Open Questions for Supervisor Discussion

1. Is the cross-design-space framing acceptable as the Part 1 publication strategy, or does the supervisor prefer to keep Part 1 and Part 2 as separate papers (and accept that Part 1's paper is weaker)?
2. Compute budget of ~565 GPU-h — is this within the supervised allocation, or do we need to negotiate?
3. Pre-registration: commit to a registered report style, or just internal pre-reg?
4. Open-source release: which license? When relative to thesis defense?
5. Authorship and venue priority if the paper materializes before thesis submission.

---

## Appendix A — File Locations

| Asset | Path |
|-------|------|
| Original Part 1 plan | `project/initial_plans/plan_01_reward_weights.md` |
| Original Part 2 plan | `project/initial_plans/plan_05_progressive_sensory.md` |
| Run 014 (refuting original Part 1 hypotheses) | `exp-0-ga-optimized-reward-weights/runs/2026-03-09_16-55_014-exp1v2-resume-worker1/run.md` |
| Part 1 codebase | `exp-0-ga-optimized-reward-weights/` |
| Part 2 codebase | `exp-2-progressive-sensory-development/` |
| Thesis source | `thesis/main.tex`, `thesis/abstract.tex` |
| Dispatch infrastructure | `scripts/dispatch.py` |

## Appendix B — Glossary

- **AutoRL** — Automated Reinforcement Learning; the subfield concerned with automating RL design decisions (architecture, hyperparameters, rewards, curricula). Survey: Parker-Holder et al. 2022.
- **BBO** — Black-Box Optimization. Optimization of functions without gradient access.
- **CMA-ES** — Covariance Matrix Adaptation Evolution Strategy. Self-adapting population-based optimizer; gold standard for continuous BBO at d ≤ 20.
- **HPO** — Hyperparameter Optimization. The general problem class this paper sits within.
- **PBT** — Population-Based Training. RL-specific online optimization that interleaves training with population mutation/exploitation.
- **TPE** — Tree-structured Parzen Estimator. The BO variant used by Optuna; what "BO" refers to in Run 014.

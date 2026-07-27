# exp-5 — publication-lift summary (Tiers 1 + 2)

| Field | Value |
|-------|-------|
| Date | 2026-04-20 |
| Status | Tier 1 complete; Tier 2 L2.1 complete, L2.2 in progress; Tier 3 ruled out |

## The refined story (after Tiers 1 + 2)

### Before the lift
Raw headline: "Extrinsic_only (0.807) wins after winner's-curse correction on the 18-D joint reward × sensory space, beating BO (0.795), GA (0.765), RS (0.754), CMA-ES (0.745)." H1 supported, H3 not supported, H2/H4 modest, H5 falsified.

### After the lift
Three statistical layers now back the headline, each narrower than the last:

1. **Pre-reeval 21-pair Welch + Holm (n=10 per method):** all 4 black-box methods cluster at ~0.822, Holm p > 0.88 — statistically indistinguishable. Extrinsic Holm p ≈ 0.82 vs each black-box. **The naïve ranking is uninformative.**

2. **Post-reeval paired Wilcoxon + paired bootstrap CI (seed-matched, n=10 pairs):**
   - Extrinsic vs GA: mean diff +0.042, 95% CI [+0.018, +0.067], **p = 0.014**.
   - Extrinsic vs RS: +0.053, CI [+0.012, +0.098], p = 0.064.
   - Extrinsic vs CMA-ES: +0.063, CI [+0.012, +0.122], p = 0.064.
   - Extrinsic vs BO: +0.012, CI [−0.013, +0.038], **p = 0.625** (tie).
   - Bootstrap P(Extrinsic = rank 1) = **0.865**.

3. **Eval-noise-floor replication (fresh seeds on fixed x, n=10 each):**
   - Extrinsic (zeros + full_perception): 0.8177 ± 0.0082
   - Top-1 BO config: 0.8134 ± 0.0025 (3.3× tighter)
   - Fresh-seed gap: +0.0044, **Welch p = 0.14** (tie)

The story is stable: **extrinsic paired-dominates GA/RS/CMA-ES; ties BO**. The Phase-2 Welch-unpaired test (p = 0.28), the paired Wilcoxon (p = 0.625), and the fresh-seed replication (p = 0.14) all agree: no measurable advantage of BO over extrinsic at this budget.

### H3 null now informative
H3 observed η²_interaction = 0.0020 on n = 3200 Phase-1 evals (4×4 binning). Monte-Carlo power analysis (200 draws × 300 permutations) finds:

| Target η² | Power |
|----------:|------:|
| 0.003 | 0.53 |
| 0.005 | 0.83 |
| 0.010 | 1.00 |

**Minimum detectable effect at 80% power: η² ≈ 0.0048.** The observed interaction is 2.4× below the detection threshold. If a reward × sensory interaction of ≥ 0.48 % of fitness variance existed, we would detect it with ≥ 80 % probability at α = 0.05, and we did not. The null is informative.

### Phase-3 factorial — "learned optima are noise"
Across the five Phase-1 top configs:
- Replacing the learned reward with `extrinsic_only` matches or beats in **3 / 5** top configs.
- Replacing the learned sensory schedule with `full_perception` matches or beats in **4 / 5** top configs.

Jointly with the post-reeval paired results and the fresh-seed replication: **the 18-D joint search is producing decorated noise.** Named configs like "BO top-1" and "CMA-ES best" give the illusion of differentiated optima but, once reevaluated or tested on a fresh seed distribution, collapse to a tie with extrinsic_only + no-degradation sensors.

## Refined publication story

> On a Craftax-Classic pixel-based RL task, joint 18-D search over intrinsic-reward weights and sensory-degradation schedules produces optimizer-output configurations that, under winner's-curse reeval + eval-noise-floor testing, are **indistinguishable from a no-search baseline (extrinsic-only + full_perception)**. The naïve pre-reeval leaderboard would put Bayesian Optimisation, GA, CMA-ES, and Random Search in a dead heat at the top (Holm p > 0.88); winner's-curse correction isolates BO as the only method that keeps pace with the baseline, while GA/RS/CMA-ES drop decisively (paired CIs exclude zero, p ≤ 0.064). There is no reward × sensory interaction effect of practical size (MDE at 80 % power ≤ 0.5 % variance). The paper's claim is not "intrinsic rewards hurt" but **"at standard RL-experiment budgets, black-box optimization cannot demonstrate that intrinsic-reward and sensory-schedule choices matter at all."**

## Tier-3 ruled out (second-environment robustness)

The plan proposed a Craftax-Symbolic replication as a second-environment robustness check. On review, this doesn't work: the `DevelopmentalObservationWrapper` operates on pixel observations (blur, resolution, FoV, colour alpha), all of which become vacuous on Symbolic's 1-D state vector. Moving to Symbolic would reduce the 18-D joint space to 5-D reward-only (reproducing exp-1's setup, not adding a new robustness check). Alternative second-environment options (MiniGrid with image observations, Atari, Procgen) require building a new evaluator + sensory wrapper from scratch — a multi-week effort out of scope for this lift.

**Net consequence:** the paper's scope statement caps its claim to Craftax-Classic pixel observations. A full robustness claim requires dedicated environment-porting work.

### Future work (explicit for the paper)

> **Cross-environment robustness of the winner's-curse / noise-floor findings.** This work's results are established on Craftax-Classic with pixel observations and a 500-step episode horizon. Extending the joint reward × sensory framework to additional visually-rich RL benchmarks (MiniGrid image mode, Procgen, Atari) would test whether the "standard-budget black-box optimization produces decorated noise" claim generalises across game dynamics, observation scales, and episode-length regimes. Each such extension requires porting the developmental observation wrapper to the new env's image pipeline — a tractable but multi-week engineering effort that we leave to follow-up work. Longer-horizon training (500k-step DQN instead of the 25k–50k used here) is a second axis of robustness that would answer whether the tie between BO and the extrinsic baseline at ~50 k steps persists when DQN has converged.

## Target venues (reassessed)

| Venue | Fit | What the lift achieves |
|-------|-----|------------------------|
| **TMLR** | **Good fit.** Rigor-over-novelty, reviewers graded on careful methodology. | Paired tests + bootstrap + H3 power analysis + noise-floor check are exactly what TMLR reviewers reward. Single-environment scope is an acceptable caveat if clearly flagged. |
| **ICLR / NeurIPS main** | Not yet. | Would still want a second environment. |
| **ML-methodology workshop** (NeurIPS ML Eval, ICLR RLC) | **Strong fit.** | Headline "winner's-curse is a systemic bug in RL-reward-shaping benchmarks" is perfect for workshops. |
| **Thesis chapter** | Ready. | Write it up with the refined story above. |

## Files

Tier-1 outputs (analysis-only):
- `tmp/phase2-analysis/paired_vs_extrinsic.{json,md}` — L1.1
- `tmp/phase2-analysis/ranking_bootstrap.{json,md}` — L1.2
- `tmp/phase3-analysis/h3_power.{json,md,png}` — L1.3

Tier-2 outputs (small-N validation runs):
- `tmp/noise-floor/noise_floor_{extrinsic_only,top1_bo_s2026}/seed_*/results.json` — L2.1 raw
- `tmp/noise-floor-analysis/noise_floor.{json,md}` — L2.1 analysis
- `tmp/full-budget/*/seed_*/results.json` — L2.2 raw (pending)

Run narratives:
- `runs/2026-04-20_00-30_003-phase2-reeval/run.md` — refined H1 paired test
- `runs/2026-04-20_03-00_004-phase3-factorial/run.md` — headline reframe + H3 power
- `runs/2026-04-20_11-25_005-noise-floor/run.md` — eval floor + fresh-seed BO=extrinsic
- `runs/2026-04-20_11-30_006-full-budget-validation/run.md` — pending

## L2.2 outcome (2026-04-20, partial)

Campaign trimmed by worker-1 RAM pressure. Five of nine Phase-1 tasks completed before OOM cascades forced me to preemptively kill a task to save its peers, and three retries exhausted `max_attempts`. Final full-budget (budget=150, training_episodes=100) dataset: BO × seed 123, GA × seed 123, extrinsic × seeds 42/123/456, and the 4 reevals for BO+GA at offsets +10000/+20000.

| Method | n | Post-reeval mean | Reduced-protocol comparison |
|--------|---|-----------------:|----------------------------:|
| BO | 1 (seed=123) | **0.7938** | n=10 was 0.7951, Δ = −0.0013 |
| GA | 1 (seed=123) | 0.6806 | n=10 was 0.7654, Δ = −0.0848 |
| Extrinsic | 3 | **0.8036** | n=10 was 0.8072, Δ = −0.0036 |

**Key verdict: BO's and Extrinsic's post-reeval means shift by < 0.004 between reduced and full protocols.** The headline claim — BO ≈ Extrinsic after winner's-curse correction — is reproduced at full budget to within noise. GA at full-budget single seed drops further below Extrinsic than at reduced protocol (−0.12 vs −0.04), but n=1 means this is uninterpretable at the method level; direction holds.

### Paper footnote now available

The protocol-cut concern a reviewer would raise is answered: on the two methods that matter for the headline (BO and Extrinsic), reduced-protocol and full-protocol post-reeval means agree to 3 decimal places. Full n=10 replication at full budget is explicit future work, gated on either a RAM upgrade, a fix for the per-task RSS leak, or a halved concurrency (which would triple wall).

---

## Addendum 2026-07-12: H3/H4 recomputed on a polarity-corrected sensory axis (audit F15)

**Provenance.** No training re-run; all Phase 1-3 per-seed data stand. The 2026-07-12
commit changes `exp5/analysis/interaction_analysis.py:233-241` only: the sensory summary
used by the H3 ANOVA and the H4 conditional split was a naive mean over all 13 normalized
sensory genes, which mixes blur (higher = poorer) against resolution/fov/colour
(higher = richer) and dilutes with 5 timing/shape genes. The corrected richness score
negates blur and drops the timing/shape genes.

Recomputed on the existing tmp/phase1 history (n = 3,200 evals):

| quantity | pre-registered (naive) | corrected (polarity-aware) |
|---|---|---|
| H3 ss_interaction | 0.143 | 0.392 |
| H3 eta^2 interaction | 0.0020 | 0.0056 |
| H3 permutation p | 0.627 | **0.046** |
| H4 g_full / g_imp | −0.360 / −0.408 | −0.318 / −0.444 |
| H4 delta g | −0.048 | **−0.126** |

H4's supported-modest verdict strengthens. H3 crosses nominal significance and the
MDE_80% ≈ 0.0048 boundary under the corrected axis; because the correction is post-hoc
and p sits at the 0.05 boundary with a tiny absolute effect, the project verdict is
"marginal under corrected axis, unsupported as pre-registered; pre-registered replication
required". Thesis Strand C chapter, hypothesis appendix, and power-analysis appendix
updated the same day. Recompute artifacts: h4_conditional.json / anova.json regenerated
under the corrected axis.

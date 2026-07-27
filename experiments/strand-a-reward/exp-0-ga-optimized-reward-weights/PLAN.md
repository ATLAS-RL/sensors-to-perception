# GA-Optimized Reward Weights: Experiment Plan

## Research Question

Can Genetic Algorithms (GA) effectively optimize intrinsic reward weights for Deep Q-Network (DQN) agents in open-world games, outperforming alternative optimization methods?

## Preliminary Results

- Exp 006 (single seed=42): GA fitness 0.8426 vs Random Search 0.6487
- p < 0.0001 (Wilcoxon rank-sum), Cohen's d ~ 1.26 (large effect)
- GA-evolved weights: curiosity=0.484, exploration=0.261, skill=3.203, death=1.968, entropy=0.017

## Experiments

### Experiment 1: Main Comparison

**Design:** 6 methods x 5 seeds = 30 runs

**Methods:**
1. **GA** — Genetic Algorithm with tournament selection, uniform crossover, Gaussian mutation, and elite preservation (population=20, generations=50)
2. **Random Search** — Uniform random sampling of weight vectors within gene bounds
3. **Bayesian Optimization** — Tree-structured Parzen Estimator (TPE) via Optuna
4. **Hand-tuned** — Expert-designed weights based on domain knowledge and manual tuning
5. **Uniform** — Equal weights across all intrinsic reward components (each gene set to midpoint of its range)
6. **Extrinsic-only** — All intrinsic reward weights set to zero (pure extrinsic reward baseline)

**Compute budget:** Equal budget of 92 evaluations for optimization methods (GA, Random Search, Bayesian Optimization). Hand-tuned, Uniform, and Extrinsic-only are single-point evaluations run across all 5 seeds.

**Hypotheses:**
- **H1:** GA achieves significantly higher fitness than Random Search (p < 0.05)
- **H2:** GA achieves significantly higher fitness than Bayesian Optimization (p < 0.05)
- **H3:** GA achieves significantly higher fitness than Hand-tuned weights (p < 0.05)
- **H4:** All optimization methods outperform Uniform and Extrinsic-only baselines
- **H5:** GA shows lower variance across seeds than Random Search

### Experiment 2: GA Hyperparameter Sensitivity

**Design:** 12 configs x 5 seeds = 60 runs

**Varied hyperparameters (one-at-a-time from default):**
- Population size: {10, 20, 30, 50}
- Mutation rate: {0.05, 0.1, 0.2, 0.3}
- Crossover rate: {0.5, 0.7, 0.9}
- Tournament size: {2, 3, 5}

Note: The default configuration (pop=20, mut=0.1, cx=0.7, tourn=3) counts once across all groups, giving 12 unique configs total.

### Experiment 3: Operator Ablation

**Design:** 7 configs x 5 seeds = 35 runs

**Selection operators:**
1. Tournament (k=3)
2. Roulette wheel
3. Rank-based

**Crossover operators:**
4. Uniform crossover
5. One-point crossover
6. Blend crossover (BLX-alpha)

**Mutation operators:**
7. Gaussian mutation
8. Polynomial mutation (default is Gaussian; the baseline config is shared with one of the above)

Note: The baseline config (tournament + uniform + Gaussian) is counted once, yielding 7 unique configs.

### Experiment 4: Gene Sensitivity Analysis

**Design:** 15 configs x 5 seeds = 75 runs

**Single-gene optimization (5 configs):** Optimize one gene at a time while holding others at their default (midpoint) values:
1. Curiosity only
2. Exploration only
3. Skill completion only
4. Death penalty only
5. Action entropy only

**Gene-pair optimization (10 configs):** Optimize two genes simultaneously while holding others at default:
6. Curiosity + Exploration
7. Curiosity + Skill completion
8. Curiosity + Death penalty
9. Curiosity + Action entropy
10. Exploration + Skill completion
11. Exploration + Death penalty
12. Exploration + Action entropy
13. Skill completion + Death penalty
14. Skill completion + Action entropy
15. Death penalty + Action entropy

### Experiment 5: Compute Budget Scaling

**Design:** 5 budgets x 3 methods x 5 seeds = 75 runs

**Evaluation budgets:** {24, 48, 92, 180, 360} evaluations

**Methods:** GA, Random Search, Bayesian Optimization

This experiment measures how each method's performance scales with compute, revealing whether GA's advantage holds at both low and high budgets.

### Experiment 6: Training Length Transfer

**Design:** 3 weight sets x 3 training lengths x 5 seeds = 45 evaluation runs

**Weight sets:** Best weights from GA, Random Search, and Hand-tuned (from Experiment 1)

**Training lengths:** {100k, 200k, 500k} timesteps

This experiment tests whether weights optimized at the standard training length (200k steps) transfer to shorter or longer training regimes.

### Experiment 7: Fitness Function Ablation

**Design:** 5 fitness functions x 5 seeds = 25 runs

**Fitness function variants:**
1. **Balanced** (default): 0.4 x success_rate + 0.3 x efficiency + 0.3 x normalized_reward
2. **Success-only**: 1.0 x success_rate
3. **Reward-only**: 1.0 x normalized_reward
4. **Success-heavy**: 0.7 x success_rate + 0.15 x efficiency + 0.15 x normalized_reward
5. **Efficiency-heavy**: 0.15 x success_rate + 0.7 x efficiency + 0.15 x normalized_reward

Each variant runs a full GA optimization to determine how the fitness function formulation affects the evolved weights and downstream agent performance.

## Statistical Methodology

- **Omnibus test:** Kruskal-Wallis (non-parametric, appropriate for small n=5 per group)
- **Pairwise comparisons:** Wilcoxon rank-sum test with Holm-Bonferroni correction for multiple comparisons
- **Effect sizes:** Cohen's d with Hedges' correction (small-sample bias adjustment), Cliff's delta (non-parametric effect size)
- **Confidence intervals:** BCa bootstrap (10,000 resamples) for all reported metrics
- **Significance level:** alpha = 0.05 throughout

## Shared Settings

- **Agent:** Double DQN with dueling architecture, CNN encoder (63x63 RGB -> 512-dim features)
- **Chromosome:** 5-gene `RewardWeightChromosome` with gene-specific bounds:
  - curiosity [0, 2]
  - exploration [0, 1]
  - skill_completion [0, 5]
  - death_penalty [0, 10]
  - action_entropy [0, 0.1]
- **Fitness function:** 0.4 x success_rate + 0.3 x efficiency + 0.3 x normalized_reward
- **Seeds:** 42, 123, 456, 789, 1337
- **Environment:** Craftax-Classic, 63x63 RGB observations, 17 discrete actions
- **Training timesteps:** 200k per evaluation (default)

## Compute Budget

| Experiment | Runs | Est. GPU-Hours |
|---|---|---|
| Exp 1: Main Comparison | 30 | ~25 |
| Exp 2: Hyperparameter Sensitivity | 60 | ~180 |
| Exp 3: Operator Ablation | 35 | ~105 |
| Exp 4: Gene Sensitivity | 75 | ~110 |
| Exp 5: Compute Scaling | 75 | ~100 |
| Exp 6: Training Transfer | 45 | ~8 |
| Exp 7: Fitness Ablation | 25 | ~75 |
| **Total** | **~345** | **~600** |

## Execution Order

1. **Exp 1** (Main Comparison) — Central result; establishes whether GA outperforms baselines
2. **Exp 7** (Fitness Ablation) — Validates the fitness function choice before deeper investigation
3. **Exp 3** (Operator Ablation) — Validates the GA operator configuration
4. **Exp 2** (Hyperparameter Sensitivity) — Robustness check across hyperparameter ranges
5. **Exp 4** (Gene Sensitivity) — Mechanistic understanding of individual gene contributions
6. **Exp 5** (Compute Scaling) — Practical guidance on compute allocation
7. **Exp 6** (Training Transfer) — Generalizability of optimized weights to different training regimes

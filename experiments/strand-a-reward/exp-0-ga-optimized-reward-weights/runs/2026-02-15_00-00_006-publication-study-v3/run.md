# Publication Study v3 (Final)

| Field   | Value |
|---------|-------|
| Date    | 2026-02-15 |
| Project | ga-optimized-reward-weights-exp |
| Status  | completed |

## Why

Equal-budget GA vs random comparison with corrected statistical methodology. Addresses two critical flaws from v2: compute-unfair comparison (20 vs ~120 evaluations) and flawed Mann-Whitney test (using monotonically non-decreasing generation-best values instead of independent population values).

## What Changed

Random baseline increased from 20 to 92 chromosomes to match GA's total evaluation budget (~92 evaluations). Statistical tests now use the GA's final population fitness values (8 independent values) instead of generation-best values.

## Command

```bash
cd game-ai
uv run python scripts/run_publication_study.py
```

## Configuration

| Parameter | Value |
|-----------|-------|
| Population size | 8 |
| Generations | 15 |
| GA total evaluations | ~92 |
| Random search evaluations | 92 |
| Timesteps per evaluation | 100,000 |
| Workers | 2 (GPU 0) |
| Seed | 42 |
| Baseline evaluations | 3 (averaged) |
| Fitness formula | 0.4 * success_rate + 0.3 * efficiency + 0.3 * reward |
| Runtime | 68.6 min |

## Results

| Metric | GA Best | GA Pop Mean | Random Mean | Fixed Baseline |
|--------|---------|-------------|-------------|----------------|
| Fitness | 0.8426 | 0.8142 +/- 0.0309 | 0.6487 +/- 0.1310 | 0.5367 |
| Success rate | -- | -- | 60.9% | 40.0% |
| Improvement | +29.9% over random | +25.5% over random | -- | -- |

**Phase 1 -- Baseline (fixed weights):** Fitness 0.5367, success rate 40.0%, efficiency 0.7571. Individual runs: 0.6707, 0.4193, 0.5200 (high variance).

**Phase 2 -- GA Optimization:** Best fitness 0.8426 (gen 3, stable thereafter). Final population mean 0.8142 (std 0.0309). Best weights: curiosity=0.48, exploration=0.26, skill_completion=3.20, death_penalty=4.12, entropy=0.02. Even the worst GA individual (0.7421) outperforms the random mean.

**Phase 3 -- Random Search (92 chromosomes, equal budget):** Mean 0.6487 +/- 0.1310, best 0.8380. Best-of-92 nearly matches GA best (0.5% gap), but the GA's advantage is population-level reliability.

**Statistical Tests:**
- Mann-Whitney U=681.0, p<0.0001 (n_GA=8, n_random=92)
- Welch's t=9.19, p<0.0001
- Cohen's d=1.26 (very large effect)

**Key insight:** The GA's value is not finding a slightly better peak (0.8426 vs 0.8380) but producing reliably high-quality configurations. All 8 GA final population members are high-fitness (std=0.031), while random search has 4x higher variance (std=0.131). The GA's 25th percentile (0.808) exceeds random's 75th percentile (0.767).

**Gate**: GO -- publication-ready results with equal-budget comparison, correct statistical methodology, and very large effect size. Remaining limitation: single seed.

## Next

Multi-seed replication and additional optimizer baselines (Bayesian optimization) for stronger publication claims. Consider ablation studies on GA operators and transfer tests to longer training horizons.

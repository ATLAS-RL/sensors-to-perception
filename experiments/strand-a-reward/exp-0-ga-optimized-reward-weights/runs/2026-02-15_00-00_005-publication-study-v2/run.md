# Publication Study v2

| Field   | Value |
|---------|-------|
| Date    | 2026-02-15 |
| Project | ga-optimized-reward-weights-exp |
| Status  | completed |

## Why

Fix the biased random baseline from v1 by using uniform sampling across the full parameter space, and increase random samples to 20 for stronger statistical comparison.

## What Changed

Random baseline changed from Gaussian to uniform sampling (genes drawn from U(0,1), scaled to actual ranges). Increased random chromosomes from 5 to 20. Baseline evaluation changed to use the same evaluation protocol as GA/random for fair comparison.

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
| Timesteps | 100,000 |
| Workers | 2 (GPU) |
| Seed | 42 |
| Random chromosomes | 20 |
| Runtime | 40.7 min |

## Results

| Metric | GA Best | GA Pop Avg | Random Mean | Fixed Baseline |
|--------|---------|------------|-------------|----------------|
| Fitness | 0.8533 | 0.8134 | 0.6622 +/- 0.1320 | 0.6549 |

**Phase 1 -- Baseline (fixed weights):** Fitness 0.6549, success rate 56.7%, efficiency 0.926.

**Phase 2 -- GA Optimization:** Best fitness 0.8533 (gen 10). Best weights: curiosity=0.10, exploration=0.0, skill_completion=2.67, death_penalty=6.25, action_entropy=0.04. GA again eliminates curiosity/exploration and amplifies task-oriented signals.

**Phase 3 -- Uniform Random (20 chromosomes):** Mean fitness 0.6622 +/- 0.1320, best 0.8225.

**Statistics:** Mann-Whitney U=296.0, p<0.0001. Cohen's d=1.45 (very large effect).

Improvement over v1: GA vs random improvement went from +7.2% (biased) to +28.9% (uniform). The biased random in v1 had clustered near good values (mean 0.781), while uniform random covers the full space (mean 0.662).

Issue identified:
- **Unequal compute budget**: 20 random evaluations vs ~120 GA evaluations -- a 6x compute advantage for the GA. Not a fair comparison.

**Gate**: PIVOT -- strong results but compute-unfair comparison would not survive peer review. Need equal-budget random baseline.

## Next

Run 006: equal-budget comparison with 92 random chromosomes to match GA's total evaluations.

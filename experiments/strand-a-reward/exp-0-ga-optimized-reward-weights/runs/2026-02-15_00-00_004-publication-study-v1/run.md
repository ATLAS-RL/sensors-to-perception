# Publication Study v1

| Field   | Value |
|---------|-------|
| Date    | 2026-02-15 |
| Project | ga-optimized-reward-weights-exp |
| Status  | completed |

## Why

First attempt at publication-quality results comparing GA-optimized reward weights against baselines. Needed to demonstrate that GA optimization produces statistically better reward weight configurations than random search.

## What Changed

Full 4-phase pipeline: baseline evaluation, GA optimization (15 generations), random baseline comparison, and report generation.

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
| Episodes per eval | 30 |
| Random chromosomes | 5 |
| Fitness formula | 0.4 * success_rate + 0.3 * efficiency + 0.3 * reward |
| Runtime | 42.9 min |

## Results

| Metric | GA Best | Random Mean | Improvement |
|--------|---------|-------------|-------------|
| Fitness | 0.8370 | 0.7809 +/- 0.0392 | +7.2% |

**Phase 1 -- Baseline (fixed weights):** Success rate 69.4%, avg reward -23.96.

**Phase 2 -- GA Optimization:** Best fitness 0.8370 (gen 11). Best weights: curiosity=0.0, exploration=0.51, skill_completion=0.84, death_penalty=7.60, action_entropy=0.01. GA discovered a non-obvious strategy: zero out curiosity, maximize death penalty.

**Phase 3 -- Random Baseline:** Mean fitness 0.7809 +/- 0.0392, mean success rate 92.0%. Only 5 random chromosomes evaluated.

Issues identified:
1. **Biased random baseline**: Random chromosomes sampled from Gaussian instead of uniform distribution, clustering near known-good values.
2. **Insufficient random samples**: Only 5 random samples -- too few for statistical validity.
3. **GA barely beats random**: GA best (0.837) vs random best (0.831) is only +0.8%, not statistically significant with n=5.

**Gate**: PIVOT -- results not publishable due to biased random baseline and insufficient samples. Need uniform sampling and more random chromosomes.

## Next

Run 005: fix random baseline to use uniform sampling and increase to 20 random chromosomes.

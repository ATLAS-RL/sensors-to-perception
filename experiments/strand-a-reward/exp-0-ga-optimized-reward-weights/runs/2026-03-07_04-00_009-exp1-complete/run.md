# Exp 1 Main Comparison — Complete (All 6 Methods × 5 Seeds)

| Field   | Value |
|---------|-------|
| Date    | 2026-03-07 |
| Project | ga-optimized-reward-weights-exp |
| Status  | completed |

## Why

Full 6-method × 5-seed main comparison to test whether GA-optimized reward weights outperform baselines under equal compute budget (~92 evaluations each). This is the core experiment for the thesis.

## What Changed

From partial run (run 008):
- No code changes — resumed with cached GA and RS results
- Temporarily removed `tmp/` from `.gitignore` for Ray packaging (restored after submission)

## Command

```
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp1_comparison.py --ray --gpus-per-task 0.5
```

- **Job ID**: `raysubmit_G1QDe7JGxrxmf7mn`
- **Raw results**: `tmp/exp1/<method>/seed_<N>/results.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (GA, Random Search, Bayesian Opt, Hand-tuned, Uniform, Extrinsic-only) |
| Seeds | 5 [42, 123, 456, 789, 1337] |
| Episodes per eval | 50 |
| Eval episodes | 80 |
| Max steps/episode | 500 |
| GPUs per task | 0.5 |
| GA config | pop=12, elite=2, gen=8, cx=0.7, mut=0.3, sigma=0.1 |
| RS/BO evaluations | 92 |

## Results

### Summary (ranked by fitness)

| Rank | Method | Mean ± Std | 95% CI |
|------|--------|-----------|--------|
| 1 | **Bayesian Opt** | 0.8289 ± 0.0027 | [0.8273, 0.8317] |
| 2 | Random Search | 0.8193 ± 0.0042 | [0.8170, 0.8231] |
| 3 | Extrinsic-only | 0.8133 ± 0.0141 | [0.8023, 0.8251] |
| 4 | **GA** | 0.8029 ± 0.0098 | [0.7936, 0.8090] |
| 5 | Hand-tuned | 0.5992 ± 0.1244 | [0.5106, 0.7064] |
| 6 | Uniform | 0.5362 ± 0.0729 | [0.4832, 0.6045] |

### Per-Seed Breakdown

| Method | Seed 42 | Seed 123 | Seed 456 | Seed 789 | Seed 1337 |
|--------|---------|----------|----------|----------|-----------|
| GA | 0.7879 | 0.8039 | 0.8080 | 0.8004 | 0.8142 |
| Random Search | 0.8188 | 0.8258 | 0.8189 | 0.8189 | 0.8142 |
| Bayesian Opt | 0.8264 | 0.8291 | 0.8280 | 0.8263 | 0.8335 |
| Hand-tuned | 0.6820 | 0.4790 | 0.5353 | 0.5245 | 0.7751 |
| Uniform | 0.6439 | 0.4757 | 0.5725 | 0.4702 | 0.5184 |
| Extrinsic-only | 0.8121 | 0.7938 | 0.8095 | 0.8329 | 0.8179 |

### Statistical Tests

**Omnibus**: Kruskal-Wallis H=25.26, **p=0.000124** (significant at alpha=0.05)

**Pairwise Cohen's d** (key comparisons):

| Comparison | d | Cliff's delta | Corrected p |
|-----------|---|---------------|-------------|
| BO vs GA | 3.27 | 1.000 | 0.1190 |
| RS vs GA | 1.97 | 1.000 | 0.1190 |
| Extrinsic-only vs GA | 0.77 | 0.520 | 0.6667 |
| GA vs Hand-tuned | 2.09 | 1.000 | 0.1190 |
| GA vs Uniform | 4.63 | 1.000 | 0.1190 |
| BO vs RS | 2.47 | 1.000 | 0.1190 |

**Statistical limitation**: With n=5 per group, the minimum possible Holm-Bonferroni-corrected Wilcoxon p-value is 0.1190. No pairwise comparison can reach p<0.05 at this sample size, despite fully separated distributions and large effect sizes.

### GA Convergence (seed 42, representative)

| Gen | Best | Avg | Diversity |
|-----|------|-----|-----------|
| 1 | 0.7999 | 0.7032 | 0.5785 |
| 2 | 0.8151 | 0.7175 | 0.4104 |
| 3 | 0.8151 | 0.7490 | 0.4596 |
| 4 | 0.8171 | 0.7283 | 0.4725 |
| 5 | 0.8200 | 0.7563 | 0.4742 |
| 6 | 0.8247 | 0.8067 | 0.3343 |
| 7 | 0.8247 | 0.8057 | 0.2578 |
| 8 | 0.8247 | 0.8037 | 0.3070 |

### Wall Time

| Method | Per-seed time | Total |
|--------|--------------|-------|
| BO | ~62 min | ~5.1h |
| GA | ~60 min (est.) | ~5h |
| RS | ~60 min (est.) | ~5h |
| Hand-tuned | ~42 sec | ~3.5 min |
| Uniform | ~40 sec | ~3.3 min |
| Extrinsic-only | ~40 sec | ~3.4 min |

## Gate 1 Decision

**STOP / PIVOT** — GA does not beat any optimizer baseline.

GA (0.8029) is ranked 4th of 6, behind BO (0.8289), RS (0.8193), and Extrinsic-only (0.8133). This is the worst-case scenario from the contingency plan.

Key concerns:
1. **BO >> GA** (d=3.27): Bayesian optimization with TPE substantially outperforms GA under equal compute budget (92 evals).
2. **RS >> GA** (d=1.97): Random search also beats GA — structured search is counter-productive.
3. **Extrinsic-only > GA** (d=0.77): Even without any intrinsic rewards, performance is comparable. This questions whether intrinsic rewards help at the 50-episode training horizon.
4. **Statistical power**: n=5 is insufficient for corrected pairwise significance. Would need n=10+ for Holm-Bonferroni-corrected Wilcoxon to reach p<0.05.

### Possible Pivots

1. **Exp 5 (Scaling)** — Test whether GA advantage emerges at longer training horizons (100, 200, 500 episodes) where intrinsic rewards may matter more.
2. **Increase to 10 seeds** — Won't change rankings but enables pairwise significance.
3. **Redesign GA** — More generations (30+), larger population (20+), or different fitness function.
4. **Reframe narrative** — GA as parallelizable structured search; comparative study of optimization methods for reward shaping rather than GA-superiority claim.

## Next

1. Decide on pivot strategy (see plan.md for options)
2. If pivoting to Exp 5: run scaling study across compute budgets
3. If stopping: document negative result and reframe thesis narrative

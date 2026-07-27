# Phase 1 Analysis

Results dir: `tmp/full-budget`

## Phase 1 leaderboard (pre-reeval)

| Rank | Method | Mean | Std | 95% CI | n |
|-----:|--------|-----:|----:|--------|--:|
| 1 | Bayesian Opt (TPE) | 0.8274 | 0.0000 | [0.8274, 0.8274] | 1 |
| 2 | GA | 0.8199 | 0.0000 | [0.8199, 0.8199] | 1 |
| 3 | Extrinsic Only | 0.8036 | 0.0183 | [0.7829, 0.8178] | 3 |

## Pairwise comparisons (Welch + Holm-Bonferroni across 21 pairs)

| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |
|---|---|---------------:|----------:|------:|-------:|
| GA | Bayesian Opt (TPE) | -0.0075 | +nan | nan | 1 |
| GA | Extrinsic Only | +0.0162 | +nan | nan | 1 |
| Bayesian Opt (TPE) | Extrinsic Only | +0.0238 | +nan | nan | 1 |

## Top-5 configs

| # | method | seed | fitness | reward_genes (first 5) |
|--:|--------|-----:|--------:|------------------------|
| 1 | Bayesian Opt (TPE) | 123 | 0.8274 | [0.06, 0.205, 0.889, 0.097, 0.112] |
| 2 | GA | 123 | 0.8199 | [0.179, 0.785, 0.902, 0.461, 0.038] |
# Phase 1 Analysis

Results dir: `tmp/phase0-smoke`

## Phase 1 leaderboard (pre-reeval)

| Rank | Method | Mean | Std | 95% CI | n |
|-----:|--------|-----:|----:|--------|--:|
| 1 | Random Search | 0.8176 | 0.0000 | [0.8176, 0.8176] | 1 |

## Pairwise comparisons (Welch + Holm-Bonferroni across 21 pairs)

| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |
|---|---|---------------:|----------:|------:|-------:|

## Top-5 configs

| # | method | seed | fitness | reward_genes (first 5) |
|--:|--------|-----:|--------:|------------------------|
| 1 | Random Search | 42 | 0.8176 | [0.13, 0.476, 0.227, 0.67, 0.437] |
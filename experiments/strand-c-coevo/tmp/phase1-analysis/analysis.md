# Phase 1 Analysis

Results dir: `tmp/phase1`

## Phase 1 leaderboard (pre-reeval)

| Rank | Method | Mean | Std | 95% CI | n |
|-----:|--------|-----:|----:|--------|--:|
| 1 | Bayesian Opt (TPE) | 0.8223 | 0.0025 | [0.8208, 0.8238] | 10 |
| 2 | GA | 0.8221 | 0.0014 | [0.8213, 0.8230] | 10 |
| 3 | CMA-ES | 0.8220 | 0.0016 | [0.8211, 0.8229] | 10 |
| 4 | Random Search | 0.8210 | 0.0018 | [0.8199, 0.8220] | 10 |
| 5 | Extrinsic Only | 0.8072 | 0.0236 | [0.7922, 0.8198] | 10 |
| 6 | Uniform | 0.6579 | 0.0955 | [0.5994, 0.7114] | 10 |
| 7 | Hand-tuned | 0.6306 | 0.1514 | [0.5329, 0.7077] | 10 |

## Pairwise comparisons (Welch + Holm-Bonferroni across 21 pairs)

| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |
|---|---|---------------:|----------:|------:|-------:|
| GA | Uniform | +0.1643 | +2.330 | 0.0004102 | 0.008514 |
| Random Search | Uniform | +0.1631 | +2.314 | 0.000431 | 0.008514 |
| Bayesian Opt (TPE) | Uniform | +0.1645 | +2.333 | 0.0004054 | 0.008514 |
| CMA-ES | Uniform | +0.1642 | +2.329 | 0.0004118 | 0.008514 |
| Extrinsic Only | Uniform | +0.1494 | +2.057 | 0.0007011 | 0.01192 |
| GA | Hand-tuned | +0.1916 | +1.714 | 0.003101 | 0.04925 |
| Random Search | Hand-tuned | +0.1904 | +1.704 | 0.003216 | 0.04925 |
| Bayesian Opt (TPE) | Hand-tuned | +0.1918 | +1.716 | 0.003078 | 0.04925 |
| CMA-ES | Hand-tuned | +0.1915 | +1.713 | 0.003111 | 0.04925 |
| Extrinsic Only | Hand-tuned | +0.1767 | +1.562 | 0.004938 | 0.05925 |
| GA | Extrinsic Only | +0.0149 | +0.852 | 0.07776 | 0.8188 |
| Random Search | Extrinsic Only | +0.0137 | +0.785 | 0.09981 | 0.8188 |
| Bayesian Opt (TPE) | Extrinsic Only | +0.0151 | +0.862 | 0.07443 | 0.8188 |
| CMA-ES | Extrinsic Only | +0.0148 | +0.846 | 0.07944 | 0.8188 |
| GA | Random Search | +0.0012 | +0.688 | 0.1267 | 0.8872 |
| GA | Bayesian Opt (TPE) | -0.0002 | -0.109 | 0.8026 | 1 |
| GA | CMA-ES | +0.0001 | +0.061 | 0.8886 | 1 |
| Random Search | Bayesian Opt (TPE) | -0.0014 | -0.603 | 0.1779 | 1 |
| Random Search | CMA-ES | -0.0011 | -0.596 | 0.1812 | 1 |
| Bayesian Opt (TPE) | CMA-ES | +0.0003 | +0.148 | 0.7344 | 1 |
| Uniform | Hand-tuned | +0.0273 | +0.207 | 0.6363 | 1 |

## Top-5 configs

| # | method | seed | fitness | reward_genes (first 5) |
|--:|--------|-----:|--------:|------------------------|
| 1 | Bayesian Opt (TPE) | 2026 | 0.8264 | [0.046, 0.003, 0.97, 0.223, 0.478] |
| 2 | Bayesian Opt (TPE) | 42 | 0.8247 | [0.071, 0.338, 0.727, 0.965, 0.746] |
| 3 | GA | 123 | 0.8246 | [0.003, 0.877, 0.477, 0.541, 0.985] |
| 4 | Bayesian Opt (TPE) | 99 | 0.8243 | [0.282, 0.151, 0.639, 0.632, 0.883] |
| 5 | Bayesian Opt (TPE) | 123 | 0.8241 | [0.029, 0.638, 0.318, 0.238, 0.537] |

## Winner's-curse gap (pair-averaged over reeval offsets where available)

| Method | n | n_both | Mean gap | Std gap | Mean |Δ_ab| | p(gap≠0) |
|--------|--:|-------:|---------:|--------:|-------------:|---------:|
| CMA-ES | 10 | 10 | +0.0774 | 0.1004 | 0.1408 | 0.03749 |
| Random Search | 10 | 10 | +0.0665 | 0.0655 | 0.0794 | 0.01059 |
| GA | 10 | 10 | +0.0567 | 0.0457 | 0.0882 | 0.003495 |
| Bayesian Opt (TPE) | 10 | 10 | +0.0272 | 0.0288 | 0.0288 | 0.01511 |

### Pairwise gap-by-method (Welch + Holm)

| A | B | Δmean-gap | Hedges' g | raw p | Holm p |
|---|---|----------:|----------:|------:|-------:|
| GA | Bayesian Opt (TPE) | +0.0295 | +0.740 | 0.1044 | 0.6266 |
| Random Search | Bayesian Opt (TPE) | +0.0393 | +0.745 | 0.1069 | 0.6266 |
| Bayesian Opt (TPE) | CMA-ES | -0.0502 | -0.651 | 0.1582 | 0.6329 |
| GA | Random Search | -0.0098 | -0.167 | 0.7023 | 1 |
| GA | CMA-ES | -0.0207 | -0.254 | 0.5637 | 1 |
| Random Search | CMA-ES | -0.0109 | -0.123 | 0.7783 | 1 |
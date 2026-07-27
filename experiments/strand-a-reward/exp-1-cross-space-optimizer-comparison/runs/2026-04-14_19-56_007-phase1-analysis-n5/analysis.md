# Phase 1 Analysis

## Scale ladder (mean ± std)

| Method | sanity (b=24) | mid (b=48) | full (b=96) |
|--------|--------------:|-----------:|------------:|
| GA | 0.8279 ± 0.0041 (n=3) | 0.8134 ± 0.0141 (n=3) | 0.8104 ± 0.0149 (n=5) |
| Random Search | 0.8140 ± 0.0099 (n=3) | 0.8096 ± 0.0050 (n=3) | 0.8138 ± 0.0047 (n=5) |
| Bayesian Opt (TPE) | 0.8169 ± 0.0062 (n=3) | 0.8226 ± 0.0064 (n=3) | 0.8232 ± 0.0031 (n=5) |
| CMA-ES | 0.8091 ± 0.0121 (n=3) | 0.8185 ± 0.0026 (n=3) | 0.8275 ± 0.0033 (n=5) |
| Extrinsic Only | 0.8060 ± 0.0297 (n=3) | 0.7825 ± 0.0532 (n=3) | 0.8221 ± 0.0117 (n=5) |
| Uniform | 0.4595 ± 0.2162 (n=3) | 0.5780 ± 0.0526 (n=3) | 0.5753 ± 0.0558 (n=5) |
| Hand-tuned | 0.6077 ± 0.0988 (n=3) | 0.6708 ± 0.1442 (n=3) | 0.6348 ± 0.0717 (n=5) |

## GA's rank trajectory

- sanity (budget=24): GA 0.8279 ± 0.0041
- mid (budget=48): GA 0.8134 ± 0.0141
- full (budget=96): GA 0.8104 ± 0.0149 (n=5)

## Full-scale ranking

| Rank | Method | Mean | Std | 95% CI | n |
|-----:|--------|-----:|----:|-------|--:|
| 1 | CMA-ES | 0.8275 | 0.0033 | [0.8253, 0.8304] | 5 |
| 2 | Bayesian Opt (TPE) | 0.8232 | 0.0031 | [0.8209, 0.8255] | 5 |
| 3 | Extrinsic Only | 0.8221 | 0.0117 | [0.8121, 0.8300] | 5 |
| 4 | Random Search | 0.8138 | 0.0047 | [0.8104, 0.8176] | 5 |
| 5 | GA | 0.8104 | 0.0149 | [0.7970, 0.8214] | 5 |
| 6 | Hand-tuned | 0.6348 | 0.0717 | [0.5777, 0.6918] | 5 |
| 7 | Uniform | 0.5753 | 0.0558 | [0.5327, 0.6182] | 5 |

**Winner at full scale: CMA-ES**

## Pairwise significance (Holm-Bonferroni corrected)

| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |
|---|---|----------------:|----------:|------:|-------:|
| GA | Uniform | +0.2351 | +5.202 | 0.0004245 | 0.008779 |
| Extrinsic Only | Uniform | +0.2468 | +5.532 | 0.000418 | 0.008779 |
| CMA-ES | Uniform | +0.2522 | +5.765 | 0.0005235 | 0.009946 |
| Bayesian Opt (TPE) | Uniform | +0.2478 | +5.667 | 0.0005627 | 0.01013 |
| Random Search | Uniform | +0.2385 | +5.442 | 0.0006338 | 0.01077 |
| Random Search | CMA-ES | -0.0137 | -3.055 | 0.0009578 | 0.01533 |
| GA | Hand-tuned | +0.1757 | +3.065 | 0.004589 | 0.05721 |
| Random Search | Hand-tuned | +0.1790 | +3.184 | 0.004953 | 0.05721 |
| Bayesian Opt (TPE) | Hand-tuned | +0.1884 | +3.354 | 0.004153 | 0.05721 |
| CMA-ES | Hand-tuned | +0.1927 | +3.431 | 0.003814 | 0.05721 |
| Extrinsic Only | Hand-tuned | +0.1874 | +3.296 | 0.003816 | 0.05721 |
| Random Search | Bayesian Opt (TPE) | -0.0094 | -2.141 | 0.007352 | 0.07352 |
| GA | CMA-ES | -0.0171 | -1.427 | 0.06132 | 0.5519 |
| Bayesian Opt (TPE) | CMA-ES | -0.0044 | -1.228 | 0.06403 | 0.5519 |
| GA | Bayesian Opt (TPE) | -0.0127 | -1.067 | 0.1296 | 0.9071 |
| GA | Random Search | -0.0034 | -0.274 | 0.6524 | 1 |
| GA | Extrinsic Only | -0.0117 | -0.789 | 0.2069 | 1 |
| Random Search | Extrinsic Only | -0.0083 | -0.847 | 0.1957 | 1 |
| Bayesian Opt (TPE) | Extrinsic Only | +0.0010 | +0.108 | 0.8581 | 1 |
| CMA-ES | Extrinsic Only | +0.0054 | +0.565 | 0.3714 | 1 |
| Uniform | Hand-tuned | -0.0594 | -0.836 | 0.1837 | 1 |
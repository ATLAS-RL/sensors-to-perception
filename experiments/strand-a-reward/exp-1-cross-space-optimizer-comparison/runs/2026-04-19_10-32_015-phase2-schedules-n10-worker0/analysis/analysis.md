# Phase 1 Analysis

## Scale ladder (mean ± std)

| Method | sanity (b=24) | mid (b=48) | full (b=96) |
|--------|-------:|-------:|-------:|
| GA | 0.8279 ± 0.0041 (n=3) | 0.8134 ± 0.0141 (n=3) | 0.8305 ± 0.0029 (n=10) |
| Random Search | 0.8140 ± 0.0099 (n=3) | 0.8096 ± 0.0050 (n=3) | 0.8298 ± 0.0024 (n=10) |
| Bayesian Opt (TPE) | 0.8169 ± 0.0062 (n=3) | 0.8226 ± 0.0064 (n=3) | 0.8289 ± 0.0017 (n=10) |
| CMA-ES | 0.8091 ± 0.0121 (n=3) | 0.8185 ± 0.0026 (n=3) | 0.8297 ± 0.0030 (n=10) |
| Extrinsic Only | 0.8060 ± 0.0297 (n=3) | 0.7825 ± 0.0532 (n=3) | 0.8023 ± 0.0167 (n=10) |
| Uniform | 0.4595 ± 0.2162 (n=3) | 0.5780 ± 0.0526 (n=3) | 0.8116 ± 0.0142 (n=10) |
| Hand-tuned | 0.6077 ± 0.0988 (n=3) | 0.6708 ± 0.1442 (n=3) | 0.8031 ± 0.0364 (n=10) |

## GA's rank trajectory

- sanity (budget=24): GA 0.8279 ± 0.0041
- mid (budget=48): GA 0.8134 ± 0.0141
- full (budget=96): GA 0.8305 ± 0.0029 (n=10)

## Full-scale ranking

| Rank | Method | Mean | Std | 95% CI | n |
|-----:|--------|-----:|----:|-------|--:|
| 1 | GA | 0.8305 | 0.0029 | [0.8289, 0.8322] | 10 |
| 2 | Random Search | 0.8298 | 0.0024 | [0.8285, 0.8312] | 10 |
| 3 | CMA-ES | 0.8297 | 0.0030 | [0.8281, 0.8316] | 10 |
| 4 | Bayesian Opt (TPE) | 0.8289 | 0.0017 | [0.8279, 0.8300] | 10 |
| 5 | Uniform | 0.8116 | 0.0142 | [0.8028, 0.8196] | 10 |
| 6 | Hand-tuned | 0.8031 | 0.0364 | [0.7795, 0.8180] | 10 |
| 7 | Extrinsic Only | 0.8023 | 0.0167 | [0.7923, 0.8117] | 10 |

**Winner at full scale: GA**

## Pairwise significance (Holm-Bonferroni corrected)

| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |
|---|---|----------------:|----------:|------:|-------:|
| GA | Extrinsic Only | +0.0282 | +2.248 | 0.0004393 | 0.009224 |
| Random Search | Extrinsic Only | +0.0274 | +2.200 | 0.0005421 | 0.0106 |
| CMA-ES | Extrinsic Only | +0.0274 | +2.183 | 0.0005302 | 0.0106 |
| Bayesian Opt (TPE) | Extrinsic Only | +0.0266 | +2.141 | 0.0006928 | 0.01247 |
| GA | Uniform | +0.0189 | +1.771 | 0.002151 | 0.03657 |
| Random Search | Uniform | +0.0182 | +1.714 | 0.002781 | 0.0445 |
| CMA-ES | Uniform | +0.0181 | +1.695 | 0.002788 | 0.0445 |
| Bayesian Opt (TPE) | Uniform | +0.0173 | +1.644 | 0.003767 | 0.05274 |
| GA | Hand-tuned | +0.0274 | +1.018 | 0.04119 | 0.5354 |
| Random Search | Hand-tuned | +0.0267 | +0.992 | 0.04556 | 0.5468 |
| Bayesian Opt (TPE) | Hand-tuned | +0.0259 | +0.961 | 0.05138 | 0.5468 |
| CMA-ES | Hand-tuned | +0.0267 | +0.989 | 0.04592 | 0.5468 |
| GA | Random Search | +0.0007 | +0.263 | 0.5478 | 1 |
| GA | Bayesian Opt (TPE) | +0.0016 | +0.636 | 0.1582 | 1 |
| GA | CMA-ES | +0.0008 | +0.246 | 0.5727 | 1 |
| Random Search | Bayesian Opt (TPE) | +0.0009 | +0.394 | 0.3704 | 1 |
| Random Search | CMA-ES | +0.0000 | +0.014 | 0.9738 | 1 |
| Bayesian Opt (TPE) | CMA-ES | -0.0008 | -0.314 | 0.4754 | 1 |
| Extrinsic Only | Uniform | -0.0093 | -0.572 | 0.1985 | 1 |
| Extrinsic Only | Hand-tuned | -0.0007 | -0.024 | 0.9555 | 1 |
| Uniform | Hand-tuned | +0.0085 | +0.296 | 0.5028 | 1 |
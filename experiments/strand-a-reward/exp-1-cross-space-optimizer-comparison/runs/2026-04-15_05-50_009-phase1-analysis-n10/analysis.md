# Phase 1 Analysis

## Scale ladder (mean ± std)

| Method | sanity (b=24) | mid (b=48) | full (b=96) |
|--------|--------------:|-----------:|------------:|
| GA | 0.8279 ± 0.0041 (n=3) | 0.8134 ± 0.0141 (n=3) | 0.8173 ± 0.0128 (n=10) |
| Random Search | 0.8140 ± 0.0099 (n=3) | 0.8096 ± 0.0050 (n=3) | 0.8127 ± 0.0065 (n=10) |
| Bayesian Opt (TPE) | 0.8169 ± 0.0062 (n=3) | 0.8226 ± 0.0064 (n=3) | 0.8242 ± 0.0027 (n=10) |
| CMA-ES | 0.8091 ± 0.0121 (n=3) | 0.8185 ± 0.0026 (n=3) | 0.8252 ± 0.0039 (n=10) |
| Extrinsic Only | 0.8060 ± 0.0297 (n=3) | 0.7825 ± 0.0532 (n=3) | 0.8144 ± 0.0135 (n=10) |
| Uniform | 0.4595 ± 0.2162 (n=3) | 0.5780 ± 0.0526 (n=3) | 0.5585 ± 0.0558 (n=10) |
| Hand-tuned | 0.6077 ± 0.0988 (n=3) | 0.6708 ± 0.1442 (n=3) | 0.6001 ± 0.0850 (n=10) |

## GA's rank trajectory

- sanity (budget=24): GA 0.8279 ± 0.0041
- mid (budget=48): GA 0.8134 ± 0.0141
- full (budget=96): GA 0.8173 ± 0.0128 (n=10)

## Full-scale ranking

| Rank | Method | Mean | Std | 95% CI | n |
|-----:|--------|-----:|----:|-------|--:|
| 1 | CMA-ES | 0.8252 | 0.0039 | [0.8230, 0.8276] | 10 |
| 2 | Bayesian Opt (TPE) | 0.8242 | 0.0027 | [0.8226, 0.8258] | 10 |
| 3 | GA | 0.8173 | 0.0128 | [0.8090, 0.8238] | 10 |
| 4 | Extrinsic Only | 0.8144 | 0.0135 | [0.8063, 0.8222] | 10 |
| 5 | Random Search | 0.8127 | 0.0065 | [0.8090, 0.8165] | 10 |
| 6 | Hand-tuned | 0.6001 | 0.0850 | [0.5498, 0.6487] | 10 |
| 7 | Uniform | 0.5585 | 0.0558 | [0.5269, 0.5926] | 10 |

**Winner at full scale: CMA-ES**

## Pairwise significance (Holm-Bonferroni corrected)

| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |
|---|---|----------------:|----------:|------:|-------:|
| GA | Uniform | +0.2587 | +6.118 | 5.933e-08 | 1.246e-06 |
| Extrinsic Only | Uniform | +0.2559 | +6.033 | 6.019e-08 | 1.246e-06 |
| CMA-ES | Uniform | +0.2667 | +6.455 | 9.747e-08 | 1.852e-06 |
| Bayesian Opt (TPE) | Uniform | +0.2657 | +6.437 | 1.053e-07 | 1.896e-06 |
| Random Search | Uniform | +0.2542 | +6.127 | 1.292e-07 | 2.197e-06 |
| Bayesian Opt (TPE) | Hand-tuned | +0.2241 | +3.568 | 1.579e-05 | 0.0002412 |
| CMA-ES | Hand-tuned | +0.2252 | +3.583 | 1.508e-05 | 0.0002412 |
| GA | Hand-tuned | +0.2172 | +3.421 | 1.724e-05 | 0.0002413 |
| Extrinsic Only | Hand-tuned | +0.2143 | +3.372 | 1.888e-05 | 0.0002454 |
| Random Search | Hand-tuned | +0.2127 | +3.378 | 2.321e-05 | 0.0002785 |
| Random Search | CMA-ES | -0.0125 | -2.241 | 0.0001054 | 0.00116 |
| Random Search | Bayesian Opt (TPE) | -0.0114 | -2.213 | 0.000228 | 0.00228 |
| CMA-ES | Extrinsic Only | +0.0108 | +1.039 | 0.0346 | 0.3114 |
| Bayesian Opt (TPE) | Extrinsic Only | +0.0098 | +0.959 | 0.04987 | 0.399 |
| GA | CMA-ES | -0.0080 | -0.805 | 0.08776 | 0.6143 |
| GA | Bayesian Opt (TPE) | -0.0069 | -0.716 | 0.1262 | 0.7572 |
| GA | Random Search | +0.0045 | +0.427 | 0.337 | 1 |
| GA | Extrinsic Only | +0.0028 | +0.207 | 0.6347 | 1 |
| Random Search | Extrinsic Only | -0.0017 | -0.151 | 0.7304 | 1 |
| Bayesian Opt (TPE) | CMA-ES | -0.0010 | -0.296 | 0.5 | 1 |
| Uniform | Hand-tuned | -0.0416 | -0.553 | 0.2153 | 1 |
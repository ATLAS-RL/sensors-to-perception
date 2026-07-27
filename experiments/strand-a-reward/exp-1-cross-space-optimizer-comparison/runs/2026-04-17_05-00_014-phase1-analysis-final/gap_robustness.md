## Winner's-curse gap (pair-averaged over offsets +10k and +20k where available)

| Method | n | n_both | Mean gap | Std gap | Mean |Δ_ab| | p(gap≠0) |
|--------|--:|-------:|---------:|--------:|-------------:|---------:|
| GA | 10 | 10 | +0.0959 | 0.0774 | 0.0746 | 0.003521 |
| Bayesian Opt (TPE) | 10 | 10 | +0.0566 | 0.0235 | 0.0588 | 3.291e-05 |
| Random Search | 10 | 10 | +0.0515 | 0.0464 | 0.0499 | 0.006592 |
| CMA-ES | 10 | 10 | +0.0402 | 0.0266 | 0.0270 | 0.001 |
| Extrinsic Only | 10 | 10 | +0.0023 | 0.0166 | 0.0160 | 0.6754 |
| Hand-tuned | 10 | 10 | -0.0209 | 0.0859 | 0.1045 | 0.4617 |
| Uniform | 10 | 10 | -0.0271 | 0.1037 | 0.0760 | 0.4302 |

### Pairwise gap-by-method (Welch + Holm-Bonferroni across 21 pairs)

| A | B | Δmean-gap | Hedges' g | raw p | Holm p |
|---|---|----------:|----------:|------:|-------:|
| Bayesian Opt (TPE) | Extrinsic Only | +0.0543 | +2.558 | 1.87e-05 | 0.0003926 |
| CMA-ES | Extrinsic Only | +0.0380 | +1.640 | 0.00163 | 0.0326 |
| GA | Extrinsic Only | +0.0936 | +1.602 | 0.003963 | 0.0753 |
| GA | Hand-tuned | +0.1168 | +1.368 | 0.005094 | 0.09169 |
| GA | Uniform | +0.1230 | +1.287 | 0.00812 | 0.138 |
| Random Search | Extrinsic Only | +0.0492 | +1.354 | 0.008803 | 0.1409 |
| Bayesian Opt (TPE) | Hand-tuned | +0.0775 | +1.178 | 0.01989 | 0.2984 |
| Random Search | Hand-tuned | +0.0724 | +1.004 | 0.03454 | 0.4518 |
| Bayesian Opt (TPE) | Uniform | +0.0837 | +1.066 | 0.03227 | 0.4518 |
| Random Search | Uniform | +0.0786 | +0.937 | 0.04847 | 0.5816 |
| GA | CMA-ES | +0.0556 | +0.921 | 0.05439 | 0.5983 |
| CMA-ES | Hand-tuned | +0.0611 | +0.920 | 0.05546 | 0.5983 |
| CMA-ES | Uniform | +0.0673 | +0.851 | 0.07439 | 0.6695 |
| GA | Random Search | +0.0444 | +0.666 | 0.141 | 1 |
| GA | Bayesian Opt (TPE) | +0.0393 | +0.658 | 0.1538 | 1 |
| Random Search | Bayesian Opt (TPE) | -0.0051 | -0.133 | 0.7611 | 1 |
| Random Search | CMA-ES | +0.0113 | +0.286 | 0.5156 | 1 |
| Bayesian Opt (TPE) | CMA-ES | +0.0164 | +0.624 | 0.1624 | 1 |
| Extrinsic Only | Uniform | +0.0294 | +0.379 | 0.3986 | 1 |
| Extrinsic Only | Hand-tuned | +0.0232 | +0.358 | 0.4229 | 1 |
| Uniform | Hand-tuned | -0.0062 | -0.062 | 0.8859 | 1 |
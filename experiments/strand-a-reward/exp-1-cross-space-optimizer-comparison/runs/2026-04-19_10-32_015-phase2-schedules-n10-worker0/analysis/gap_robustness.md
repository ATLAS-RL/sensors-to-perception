## Winner's-curse gap (pair-averaged over offsets +10k and +20k where available)

| Method | n | n_both | Mean gap | Std gap | Mean |Δ_ab| | p(gap≠0) |
|--------|--:|-------:|---------:|--------:|-------------:|---------:|
| GA | 10 | 10 | +0.0481 | 0.0432 | 0.0402 | 0.006556 |
| Bayesian Opt (TPE) | 10 | 10 | +0.0319 | 0.0249 | 0.0225 | 0.002915 |
| CMA-ES | 10 | 10 | +0.0288 | 0.0226 | 0.0322 | 0.00295 |
| Random Search | 10 | 10 | +0.0270 | 0.0189 | 0.0341 | 0.001452 |
| Hand-tuned | 10 | 10 | +0.0261 | 0.0548 | 0.0780 | 0.1669 |
| Uniform | 10 | 10 | -0.0001 | 0.0254 | 0.0122 | 0.9951 |
| Extrinsic Only | 10 | 10 | -0.0074 | 0.0255 | 0.0190 | 0.386 |

### Pairwise gap-by-method (Welch + Holm-Bonferroni across 21 pairs)

| A | B | Δmean-gap | Hedges' g | raw p | Holm p |
|---|---|----------:|----------:|------:|-------:|
| Bayesian Opt (TPE) | Extrinsic Only | +0.0392 | +1.489 | 0.002699 | 0.05668 |
| GA | Extrinsic Only | +0.0554 | +1.495 | 0.003405 | 0.06686 |
| Random Search | Extrinsic Only | +0.0344 | +1.466 | 0.003343 | 0.06686 |
| CMA-ES | Extrinsic Only | +0.0362 | +1.437 | 0.003582 | 0.06686 |
| GA | Uniform | +0.0481 | +1.300 | 0.008588 | 0.146 |
| Bayesian Opt (TPE) | Uniform | +0.0319 | +1.215 | 0.01092 | 0.1747 |
| Random Search | Uniform | +0.0271 | +1.159 | 0.01517 | 0.2276 |
| CMA-ES | Uniform | +0.0289 | +1.151 | 0.01518 | 0.2276 |
| GA | Random Search | +0.0210 | +0.603 | 0.1836 | 1 |
| GA | Bayesian Opt (TPE) | +0.0162 | +0.440 | 0.3216 | 1 |
| GA | CMA-ES | +0.0193 | +0.535 | 0.233 | 1 |
| GA | Hand-tuned | +0.0220 | +0.427 | 0.3324 | 1 |
| Random Search | Bayesian Opt (TPE) | -0.0048 | -0.209 | 0.6323 | 1 |
| Random Search | CMA-ES | -0.0018 | -0.081 | 0.8517 | 1 |
| Random Search | Hand-tuned | +0.0010 | +0.023 | 0.9578 | 1 |
| Bayesian Opt (TPE) | CMA-ES | +0.0031 | +0.123 | 0.7772 | 1 |
| Bayesian Opt (TPE) | Hand-tuned | +0.0058 | +0.131 | 0.765 | 1 |
| CMA-ES | Hand-tuned | +0.0028 | +0.063 | 0.8854 | 1 |
| Extrinsic Only | Uniform | -0.0073 | -0.275 | 0.5291 | 1 |
| Extrinsic Only | Hand-tuned | -0.0334 | -0.749 | 0.1045 | 1 |
| Uniform | Hand-tuned | -0.0261 | -0.586 | 0.1953 | 1 |
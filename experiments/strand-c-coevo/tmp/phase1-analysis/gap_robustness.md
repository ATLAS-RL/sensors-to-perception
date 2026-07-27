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
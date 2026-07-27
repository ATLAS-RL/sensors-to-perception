# Cross-space ranking comparison

## Phase 1 (reward-weight, 5-D)

| Rank | Method | Raw mean | Reeval mean | Gap |
|-----:|--------|---------:|------------:|----:|
| 1 | Extrinsic Only | 0.8144 | 0.8121 | +0.0023 |
| 2 | CMA-ES | 0.8252 | 0.7850 | +0.0402 |
| 3 | Bayesian Opt | 0.8242 | 0.7676 | +0.0566 |
| 4 | Random Search | 0.8127 | 0.7612 | +0.0515 |
| 5 | GA | 0.8173 | 0.7214 | +0.0959 |
| 6 | Hand-tuned | 0.6001 | 0.6210 | -0.0209 |
| 7 | Uniform | 0.5585 | 0.5856 | -0.0271 |

## Phase 2 (sensory-schedule, 13-D)

| Rank | Method | Raw mean | Reeval mean | Gap |
|-----:|--------|---------:|------------:|----:|
| 1 | Uniform | 0.8116 | 0.8116 | -0.0001 |
| 2 | Extrinsic Only | 0.8023 | 0.8097 | -0.0074 |
| 3 | Random Search | 0.8298 | 0.8027 | +0.0270 |
| 4 | CMA-ES | 0.8297 | 0.8009 | +0.0288 |
| 5 | Bayesian Opt | 0.8289 | 0.7971 | +0.0319 |
| 6 | GA | 0.8305 | 0.7824 | +0.0481 |
| 7 | Hand-tuned | 0.8031 | 0.7770 | +0.0261 |

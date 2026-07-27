# Noise-floor diagnostic

## Per-config (same `x`, 10 fresh seeds)

| Config | n | mean | std | min | max |
|--------|--:|-----:|----:|----:|----:|
| extrinsic_only | 10 | 0.8177 | 0.0082 | 0.7970 | 0.8243 |
| top1_bo_s2026 | 10 | 0.8134 | 0.0025 | 0.8101 | 0.8183 |

**Pooled eval-noise std** (over the two configs, 20 evals at fresh seeds): `0.0060`

## Phase-2 reference

- mean(extrinsic Phase-1 fitness, n=10) = 0.8072
- mean(BO post-reeval, n=20) = 0.7951
- Phase-2 gap = +0.0121

## Diagnostic

- Phase-2 gap / pooled_eval_std = 2.00

**Phase-2 gap is between 1× and 2× the eval-noise floor — claim must be hedged.**

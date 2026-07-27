# Ranking-stability bootstrap (post-reeval means)

Bootstrap: resample each method's seeds with replacement, compute mean, rank methods. 10,000 iterations.

## Observed post-reeval means

| Method | Mean |
|--------|-----:|
| extrinsic_only | 0.8072 |
| bayesian_opt | 0.7951 |
| ga | 0.7654 |
| random_search | 0.7544 |
| cma_es | 0.7446 |

## P(method = rank k)

Rank 1 = highest mean. Columns sum to 1 over bootstrap iterations.

| Method | rank 1 | rank 2 | rank 3 | rank 4 | rank 5 |
|--------|-------:|-------:|-------:|-------:|-------:|
| extrinsic_only | 0.865 | 0.130 | 0.005 | 0.000 | 0.000 |
| bayesian_opt | 0.129 | 0.790 | 0.073 | 0.007 | 0.000 |
| ga | 0.002 | 0.026 | 0.498 | 0.347 | 0.128 |
| random_search | 0.001 | 0.022 | 0.231 | 0.407 | 0.340 |
| cma_es | 0.004 | 0.031 | 0.193 | 0.239 | 0.532 |

## Headline

- P(Extrinsic Only = rank 1) = **0.865**
- P(Extrinsic Only ∈ top 2) = 0.995

**Reading:** a P(Extrinsic=rank 1) near 1.0 supports the paper's headline. A value near 0.5 or below means the observed ranking is bootstrap-fragile.

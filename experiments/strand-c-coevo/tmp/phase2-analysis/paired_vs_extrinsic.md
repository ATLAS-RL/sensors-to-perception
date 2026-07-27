# Paired comparisons: Extrinsic Only vs. each black-box (post-reeval)

Paired statistic: seed-matched difference `Extrinsic(seed) − Method(seed)`, where Method's post-reeval value is the mean over offsets +10000, +20000.

| Method | n | Extrinsic mean | Method mean | Mean diff | 95% CI | Paired p | CI excludes 0 |
|--------|--:|---------------:|------------:|----------:|--------|---------:|:-------------:|
| bayesian_opt | 10 | 0.8072 | 0.7951 | +0.0121 | [-0.0126, +0.0380] | 0.625 | no |
| ga | 10 | 0.8072 | 0.7654 | +0.0418 | [+0.0175, +0.0668] | 0.01367 | YES |
| random_search | 10 | 0.8072 | 0.7544 | +0.0528 | [+0.0119, +0.0976] | 0.06445 | YES |
| cma_es | 10 | 0.8072 | 0.7446 | +0.0626 | [+0.0118, +0.1223] | 0.06445 | YES |

**Reading:** a positive Mean diff means extrinsic beats the method on average per seed.
A 95% CI that excludes 0 AND paired p < 0.05 supports the claim that extrinsic is truly better on this post-reeval axis.

# H3 interaction null — power analysis

n_obs = 3200 (4×4 binning, 16 cells)
residual std = 0.1470
observed η²_interaction = 0.00204, permutation p = 0.627

Monte-Carlo setup: plant a checkerboard interaction with the target η²; run 50 simulated datasets per target and the same permutation p-test with α = 0.05. Power = fraction of sims that reject the null.

| Target η²_int | Realised η² (mean ± std) | Rejections | Power |
|--------------:|:------------------------|-----------:|------:|
| 0.001 | 0.0041 ± 0.0019 | 11/50 | 0.220 |
| 0.002 | 0.0051 ± 0.0018 | 17/50 | 0.340 |
| 0.003 | 0.0054 ± 0.0022 | 20/50 | 0.400 |
| 0.005 | 0.0082 ± 0.0025 | 42/50 | 0.840 |
| 0.010 | 0.0132 ± 0.0039 | 49/50 | 0.980 |
| 0.020 | 0.0229 ± 0.0052 | 50/50 | 1.000 |
| 0.050 | 0.0529 ± 0.0078 | 50/50 | 1.000 |

**Minimum detectable effect at 80% power:** η² ≤ 0.0048
**Observed η²_interaction:** 0.00204

## Interpretation

Observed interaction = 0.00204. At planted interaction η² = 0.004818181818181819 the design detects the effect ≥ 80 % of the time. The observed effect sits well below the detection threshold, so the H3 null is **informative** rather than underpowered: no reward × sensory interaction of practical size (≥ 0.5 % of fitness variance) exists in this dataset.

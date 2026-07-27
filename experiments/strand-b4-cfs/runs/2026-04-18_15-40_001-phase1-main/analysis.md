# Phase 1 analysis

## Per-condition success rate (mean, 95% bootstrap CI)

| Condition | n | mean | CI low | CI high |
|---|---:|---:|---:|---:|
| cfs_net | 30 | 0.9633 | 0.9489 | 0.9767 |
| cfs_input | 30 | 0.9567 | 0.9400 | 0.9722 |
| pixel_baseline | 30 | 0.9500 | 0.9333 | 0.9644 |
| cfs_coupled | 30 | 0.9244 | 0.9044 | 0.9444 |
| blur_baseline | 30 | 0.9100 | 0.8778 | 0.9389 |
| cbs_baseline | 30 | 0.8567 | 0.8256 | 0.8856 |

## Pairwise vs pixel_baseline (Hedges' g + Welch-t + Holm-p)

| Condition | n_a | mean_a | g vs baseline | Welch t | p | p_holm |
|---|---:|---:|---:|---:|---:|---:|
| cbs_baseline | 30 | 0.8567 | -1.359 | -5.333 | 0.0000 | 0.0000 |
| cfs_coupled | 30 | 0.9244 | -0.492 | -1.929 | 0.0588 | 0.1765 |
| blur_baseline | 30 | 0.9100 | -0.571 | -2.239 | 0.0303 | 0.1211 |
| cfs_net | 30 | 0.9633 | +0.307 | +1.203 | 0.2340 | 0.4679 |
| cfs_input | 30 | 0.9567 | +0.145 | +0.568 | 0.5721 | 0.5721 |

## Floor-lifting: per-seed $r(\text{pixel_baseline}, \Delta)$

| Condition | n | r | p | Δ mean | Δ lower half | Δ upper half |
|---|---:|---:|---:|---:|---:|---:|
| cbs_baseline | 30 | -0.131 | 0.4901 | -0.0933 | -0.0841 | -0.1238 |
| cfs_coupled | 30 | -0.499 | 0.0050 | -0.0256 | -0.0101 | -0.0762 |
| blur_baseline | 30 | -0.097 | 0.6100 | -0.0400 | -0.0348 | -0.0571 |
| cfs_net | 30 | -0.704 | 0.0000 | +0.0133 | +0.0246 | -0.0238 |
| cfs_input | 30 | -0.660 | 0.0001 | +0.0067 | +0.0217 | -0.0429 |

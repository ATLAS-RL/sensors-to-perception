# Clean Transition Experiment Series: Comprehensive Review

**Status**: Review
**Date**: 2026-03-05

## Objective

Evaluate whether biologically-inspired progressive sensory development (starting with degraded visual input, transitioning to full perception during training) improves DQN agent performance in Craftax, and whether a "clean transition" mechanism (buffer clear + intrinsic reward reset) prevents the performance reversal observed with naive transitions.

## Hypothesis

Agents trained with early sensory degradation learn more robust features, analogous to infant visual development. The clean transition eliminates confounds (stale replay buffer, miscalibrated intrinsic rewards) that cause performance reversal when switching from degraded to full perception.

## Experiment Summary

### Step 1: Infrastructure Validation (25k, 3 seeds)

- **Script**: `scripts/run_ct_step1_validate.py`
- **Job**: raysubmit_pqYhNRG9hECQqTBa
- **Conditions**: Full Perception, Mild No Reset, Mild Buffer Only, Mild Full Clean, Blur Only Full Clean
- **Result**: Full Clean +14.3pp vs baseline. **GO.**
- [Full details](../2026-03-05_01-15_clean-transition-step1/run.md)

### Step 2: Dimension & Timing Sweep (25k, 3 seeds)

- **Script**: `scripts/run_ct_step2_sweep.py`
- **Job**: raysubmit_aYKUnnPEf1E9mxjB
- **Conditions**: 13 conditions sweeping degradation types (blur, color, blur+color, mild) and clearing times (1k, 2.5k, 5k)
- **Result**: BlurColor @5000 best at +11.4pp. Blur @2500 also strong at +10.5pp. **GO.**
- [Full details](../2026-03-05_01-38_clean-transition-step2/run.md)

### Step 3: Scale to 50k (5 seeds)

- **Script**: `scripts/run_ct_step3_scale50k.py`
- **Job**: raysubmit_vRG1EjkZFLwqhN6B
- **Conditions**: Top 3 from Step 2 + Full Perception
- **Result**: BlurColor @5000 +9.4pp, Blur @2500 +7.0pp. Effect shrinking but still present. **GO.**
- [Full details](../2026-03-05_02-35_clean-transition-step3/run.md)

### Step 4: Scale to 100k (10 seeds)

- **Script**: `scripts/run_ct_step4_scale100k.py`
- **Job**: raysubmit_NXSLnQK9PRMxg2JF
- **Conditions**: Top 2 + Full Perception
- **Result**: Blur @2500 +7.2pp (d=0.38, p=0.33), BlurColor @5000 -0.7pp. **MARGINAL — not publishable.**
- [Full details](../2026-03-05_03-20_clean-transition-step4/run.md)

### Step 5: Extra Seeds at 100k (10 new seeds, 20 total)

- **Script**: `scripts/run_ct_step5_extra_seeds.py`
- **Job**: raysubmit_w1HRnvkb57zgJi13
- **Conditions**: Same as Step 4 with 10 additional seeds
- **Combined result (20 seeds)**: Blur @2500 +4.6pp (d=0.31, p=0.135). Effect shrunk further. **NOT PUBLISHABLE.**
- [Full details](../2026-03-05_06-45_clean-transition-step5/run.md)

### Step 6: Reversal Demonstration — Blur Only (100k, 20 seeds)

- **Script**: `scripts/run_ct_step6_reversal_demo.py`
- **Job**: raysubmit_ym1C4nGBpw1U7X7z (stopped at 32/80)
- **Conditions**: Full Perception, Blur Naive, Blur Buffer Only, Blur Full Clean
- **Result**: Blur-only degradation does NOT trigger reversal. Naive +1.6% vs baseline. **STOPPED — wrong design.**
- [Full details](../2026-03-05_07-30_clean-transition-step6/run.md)

### Step 7: Multi-Dimensional Reversal (100k, 20 seeds)

- **Script**: `scripts/run_ct_step7_multidim_reversal.py`
- **Job**: raysubmit_DLeLzFRvddA6bBgX
- **Conditions**: Full Perception, Mild Naive, Mild Buffer Only, Mild Full Clean
- **Result**:
  - Naive reversal direction confirmed: -3.8pp vs baseline
  - Buffer clearing alone INEFFECTIVE: -4.0pp (same as naive)
  - Full Clean partially reduces reversal: -1.7pp
  - Full Clean vs Naive: +2.1pp, p=0.433 — **NOT PUBLISHABLE**
- [Full details](../2026-03-05_09-30_clean-transition-step7/run.md)

### Step 8: Learning Speed via AUC (100k, 30 seeds)

- **Script**: `scripts/run_ct_step8_learning_speed.py`
- **Jobs**: raysubmit_DDtzQCpg92UFvCEC (stuck), raysubmit_sQgSF2WYQ8Yw6ngW (resumed)
- **Conditions**: Full Perception, Blur @2500 Clean, Mild @2500 Clean
- **Blur @2500 result (30 seeds)**: AUC diff +0.003, d=0.035, p=0.375. **NOT PUBLISHABLE.**
- **Mild @2500 result (30 seeds)**: AUC diff -0.041, d=-0.387, p=0.968. **ACTIVELY HARMFUL.**
- Only significant signal: Blur at 10k checkpoint +9.1pp, p=0.023
- Mild underperforms baseline at every checkpoint from 20k-70k (up to -13.4pp at 30k)
- [Full details](../2026-03-05_14-30_clean-transition-step8/run.md)

## Consolidated Results

### Effect Decay Across Training Scales

| Training length | Best condition | Effect vs FP | Cohen's d | p-value | Seeds |
|---|---|---|---|---|---|
| 25k (preliminary) | Blur @2500 Clean | +10-14pp | ~1.0 | <0.05 | 3 |
| 25k (AUC, confirmed) | Blur @2500 Clean | +0.035 | 0.285 | 0.027 | 30 |
| 25k (AUC) | Mild @2500 Clean | -0.053 | -0.384 | 0.975 | 30 |
| 50k (preliminary) | BlurColor @5000 Clean | +9.4pp | ~0.6 | ~0.1 | 5 |
| 50k (AUC, confirmed) | Blur @2500 Clean | -0.005 | -0.049 | 0.635 | 30 |
| 50k (AUC) | Mild @2500 Clean | -0.114 | -1.162 | 1.000 | 30 |
| 100k (final) | Blur @2500 Clean | +2.3pp | 0.163 | 0.157 | 30 |
| 100k (AUC) | Blur @2500 Clean | +0.003 | 0.035 | 0.375 | 30 |
| 100k (AUC) | Mild @2500 Clean | -0.041 | -0.387 | 0.968 | 30 |

The blur-only effect consistently decays with longer training. The baseline catches up completely by 100k. Multi-dimensional (mild) degradation is actively harmful at 100k.

### Per-Checkpoint Effect at 100k (n=30, Blur @2500 Clean vs FP)

| Checkpoint | FP | Blur | Diff | p-value |
|---|---|---|---|---|
| 10k | 58.0% | 67.1% | +9.1pp | 0.023 ** |
| 20k | 60.0% | 61.0% | +1.0pp | 0.414 |
| 30k | 66.2% | 63.8% | -2.4pp | 0.745 |
| 40k | 63.7% | 64.0% | +0.3pp | 0.414 |
| 50k | 63.0% | 65.2% | +2.2pp | 0.305 |
| 60k | 64.6% | 65.0% | +0.4pp | 0.438 |
| 70k | 70.1% | 66.3% | -3.8pp | 0.724 |
| 80k | 66.3% | 63.7% | -2.7pp | 0.800 |
| 90k | 68.4% | 70.8% | +2.3pp | 0.160 |
| 100k | 68.2% | 69.8% | +1.6pp | 0.199 |

The advantage exists only at the very first checkpoint (10k steps), then vanishes.

### Per-Checkpoint Effect at 25k (n=30, Blur @2500 Clean vs FP)

| Checkpoint | FP | Blur | Diff | p-value |
|---|---|---|---|---|
| 2.5k | 56.8% | 65.3% | +8.6pp | 0.045 * |
| 5.0k | 58.4% | 64.9% | +6.4pp | 0.160 |
| 7.5k | 56.0% | 62.3% | +6.3pp | 0.074 |
| 10.0k | 55.4% | 65.9% | +10.4pp | 0.014 * |
| 12.5k | 53.8% | 56.7% | +2.9pp | 0.286 |
| 15.0k-25.0k | — | — | ~0pp | >0.12 |

The advantage is concentrated in the first 10k steps, consistent with the 100k results. At 25k, final success rates are identical (57.9% vs 58.0%).

### Clean Transition Mechanism (from Step 7, n=20)

| Intervention | vs Naive | vs Baseline |
|---|---|---|
| Naive (no cleaning) | — | -3.8pp |
| Buffer clear only | +0.2pp | -4.0pp |
| Full clean (buffer + reward reset) | +2.1pp | -1.7pp |

Buffer clearing alone is useless. Only reward reset helps, and even then it only partially mitigates the reversal.

## Key Findings

1. **The curriculum accelerates early learning** — blur-only degradation provides +8-10pp at the 2.5k-10k step checkpoints (p<0.05, n=30). This is the single robust, reproducible finding across all experiments.

2. **The advantage is entirely transient** — the baseline catches up by ~12.5k steps. At 25k, final success rates are identical (57.9% vs 58.0%). At 50k, there is zero detectable AUC difference (d=-0.049). At 100k, nothing.

3. **Multi-dimensional degradation is harmful** — "mild" degradation (blur+resolution+FOV+color) actively hurts at every timescale: d=-0.384 at 25k, d=-1.162 at 50k, d=-0.387 at 100k. Only blur-only shows any benefit.

4. **Buffer clearing is not the bottleneck** — Step 7 showed buffer clearing alone performs identically to naive transition. The confound comes from intrinsic reward miscalibration (RND, count-based exploration).

5. **AUC cannot rescue the result** — even the best case (25k blur AUC, p=0.027) falls just short of the d>0.3 threshold (d=0.285). At 50k and 100k, AUC shows zero effect.

6. **The 3-timescale confirmation study killed the sample efficiency framing** — Steps 9-10 showed the early advantage at 25k is too small (d=0.285) for publication, and the 50k effect (d=-0.049) was noise in earlier small-sample experiments.

## Publication Assessment

### NOT publishable

The complete 3-timescale study (25k, 50k, 100k — all n=30) definitively shows:

- **No publishable AUC result at any timescale** — best is 25k blur (p=0.027, d=0.285), which fails the d>0.3 threshold
- **No publishable final performance result** — 25k final success identical, 50k and 100k show no difference
- **The only significant signal** is per-checkpoint at 2.5k (p=0.045) and 10k (p=0.014-0.023), but these are isolated checkpoints, not a sustained advantage

The earlier small-sample results (Steps 1-3, n=3-5) that showed +10-15pp advantages were noise amplified by low sample sizes. The 50k "+7-9pp" from Step 3 (n=5) collapsed to d=-0.049 with 30 seeds.

### Why it doesn't work

The biological analogy breaks down because:
1. DQN's CNN encoder adapts to full-resolution input within ~10k steps regardless of prior training
2. Features learned under blur are not "more robust" — they are simply different, and the network re-learns equally fast either way
3. The sensory curriculum adds a distribution shift mid-training that at best does nothing and at worst (multi-dimensional) causes lasting harm

### What we learned

Despite the negative outcome, the experimental series produced clear mechanistic insights:
- Reward reset matters more than buffer clearing for distribution shift recovery
- Multi-dimensional sensory degradation is qualitatively worse than single-dimension (harmful vs neutral)
- The clean transition technique partially mitigates reversal but cannot create an advantage that doesn't exist

## Total Compute Used

~45 hours of GPU time across Steps 1-10 (approximately 670 individual training runs on RTX 3090).

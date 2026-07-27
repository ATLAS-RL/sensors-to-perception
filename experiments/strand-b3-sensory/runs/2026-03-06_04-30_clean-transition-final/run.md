# Clean Transition Experiment Series: Final Consolidated Results

| Field   | Value |
|---------|-------|
| Date    | 2026-03-05 to 2026-03-06 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Test whether biologically-inspired progressive sensory development (starting with degraded visual input, transitioning to full perception during training) improves DQN agent performance in Craftax. A "clean transition" mechanism (replay buffer clear + intrinsic reward reset at the sensory clearing point) was designed to prevent confounds from stale observations and miscalibrated exploration modules.

The experiment ran through 10 incremental steps, starting with infrastructure validation (3 seeds, 25k steps) and scaling to publication-quality statistical power (30 seeds, 25k-100k steps).

## What Changed

Code additions for the clean transition mechanism:
- `src/rewards/intrinsic.py`: Added `reset_full()` to all intrinsic reward classes (RND, count-based, skill, death, entropy) and `IntrinsicRewardManager.reset_all_full()`
- `src/rewards/composite.py`: Added `reset_full()` to `CompositeReward`
- `src/training/trainer.py`: Added `reset_rewards_at_step` parameter to `train_single_run()`
- `src/training/ray_runner.py`: Pass-through for `reset_rewards_at_step`
- `src/sensory/conditions.py`: Added `blur_only_absolute()`, `color_only_absolute()`, `blur_color_absolute()` condition helpers

## Experiment Steps

### Step 1: Infrastructure Validation (25k, 3 seeds)

- **Script**: `scripts/run_ct_step1_validate.py`
- **Job**: raysubmit_N9mmqi7YfC1MGbC2
- **Conditions**: Full Perception, Mild No Reset, Mild Buffer Only, Mild Full Clean, Blur Only Full Clean
- **Result**: Buffer Only +14.3pp vs baseline. GO.
- [Details](../2026-03-05_01-15_clean-transition-step1/run.md)

### Step 2: Dimension & Timing Sweep (25k, 3 seeds)

- **Script**: `scripts/run_ct_step2_sweep.py`
- **Job**: raysubmit_a2VHAPyAkZCgJVCt
- **Conditions**: 13 conditions sweeping degradation types (blur, color, blur+color, mild) and clearing times (1k, 2.5k, 5k)
- **Result**: BlurColor @5000 best at +11.4pp. Blur @2500 +10.4pp. GO.
- [Details](../2026-03-05_01-38_clean-transition-step2/run.md)

### Step 3: Scale to 50k (5 seeds)

- **Script**: `scripts/run_ct_step3_scale50k.py`
- **Job**: raysubmit_KuLFfyvKrvYYpyaw
- **Conditions**: Top 3 from Step 2 + Full Perception
- **Result**: BlurColor @5000 +9.4pp, Blur @2500 +7.0pp. GO.
- [Details](../2026-03-05_02-35_clean-transition-step3/run.md)

### Step 4: Scale to 100k (10 seeds)

- **Script**: `scripts/run_ct_step4_scale100k.py`
- **Job**: raysubmit_dvcBHCDB8yz43ijG
- **Conditions**: Top 2 + Full Perception
- **Result**: Blur @2500 +7.2pp (d=0.38, p=0.33). MARGINAL.
- [Details](../2026-03-05_03-20_clean-transition-step4/run.md)

### Step 5: Extra Seeds at 100k (20 total seeds)

- **Script**: `scripts/run_ct_step5_extra_seeds.py`
- **Job**: raysubmit_w1HRnvkb57zgJi13
- **Conditions**: Same as Step 4 with 10 additional seeds
- **Combined (20 seeds)**: Blur @2500 +4.6pp (d=0.31, p=0.135). NOT PUBLISHABLE.
- [Details](../2026-03-05_06-45_clean-transition-step5/run.md)

### Step 6: Reversal Demo — Blur Only (stopped)

- **Script**: `scripts/run_ct_step6_reversal_demo.py`
- **Job**: raysubmit_ym1C4nGBpw1U7X7z (stopped at 32/80)
- **Conditions**: Full Perception, Blur Naive, Blur Buffer Only, Blur Full Clean
- **Result**: Blur-only does NOT trigger reversal. Naive +1.6% vs baseline. WRONG DESIGN — stopped.
- [Details](../2026-03-05_07-30_clean-transition-step6/run.md)

### Step 7: Multi-Dimensional Reversal (100k, 20 seeds)

- **Script**: `scripts/run_ct_step7_multidim_reversal.py`
- **Job**: raysubmit_DLeLzFRvddA6bBgX
- **Conditions**: Full Perception, Mild Naive, Mild Buffer Only, Mild Full Clean
- **Result**: Naive reversal confirmed (-3.8pp). Buffer clearing alone ineffective (-4.0pp). Full Clean partially reduces reversal (-1.7pp). Full Clean vs Naive: +2.1pp, p=0.433. NOT PUBLISHABLE.
- [Details](../2026-03-05_09-30_clean-transition-step7/run.md)

### Step 8: 100k Confirmation (30 seeds)

- **Script**: `scripts/run_ct_step8_learning_speed.py`
- **Jobs**: raysubmit_DDtzQCpg92UFvCEC (stuck, stopped), raysubmit_sQgSF2WYQ8Yw6ngW (resumed, completed)
- **Conditions**: Full Perception, Blur @2500 Clean, Mild @2500 Clean (30 seeds each)
- **Checkpoint interval**: 10,000 (10 checkpoints)
- **Raw results**: `tmp/ct_step8_learning_speed/`
- [Details](../2026-03-05_14-30_clean-transition-step8/run.md)

### Step 9: 25k Confirmation (30 seeds)

- **Script**: `scripts/run_ct_step9_25k_confirmation.py`
- **Job**: raysubmit_8rCJ3GDx9ebRfHqU
- **Conditions**: Full Perception, Blur @2500 Clean, Mild @2500 Clean (30 seeds each)
- **Checkpoint interval**: 2,500 (10 checkpoints)
- **Raw results**: `tmp/ct_step9_25k_confirmation/`
- [Details](../2026-03-05_19-15_clean-transition-step9/run.md)

### Step 10: 50k Confirmation (30 seeds)

- **Script**: `scripts/run_ct_step10_50k_confirmation.py`
- **Jobs**: raysubmit_QPWutrC4XNZgLvny (stopped), raysubmit_VsFWvNcUiFqMukeL (resumed, completed)
- **Conditions**: Full Perception, Blur @2500 Clean, Mild @2500 Clean (30 seeds each)
- **Checkpoint interval**: 2,500 (20 checkpoints)
- **Raw results**: `tmp/ct_step10_50k_confirmation/`
- [Details](../2026-03-05_19-15_clean-transition-step10/run.md)

## Configuration (Steps 8-10, Final Confirmation)

| Parameter | Step 8 (100k) | Step 9 (25k) | Step 10 (50k) |
|-----------|---------------|--------------|----------------|
| Conditions | 3 | 3 | 3 |
| Seeds | 30 | 30 | 30 |
| Timesteps | 100,000 | 25,000 | 50,000 |
| Checkpoint interval | 10,000 | 2,500 | 2,500 |
| GPUs per task | 0.5 | 0.5 | 0.5 |
| Clearing step | 2,500 | 2,500 | 2,500 |
| Eval episodes | 30 | 30 | 30 |

Seeds (shared across all 3 steps):
```
42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999,
1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 11111, 22222,
100, 200, 300, 400, 500, 600, 700, 800, 900, 1000
```

Conditions:
1. **Full Perception** — `full_perception()`, no buffer/reward clearing
2. **Blur @2500 Clean** — `blur_only_absolute(2500, TOTAL, sigma=1.5)`, `clear_buffer_at_step=2500`, `reset_rewards_at_step=2500`
3. **Mild @2500 Clean** — `absolute_clearing(2500, TOTAL, "mild")`, `clear_buffer_at_step=2500`, `reset_rewards_at_step=2500`

## Results

### Summary Table — Blur @2500 Clean vs Full Perception (n=30)

| Timescale | FP AUC | Blur AUC | AUC Diff | Cohen's d | Wilcoxon p | FP Final | Blur Final | Final Diff | Publishable? |
|---|---|---|---|---|---|---|---|---|---|
| 25k | 0.569 | 0.604 | +0.035 | 0.290 | 0.028 | 56.2% | 57.4% | +1.2pp | NO (d < 0.3) |
| 50k | 0.595 | 0.590 | -0.005 | -0.050 | 0.627 | 62.8% | 63.2% | +0.4pp | NO |
| 100k | 0.651 | 0.654 | +0.003 | 0.036 | 0.375 | 68.2% | 69.8% | +1.6pp | NO |

### Summary Table — Mild @2500 Clean vs Full Perception (n=30)

| Timescale | FP AUC | Mild AUC | AUC Diff | Cohen's d | Wilcoxon p | FP Final | Mild Final | Final Diff | Publishable? |
|---|---|---|---|---|---|---|---|---|---|
| 25k | 0.569 | 0.516 | -0.053 | -0.391 | 0.975 | 56.2% | 53.1% | -3.1pp | NO (harmful) |
| 50k | 0.595 | 0.481 | -0.114 | -1.182 | 1.000 | 62.8% | 54.2% | -8.6pp | NO (harmful) |
| 100k | 0.651 | 0.610 | -0.041 | -0.394 | 0.967 | 68.2% | 70.9% | +2.7pp | NO (harmful AUC) |

### Per-Checkpoint: Blur @2500 Clean vs Full Perception (25k, n=30)

| Checkpoint | FP | Blur | Diff | Cohen's d | Wilcoxon p |
|---|---|---|---|---|---|
| 2,500 | 56.8% | 65.3% | +8.6pp | +0.267 | **0.045** |
| 5,000 | 58.4% | 64.9% | +6.4pp | +0.246 | 0.160 |
| 7,500 | 56.0% | 62.3% | +6.3pp | +0.212 | 0.074 |
| 10,000 | 55.4% | 65.9% | +10.4pp | +0.369 | **0.014** |
| 12,500 | 53.8% | 56.7% | +2.9pp | +0.114 | 0.286 |
| 15,000 | 60.3% | 55.7% | -4.7pp | -0.222 | 0.839 |
| 17,500 | 59.4% | 60.1% | +0.7pp | +0.026 | 0.559 |
| 20,000 | 53.4% | 59.6% | +6.1pp | +0.240 | 0.121 |
| 22,500 | 58.7% | 57.4% | -1.2pp | -0.047 | 0.504 |
| 25,000 | 56.2% | 57.4% | +1.2pp | +0.045 | 0.255 |

### Per-Checkpoint: Blur @2500 Clean vs Full Perception (50k, n=30, selected)

| Checkpoint | FP | Blur | Diff | Wilcoxon p |
|---|---|---|---|---|
| 2,500 | 61.0% | 57.8% | -3.2pp | 0.655 |
| 5,000 | 63.9% | 64.4% | +0.6pp | 0.406 |
| 10,000 | 58.3% | 63.6% | +5.2pp | 0.183 |
| 25,000 | 66.2% | 56.6% | -9.7pp | 0.983 |
| 50,000 | 62.8% | 63.2% | +0.4pp | 0.338 |

No checkpoint reaches significance at 50k.

### Per-Checkpoint: Blur @2500 Clean vs Full Perception (100k, n=30)

| Checkpoint | FP | Blur | Diff | Cohen's d | Wilcoxon p |
|---|---|---|---|---|---|
| 10,000 | 58.0% | 67.1% | +9.1pp | +0.343 | **0.023** |
| 20,000 | 60.0% | 61.0% | +1.0pp | +0.044 | 0.414 |
| 30,000 | 66.2% | 63.8% | -2.4pp | -0.098 | 0.745 |
| 40,000 | 63.7% | 64.0% | +0.3pp | +0.020 | 0.414 |
| 50,000 | 63.0% | 65.2% | +2.2pp | +0.091 | 0.305 |
| 60,000 | 64.6% | 65.0% | +0.4pp | +0.026 | 0.438 |
| 70,000 | 70.1% | 66.3% | -3.8pp | -0.174 | 0.724 |
| 80,000 | 66.3% | 63.7% | -2.7pp | -0.125 | 0.801 |
| 90,000 | 68.4% | 70.8% | +2.3pp | +0.121 | 0.160 |
| 100,000 | 68.2% | 69.8% | +1.6pp | +0.129 | 0.199 |

### Per-Checkpoint: Mild @2500 Clean vs Full Perception (50k, n=30, selected)

| Checkpoint | FP | Mild | Diff | Wilcoxon p |
|---|---|---|---|---|
| 2,500 | 61.0% | 42.8% | -18.2pp | 0.994 |
| 10,000 | 58.3% | 46.4% | -11.9pp | 0.987 |
| 25,000 | 66.2% | 40.7% | -25.6pp | 1.000 |
| 50,000 | 62.8% | 54.2% | -8.6pp | 0.980 |

Mild degradation is catastrophically harmful at 50k — deficit of -10 to -26pp at every checkpoint.

### Per-Checkpoint: Mild @2500 Clean vs Full Perception (100k, n=30, selected)

| Checkpoint | FP | Mild | Diff | Wilcoxon p |
|---|---|---|---|---|
| 10,000 | 58.0% | 62.2% | +4.2pp | 0.142 |
| 20,000 | 60.0% | 51.6% | -8.4pp | 0.960 |
| 30,000 | 66.2% | 52.8% | -13.4pp | 0.993 |
| 50,000 | 63.0% | 57.4% | -5.6pp | 0.953 |
| 100,000 | 68.2% | 70.9% | +2.7pp | 0.209 |

Mild underperforms from 20k-70k, only recovering by 80k-100k.

### Clean Transition Mechanism (Step 7, n=20)

| Intervention | vs Naive | vs Baseline |
|---|---|---|
| Naive (no cleaning) | — | -3.8pp |
| Buffer clear only | +0.2pp | -4.0pp |
| Full clean (buffer + reward reset) | +2.1pp | -1.7pp |

Buffer clearing alone is useless. Only reward reset helps, and even then it only partially mitigates the reversal.

## Key Findings

1. **Blur-only curriculum accelerates early learning** — +8.6pp at 2.5k steps (p=0.045) and +9-10pp at 10k steps (p=0.014-0.023) across both 25k and 100k experiments. This is the single robust, reproducible finding.

2. **The advantage is entirely transient** — the baseline catches up by ~12.5k steps at 25k training, and the 10k-checkpoint advantage does not translate to any AUC or final-performance benefit at any timescale.

3. **Multi-dimensional degradation is actively harmful** — "mild" degradation (blur+resolution+FOV+color) has large negative effects: d=-0.39 at 25k, d=-1.18 at 50k, d=-0.39 at 100k. The harm persists for 20k-70k steps before recovery.

4. **Buffer clearing is not the bottleneck** — Step 7 showed buffer clearing alone performs identically to naive transition. The confound comes from intrinsic reward miscalibration (RND, count-based exploration).

5. **The early small-sample results were noise** — Steps 1-3 (n=3-5) showed +10-15pp advantages that collapsed with proper sample sizes (n=30). The 50k "+7-9pp" from Step 3 (n=5) became d=-0.05 with 30 seeds.

6. **No metric reaches publishability** — Publishability threshold was Wilcoxon p < 0.05 AND Cohen's d > 0.3. The best result (25k blur AUC: p=0.028, d=0.290) falls just short of the d threshold. All other timescales show no effect.

## Publication Assessment

NOT PUBLISHABLE. The original hypothesis — that bio-inspired sensory curriculum improves RL agent performance — is not supported at any meaningful training scale with adequate sample sizes.

The biological analogy (infant visual development aiding learning) does not transfer to DQN agents in Craftax because:
- The CNN encoder adapts to full-resolution input within ~10k steps regardless of prior training
- Features learned under degradation are not "more robust" — the network re-learns equally fast either way
- Sensory curriculum adds a distribution shift that at best does nothing and at worst (multi-dimensional) causes lasting harm

## Compute

~45 hours of GPU time across Steps 1-10 (approximately 670 individual training runs on a single RTX 3090).

## Next

This research direction is closed. The clean transition mechanism and 3-timescale analysis provide a thorough negative result. Consider pivoting to other approaches for improving sample efficiency in Craftax DQN agents.

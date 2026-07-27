# Privileged Perception: Scaffolding Visual RL with Symbolic Knowledge

## Context

Two completed experiments produced negative results:
1. **GA reward weight optimization** — GA ranked 4th/6, beaten by BO, RS, and extrinsic-only
2. **Progressive sensory development** — blur/degradation curricula don't help DQN in Craftax (63x63 flat tiles lack visual complexity for degradation to matter)

**New approach**: Instead of *degrading* pixel observations, *scaffold* pixel learning with Craftax's symbolic observations (1345-dim flat vector containing tile types, inventory, health — direct state access). The symbolic→pixel performance gap is the lever: symbolic obs are trivially easy for an MLP to learn from, while pixel obs require a CNN to decode the same information from raw RGB.

**Why this will work**: We're *adding* privileged information (proven to help in RL literature: Pinto et al. 2018, asymmetric actor-critic), not removing it. Distillation from a better teacher is one of the most reliable findings in deep learning.

## Experimental Conditions

| # | Condition | Description |
|---|-----------|-------------|
| 1 | `pixel_baseline` | Standard DQN on 63x63 pixel obs (CNN encoder) |
| 2 | `symbolic_baseline` | DQN on 1345-dim symbolic obs (MLP encoder) — upper bound |
| 3 | `distill_q_values` | Pre-train symbolic teacher, then train pixel student with KL divergence loss on Q-value distributions |
| 4 | `auxiliary_prediction` | Pixel DQN with auxiliary head predicting symbolic obs from CNN features (MSE loss) |
| 5 | `progressive_withdrawal` | Hybrid input: CNN(pixel) ⊕ weight·MLP(symbolic), weight decays 1.0→0.0 over training |

All conditions evaluated on **pure pixel observation** (no symbolic scaffold at test time).

## Expected Results

- symbolic_baseline >> pixel_baseline (validates the lever exists)
- distill_q_values > pixel_baseline (teacher knowledge transfers)
- auxiliary_prediction > pixel_baseline (auxiliary task enriches CNN features)
- progressive_withdrawal > pixel_baseline (gradual curriculum)
- All scaffolded conditions < symbolic_baseline (pixel ceiling)

## Incremental Experiment Steps

| Step | Seeds | Timesteps | Conditions | Purpose |
|------|-------|-----------|------------|---------|
| 1 | 3 | 25k | pixel + symbolic baselines | Verify gap exists |
| 2 | 3 | 25k | + distill_q_values | Verify distillation helps |
| 3 | 3 | 50k | All 5 conditions | Verify relative ordering |
| 4 | 10 | 100k | All 5 conditions | Publication scale + stats |

## Gate Decisions

- **After Step 1**: If symbolic_baseline doesn't substantially outperform pixel_baseline → STOP (no lever)
- **After Step 2**: If distillation doesn't improve over pixel_baseline → investigate hyperparameters
- **After Step 3**: Confirm relative ordering before committing to expensive Step 4

## Key Design Decisions

1. **Symbolic obs via info["symbolic_obs"]** — keeps Gymnasium interface standard
2. **Teacher trained per-seed** — same seed for teacher and student ensures fair comparison
3. **Evaluation always pixel-only** — measures true pixel capability without scaffold
4. **Separate src/distillation/ package** — doesn't modify existing sensory experiment code
5. **Progressive withdrawal uses concatenation [512||512]→1024** — more expressive than addition

## Hyperparameters

- Temperature (τ): 3.0 (distillation softness)
- Distillation weight: 1.0
- Auxiliary weight: 0.5
- Withdrawal schedule: linear 1.0→0.0

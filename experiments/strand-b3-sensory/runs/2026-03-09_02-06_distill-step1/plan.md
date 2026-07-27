# Distillation Step 1: Verify Symbolic >> Pixel Gap

## Hypothesis
Symbolic observations (1345-dim flat vector with direct state access) should substantially outperform pixel observations (63x63 RGB) for DQN in Craftax, establishing the "lever" that distillation can exploit.

## Conditions
1. **pixel_baseline** -- Standard DQN with CNN encoder on 63x63 pixel obs
2. **symbolic_baseline** -- DQN with MLP encoder on 1345-dim symbolic obs

## Configuration
- Timesteps: 25,000
- Seeds: 42, 123, 456
- Checkpoint interval: 5,000 steps
- Checkpoint eval episodes: 30
- Final eval episodes: 100
- GPU allocation: 0.5 per task

## GO/NO-GO Gate
- **GO**: symbolic_baseline mean reward substantially > pixel_baseline mean reward
- **NO-GO**: No meaningful gap between conditions (the lever doesn't exist)

## Expected Outcome
Clear separation between symbolic and pixel performance, with symbolic significantly higher. This validates that there is a large information advantage in symbolic obs that distillation methods can potentially bridge.

## Resource Requirements
- 2 conditions x 3 seeds = 6 runs at 25k timesteps each
- At 0.5 GPU per task, 2 concurrent runs on RTX 3090
- Estimated time: ~15-30 minutes total (short runs)

## Risk Assessment
- Low risk: these are just baseline measurements
- Possible issue: 25k steps may be too few for meaningful learning -- but enough to see directional trends

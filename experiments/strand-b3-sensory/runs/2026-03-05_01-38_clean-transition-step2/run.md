# Clean Transition Step 2: Dimension & Timing Sweep

**Status**: Complete (GO)
**Started**: 2026-03-05 01:38

## Context

Step 1 results show buffer clearing alone provides +14.3pp improvement. Now sweeping degradation types and clearing times to find the best combination.

## Setup

- **Script**: `scripts/run_ct_step2_sweep.py`
- **Total timesteps**: 25,000
- **Seeds**: 3 (42, 123, 456)
- **Degradation types**: blur-only, color-only, blur+color, all-dims-mild
- **Clearing times**: 1000, 2500, 5000 steps
- **All conditions use full clean transition** (buffer clear + reward reset)

13 conditions x 3 seeds = 39 runs.

## GO/STOP Criteria

- **GO**: Any condition >= 8pp above Full Perception
- **STOP**: No condition beats baseline

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step2_sweep.py --ray --gpus-per-task 0.5
```

## Results

| Condition | Success Rate | vs Baseline | Reward |
|---|---|---|---|
| **BlurColor @5000** | **73.7% +/- 5.0%** | **+11.4pp** | 72.0 +/- 5.5 |
| **Blur @2500** | **72.7% +/- 9.1%** | **+10.4pp** | 67.5 +/- 32.5 |
| **Blur @5000** | **67.3% +/- 6.2%** | **+5.0pp** | 64.1 +/- 16.5 |
| BlurColor @2500 | 66.0% +/- 10.7% | +3.7pp | 51.1 +/- 4.0 |
| AllMild @5000 | 65.0% +/- 7.1% | +2.7pp | 71.6 +/- 17.0 |
| Full Perception | 62.3% +/- 11.5% | baseline | 77.8 +/- 35.8 |
| @1000 variants | 37-49% | all negative | low |

**Decision**: GO — BlurColor @5000 (+11.4pp) and Blur @2500 (+10.4pp) exceed threshold. Clearing at 1000 is too early. Later clearing (2500-5000) with blur-based degradation works best.

**Top 3 for Step 3**: BlurColor @5000, Blur @2500, Blur @5000

**Job ID**: raysubmit_a2VHAPyAkZCgJVCt
**Duration**: ~53 minutes

## Next

Proceeding to Step 3: scale top 3 winners to 50k (5 seeds). This is the critical test — previous experiments reversed at this scale.

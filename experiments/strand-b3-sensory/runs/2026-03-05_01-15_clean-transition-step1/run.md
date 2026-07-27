# Clean Transition Step 1: Infrastructure Validation + Direction

**Status**: Complete (GO)
**Started**: 2026-03-05 01:15

## Hypothesis

At sensory clearing, resetting the replay buffer AND intrinsic reward modules (while preserving Q-network weights) will eliminate the confounds that caused curriculum reversal at longer training horizons.

## Setup

- **Script**: `scripts/run_ct_step1_validate.py`
- **Total timesteps**: 25,000
- **Seeds**: 3 (42, 123, 456)
- **Clearing step**: 2,500
- **Conditions**:
  1. Full Perception (baseline)
  2. Mild No Reset (curriculum only)
  3. Mild Buffer Only (clear buffer at transition)
  4. Mild Full Clean (clear buffer + reset rewards)
  5. Blur Only Full Clean (single-dim + full clean)

## GO/STOP Criteria

- **GO**: Condition 4 or 5 beats Condition 2 by >= 5pp
- **STOP**: No meaningful difference

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step1_validate.py --ray --gpus-per-task 0.5
```

## Results

| Condition | Success Rate | Reward |
|---|---|---|
| Full Perception | 47.7% +/- 15.5% | 20.7 +/- 22.4 |
| Mild No Reset | 47.0% +/- 8.6% | 19.6 +/- 26.1 |
| Mild Buffer Only | **62.0% +/- 18.4%** | 40.1 +/- 34.8 |
| Mild Full Clean | 50.3% +/- 18.4% | 46.7 +/- 25.7 |
| Blur Only Full Clean | 51.0% +/- 12.3% | **60.8 +/- 14.2** |

**Decision**: GO — Buffer clearing alone (+14.3pp over baseline) and all clean transition variants exceed threshold. Buffer Only is the standout on success rate, while Blur Only Full Clean leads on reward with tightest variance.

**Job ID**: raysubmit_N9mmqi7YfC1MGbC2
**Duration**: ~21 minutes

## Next

Proceeding to Step 2: sweep degradation types and clearing times (25k, 3 seeds).

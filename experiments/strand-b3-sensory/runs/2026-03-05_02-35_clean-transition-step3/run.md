# Clean Transition Step 3: Scale to 50k

**Status**: Complete (GO)
**Started**: 2026-03-05 02:35

## Context

Step 2 identified top 3 winners: BlurColor @5000 (73.7%), Blur @2500 (72.7%), Blur @5000 (67.3%). Now scaling to 50k steps — this is the critical test where previous experiments reversed.

## Setup

- **Script**: `scripts/run_ct_step3_scale50k.py`
- **Total timesteps**: 50,000
- **Seeds**: 5 (42, 123, 456, 789, 1337)
- **Conditions**:
  1. Full Perception (baseline)
  2. BlurColor @5000 (clear @ 5000)
  3. Blur @2500 (clear @ 2500)
  4. Blur @5000 (clear @ 5000)

4 conditions x 5 seeds = 20 runs.

## GO/STOP Criteria

- **GO**: Winner >= 5pp above Full Perception
- **STOP**: No condition beats baseline (reversal confirmed)

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step3_scale50k.py --ray --gpus-per-task 0.5
```

## Results

| Condition | Success Rate | vs Baseline | Reward |
|---|---|---|---|
| **BlurColor @5000** | **72.0% +/- 10.4%** | **+9.4pp** | 93.9 +/- 40.5 |
| **Blur @2500** | **69.4% +/- 13.9%** | **+6.8pp** | 92.3 +/- 42.4 |
| **Blur @5000** | **68.8% +/- 10.6%** | **+6.2pp** | 74.3 +/- 29.2 |
| Full Perception | 62.6% +/- 16.0% | baseline | 85.8 +/- 28.4 |

**Decision**: GO — All three clean transition conditions beat baseline at 50k! The clean transition fix works — benefit no longer reverses at this scale (previous experiments showed -4 to -8pp reversal without clean transition).

**Top 2 for Step 4**: BlurColor @5000, Blur @2500

**Job ID**: raysubmit_KuLFfyvKrvYYpyaw
**Duration**: ~40 minutes

## Next

Proceeding to Step 4: scale to 100k with 10 seeds + statistical testing (Wilcoxon, Cohen's d).

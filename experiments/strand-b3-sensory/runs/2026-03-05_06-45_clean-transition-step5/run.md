# Clean Transition Step 5: Expand to 20 Seeds for Statistical Power

**Status**: Complete (NOT PUBLISHABLE)
**Started**: 2026-03-05 06:45

## Context

Step 4 showed +7pp improvement (medium effect sizes d=0.38-0.40) but p > 0.05 with 10 seeds. Expanding to 20 seeds. Uses same experiment directory as Step 4 — existing 10 seeds load from cache (resumability), only 10 new seeds run.

## Setup

- **Script**: `scripts/run_ct_step5_more_seeds.py`
- **Total timesteps**: 100,000
- **Seeds**: 20 (first 10 from Step 4 cached + 10 new)
- **Conditions**: Full Perception, BlurColor @5000, Blur @2500

3 conditions x 10 new seeds = 30 new runs.

## PUBLISH Criteria

- Wilcoxon signed-rank p < 0.05
- Cohen's d > 0.3
- Bootstrap 95% CI excludes zero

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step5_more_seeds.py --ray --gpus-per-task 0.5
```

## Results

### Step 5 Only (10 NEW seeds)

| Condition | Success Rate | vs Baseline |
|---|---|---|
| Full Perception | 71.2% +/- 9.1% | baseline |
| Blur @2500 | 73.3% +/- 9.9% | +2.1pp |
| BlurColor @5000 | 66.3% +/- 10.9% | -4.9pp |

### Combined 20-Seed Analysis (Step 4 + Step 5)

| Condition | Success Rate | vs Baseline | Cohen's d | Wilcoxon p | 95% CI |
|---|---|---|---|---|---|
| **Blur @2500** | **72.9% +/- 10.6%** | **+4.6pp** | 0.308 | 0.135 | [-0.018, 0.115] |
| BlurColor @5000 | 69.2% +/- 11.7% | +0.9pp | 0.060 | 0.548 | — |
| Full Perception | 68.3% +/- 10.4% | baseline | — | — | — |

**Decision**: NOT PUBLISHABLE — BlurColor @5000 effect disappeared with new seeds (inconsistent). Blur @2500 shows consistent positive direction but high variance prevents significance. Effect sizes suggest the clean transition accelerates learning but doesn't change the asymptote.

**Key insight**: The right comparison is not "clean transition vs full perception" but "clean transition vs naive transition" — the reversal prevention is the publishable story.

**Job ID**: raysubmit_w1HRnvkb57zgJi13
**Duration**: ~112 minutes

## Next

Step 6: Reversal demonstration experiment — directly compare naive transition (reversal expected) vs clean transition (reversal eliminated) with 20 seeds.

# Clean Transition Step 6: Reversal Demonstration + Clean Fix

**Status**: Stopped (WRONG DESIGN)
**Started**: 2026-03-05 07:30

## Context

Steps 4-5 showed clean transition vs full perception is too noisy for significance (+4.6pp, p=0.135 with 20 seeds). The real publishable story is the **reversal prevention**: naive sensory transition causes performance reversal at 100k steps (documented in prior experiments), while clean transition eliminates it.

This experiment directly compares naive vs clean transition to demonstrate the fix.

## Setup

- **Script**: `scripts/run_ct_step6_reversal_demo.py`
- **Total timesteps**: 100,000
- **Seeds**: 20
- **Conditions**:
  1. Full Perception (baseline)
  2. Blur @2500 — Naive transition (NO cleaning)
  3. Blur @2500 — Buffer clear only
  4. Blur @2500 — Full clean (buffer + reward reset)

4 conditions x 20 seeds = 80 runs.

## PUBLISH Criteria

PRIMARY: Paired Wilcoxon p < 0.05 for condition 4 vs condition 2, Cohen's d > 0.3.
SECONDARY: Naive (condition 2) performs worse than baseline (condition 1) — reversal demonstrated.

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_ct_step6_reversal_demo.py --ray --gpus-per-task 0.5
```

## Results

Stopped at 32/80 tasks (Full Perception 20/20, Naive 12/20, others 0/20).

**Key finding**: Blur-only degradation does NOT trigger the reversal at 100k steps.
- Naive transition: +1.6% vs baseline (n=12 paired)
- The reversal was originally observed with multi-dimensional degradation (blur+res+FOV+color)
- Single-dimension blur is too mild to cause enough confounds in buffer/RND/counts

**Decision**: Stopped job, switching to Step 7 with multi-dimensional "mild" degradation.

**Job ID**: raysubmit_ym1C4nGBpw1U7X7z (stopped)
**Duration**: ~2 hours (stopped early)

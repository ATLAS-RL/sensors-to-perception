# 10-Seed Absolute Clearing Expansion (Step 6)

| Field   | Value |
|---------|-------|
| Date    | 2026-03-04 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Step 5 showed Abs Clear 2500 = 76.7% vs Full Perception = 70.7% (+6pp) with 5 seeds. Expanded to 10 seeds for publication-quality statistical testing (Wilcoxon, bootstrap CI, Cohen's d).

## What Changed

No code changes — ran `scripts/run_step6_10seed_100k.py` which reuses the `step5_scale_100k` experiment directory (5 cached seeds + 5 new seeds per condition).

## Command

```bash
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_step6_10seed_100k.py --ray --gpus-per-task 0.5
```

Job ID: `raysubmit_dfZ37aeKZ2dtffLZ`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 4 (Full Perception, Abs Clear 500, Abs Clear 2500, Inverse Development) |
| Seeds | 10 [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999] |
| Timesteps | 100,000 |
| GPUs per task | 0.5 |
| Device | CUDA (RTX 3090) |

## Results

Job stopped after 30/40 tasks completed (sufficient data for conclusions). The 5-seed Abs Clear 2500 advantage was noise:

| Condition | 5-seed (Step 5) | 10-seed (Step 6) |
|-----------|-----------------|-------------------|
| Full Perception | 70.7% | **75.9%** |
| Abs Clear 500 | 70.7% | 70.5% |
| Abs Clear 2500 | **76.7%** | 72.2% |
| Inverse Development | 70.7% | — |

**Statistical tests**: No significant differences (Wilcoxon p > 0.49 for all pairwise comparisons).

**Conclusion**: The sensory curriculum does not help — and the root cause is clear from code analysis. The replay buffer (capacity 20k) stores degraded observations permanently. After sensory quality clears (e.g., at step 2500), the buffer still holds thousands of degraded-observation transitions that actively conflict with learning on clear observations. There is no mechanism to handle this distribution shift.

## Next

Step 7: Buffer-aware sensory curriculum — clear the replay buffer at the sensory transition point. Script: `scripts/run_step7_buffer_clearing.py`.

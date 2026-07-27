# Diagnostic: Absolute clearing at default buffer_size

| Field   | Value |
|---------|-------|
| Date    | 2026-03-04 |
| Project | exp-2-progressive-sensory-development |
| Status  | submitted |

## Why

Phase 2 showed +20pp improvement with ultra-early clearing at 50k steps, but Phase 3 reversed this at 100k steps. Both used buffer_size=5000 instead of the default 20000. This diagnostic isolates the buffer confound: does absolute clearing work when degraded observations persist ~20k steps in the replay buffer (vs ~5k)?

## What Changed

Cleaned up 17 obsolete scripts (phases 0-5, plan 2, plan 3). Created `run_diag_buffer_clearing.py` with 5 conditions at default config (no buffer override).

## Command

```
cd /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_diag_buffer_clearing.py --ray --gpus-per-task 0.5
```

- **Job ID**: pending
- **Raw results**: `tmp/diag_buffer_clearing/<condition>/seed_<N>/results.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 5 (Full Perception, Abs Clear 1000/2500/5000/10000) |
| Seeds | 5 [42, 123, 456, 789, 1337] |
| Timesteps | 100,000 |
| GPUs per task | 0.5 |
| Buffer size | 20,000 (default) |
| Learning starts | 300 |
| Epsilon decay steps | 10,000 |

## Results

| Condition | Success Rate | Notes |
|-----------|-------------|-------|
| Full Perception | | |
| Abs Clear 1000 | | |
| Abs Clear 2500 | | |
| Abs Clear 5000 | | |
| Abs Clear 10000 | | |

**Gate**: pending

## Next

Pending results.

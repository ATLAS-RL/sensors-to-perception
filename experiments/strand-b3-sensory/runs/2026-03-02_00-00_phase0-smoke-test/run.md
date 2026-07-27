# Phase 0: Smoke Test

| Field   | Value |
|---------|-------|
| Date    | 2026-03-02 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Validate that the restructured experiment pipeline runs end-to-end on the Ray cluster. Confirm results save correctly and no crashes occur before committing to longer runs.

## What Changed

New project structure (exp-2-progressive-sensory-development) with Ray-based distributed execution. New sensory conditions module with ultra-early clearing schedules. First run on the Ray cluster (worker: 192.168.1.134, RTX 3090).

## Command

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_phase0_smoke.py --ray --gpus-per-task 0
```

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 2 (Full Perception, Early Clearing) |
| Seeds | 1 (42) |
| Timesteps | 2,000 |
| Evaluation episodes | 10 |
| Total runs | 2 |
| Runtime | ~55 seconds |

## Results

Both runs completed without error. Results JSON files were well-formed and saved correctly to tmp/.

**Gate**: PASSED — pipeline runs end-to-end on the Ray cluster.

## Next

Proceeded to Phase 1 direction check with 6 conditions and 3 seeds.

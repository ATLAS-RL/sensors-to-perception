# Phase 1: Direction Check

| Field   | Value |
|---------|-------|
| Date    | 2026-03-02 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Test whether any ultra-early clearing curriculum condition shows a signal against Full Perception at short training. The 010-to-011 reversal showed that broad-clearing schedules fail at scale, so this phase focuses on schedules that clear degradation within the first 5-20% of training.

## What Changed

New ultra-early clearing conditions: 5%, 10%, 20% clearing fractions. buffer_size=20000. CPU-only execution on Ray cluster.

## Command

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/.venv/bin/python \
  scripts/run_phase1_direction.py --ray --gpus-per-task 0 training.total_timesteps=10000
```

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (Full Perception, Ultra-Early 5pct, Ultra-Early 10pct, Early 20pct, Mid 50pct, Linear Development) |
| Seeds | 3 (42, 123, 456) |
| Timesteps | 10,000 |
| Evaluation episodes | 30 |
| Buffer size | 20,000 |
| Total runs | 18 |

## Results

| Condition | Success Mean | Reward Mean |
|-----------|:-----------:|:-----------:|
| Full Perception (baseline) | 71.3% | 99.4 |
| Ultra-Early 5pct | 62.7% | 98.1 |
| **Ultra-Early 10pct** | **74.7%** | 88.8 |
| Early 20pct | 69.0% | 61.1 |
| Mid 50pct | 48.7% | 43.3 |
| Linear Development | 64.3% | 78.8 |

**Gate**: PIVOT — only ultra-early range (5-10%) shows signal at or above baseline. Mid (50%) and Linear are clearly below. Focused Phase 2 on timing refinement around the ultra-early window.

## Next

Phase 2 scaling validation with 6 conditions focused on the 5-20% clearing range, 5 seeds, 50k timesteps.

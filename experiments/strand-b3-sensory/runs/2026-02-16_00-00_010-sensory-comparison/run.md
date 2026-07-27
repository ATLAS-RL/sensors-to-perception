# Sensory Comparison Study (Pilot)

| Field   | Value |
|---------|-------|
| Date    | 2026-02-16 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Controlled comparison of 6 hand-crafted sensory development schedules against Full Perception baseline. Designed to isolate the effect of schedule design from the GA optimization process, using milder degradation parameters informed by 007's findings.

## What Changed

New hand-crafted conditions: Gentle Blur Only, Resolution Curriculum, Quick Warmup, Staged Development (bio-inspired), Blur+Resolution Combo. Multi-seed evaluation (3 seeds) instead of single-seed.

## Command

Not recorded (run via game-ai scripts before project restructuring).

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (Full Perception + 5 curricula) |
| Seeds | 3 (42, 123, 456) |
| Timesteps | 10,000 |
| Evaluation episodes | 10 per seed |
| Total runs | 18 |
| Runtime | ~19 minutes |
| Device | CUDA (RTX 3090) |

## Results

| Condition | Eval Success (mean +/- std) | Per-seed | Cohen's d |
|---|---|---|---|
| Full Perception | 46.7% +/- 33.0% | [70%, 0%, 70%] | -- |
| Gentle Blur Only | 66.7% +/- 12.5% | [70%, 50%, 80%] | +0.80 |
| Resolution Curriculum | 76.7% +/- 12.5% | [90%, 80%, 60%] | +1.20 |
| Quick Warmup | 66.7% +/- 23.6% | [100%, 50%, 50%] | +0.70 |
| **Staged Development** | **80.0% +/- 8.2%** | [70%, 90%, 80%] | **+1.39** |
| Blur + Resolution Combo | 43.3% +/- 33.0% | [20%, 90%, 20%] | -0.10 |

4 out of 5 curriculum conditions outperform Full Perception. Staged Development (bio-inspired FOV-first ordering) achieves highest mean (80.0%) with lowest variance (std=8.2%). Seed 123 catastrophically fails under Full Perception (0%) but succeeds under Staged Development (90%).

**Gate**: GO — strong preliminary signal, but n=3 is too few for statistical significance. Need full-scale replication.

## Next

Full-scale replication with 5x training budget and 5 seeds (011) to test whether curriculum benefits persist at longer training horizons.

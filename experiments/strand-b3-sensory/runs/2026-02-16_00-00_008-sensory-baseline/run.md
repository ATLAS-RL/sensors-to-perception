# Sensory Baseline Training

| Field   | Value |
|---------|-------|
| Date    | 2026-02-16 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Train three baseline agents (Full Perception, Fixed 50% Degradation, Linear Development) for comparison against GA-optimized sensory schedules from experiment 007.

## What Changed

No code changes — same codebase as 007. Different run mode: baselines instead of GA optimization.

## Command

Not recorded (run via game-ai scripts before project restructuring).

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 3 (Full Perception, Fixed 50%, Linear Development) |
| Seeds | 1 |
| Timesteps | 50,000 |
| Evaluation episodes | 30 |
| Replay buffer | 20,000 |
| Device | CUDA (RTX 3090) |

## Results

| Baseline | Train Success | Eval Success | Eval Reward |
|----------|:---:|:---:|:---:|
| **Full Perception** | 77.8% | **76.7%** | 229.31 |
| Fixed 50% Degradation | 73.4% | 36.7% | 652.25 |
| Linear Development | 59.2% | 40.0% | 140.50 |

Full Perception dominates. Fixed 50% shows a train-eval gap (73.4% train, 36.7% eval) — classic distribution shift where the agent learns degradation-specific features. Linear Development underperforms due to constant observation distribution shifts.

**Gate**: N/A — baseline reference only.

## Next

Evaluated top GA chromosomes against these baselines (009).

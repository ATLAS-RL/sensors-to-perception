# Sensory Evaluation of Top GA Chromosomes

| Field   | Value |
|---------|-------|
| Date    | 2026-02-16 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Evaluate the top-5 GA-optimized sensory development chromosomes from experiment 007 with 50-episode evaluations at full fidelity (progress=1.0). Test whether GA-evolved schedules can match Full Perception.

## What Changed

No code changes — evaluation run using best checkpoint from 007.

## Command

Not recorded (run via game-ai scripts before project restructuring).

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 5 (top GA chromosomes) + 3 baselines from 008 |
| Evaluation episodes | 50 per chromosome |
| Timesteps | 50,000 (training per chromosome) |
| Device | CUDA (RTX 3090) |

## Results

| Condition | Eval Success Rate |
|-----------|:---:|
| Full Perception baseline | **76.7%** |
| GA chromosome #3 | 60.0% |
| GA chromosome #5 | 58.0% |
| GA chromosome #2 | 50.0% |
| GA chromosome #1 (best by fitness) | 48.0% |
| Linear Development baseline | 40.0% |
| Fixed 50% baseline | 36.7% |
| GA chromosome #4 | 34.0% |

GA schedules outperform naive degradation baselines but do not match Full Perception — 16.7 pp gap. Best-by-fitness chromosome (#1, 48%) was not best on re-evaluation (#3, 60%), highlighting extreme RL evaluation variance. With 50 eval episodes, 95% CIs overlap between GA and Full Perception.

**Gate**: STOP — GA schedules cannot match Full Perception. But GA outperforms naive degradation, and the bio-inspired ordering is a qualitative finding worth pursuing with hand-crafted schedules.

## Next

Designed hand-crafted sensory comparison study (010) informed by GA findings: bio-inspired FOV-first ordering, milder degradation parameters.

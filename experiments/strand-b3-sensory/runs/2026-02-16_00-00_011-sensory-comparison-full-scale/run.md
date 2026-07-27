# Sensory Comparison Study (Full-Scale)

| Field   | Value |
|---------|-------|
| Date    | 2026-02-16 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Full-scale reproduction of experiment 010 with 5x training budget (50k vs 10k) and 5 seeds (vs 3) to test whether curriculum learning benefits persist at longer training horizons. Experiment 010 showed Staged Development at 80% vs Full Perception at 47%, but those results were acknowledged as preliminary.

## What Changed

Dropped Quick Warmup and Blur+Resolution Combo (high variance / poor performance in 010). Increased training to 50k steps, seeds to 5, eval episodes to 100.

## Command

Not recorded (run via game-ai scripts before project restructuring).

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 4 (Full Perception, Gentle Blur Only, Resolution Curriculum, Staged Development) |
| Seeds | 5 (42, 123, 456, 789, 1337) |
| Timesteps | 50,000 |
| Evaluation episodes | 100 per seed |
| Total runs | 20 |
| Runtime | ~85 minutes |
| Device | CUDA (RTX 3090) |

## Results

| Condition | Eval Success (mean +/- std) | Per-seed | Mean Reward |
|---|---|---|---|
| Full Perception | 61.3% +/- 17.1% | [73%, 67%, 80%, 43%, 43%] | 157.8 |
| Gentle Blur Only | 53.3% +/- 17.8% | [63%, 27%, 43%, 67%, 67%] | 175.8 |
| Resolution Curriculum | 64.7% +/- 18.6% | [60%, 63%, 83%, 80%, 37%] | 173.8 |
| Staged Development | 46.7% +/- 21.5% | [53%, 10%, 50%, 53%, 67%] | 140.2 |

### Comparison with Pilot (010)

| Condition | Pilot (010) | Full-Scale (011) | Delta |
|---|---|---|---|
| Full Perception | 46.7% | 61.3% | +14.6 pp |
| Gentle Blur Only | 66.7% | 53.3% | -13.4 pp |
| Resolution Curriculum | 76.7% | 64.7% | -12.0 pp |
| Staged Development | 80.0% | 46.7% | **-33.3 pp** |

**Gate**: STOP — Curriculum benefits from pilot do not replicate at scale. Full Perception improved substantially (+14.6 pp) while all curriculum conditions degraded. Staged Development dropped from best (80%) to worst (47%). The 010 results were inflated by small n, short training, and seed 123's coincidental failure under Full Perception.

Key insight: curriculum benefits appear to be an early-training phenomenon (during epsilon decay). Schedules that clear degradation before epsilon finishes decaying (like Resolution Curriculum) survive better at scale.

## Next

Restructured approach as progressive phases with go/no-go gates. Focused on ultra-early clearing schedules (clear by 5-10% of training) based on the insight that degradation must clear before the exploitation phase.

# Sensory GA Optimization

| Field   | Value |
|---------|-------|
| Date    | 2026-02-16 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Full GA run optimizing sensory development schedules (blur, resolution, FOV, color fidelity) for curriculum-based DQN training in Craftax-Classic. The GA evolves 13-gene chromosomes controlling sigmoidal interpolation of four visual dimensions over training. Tests whether automated optimization can discover effective developmental schedules.

## What Changed

Initial experiment — first GA optimization of sensory schedules. Uses fixed reward weights from Part 1 (curiosity=1.0, exploration=0.5, skill=2.0, death=5.0, entropy=0.05).

## Command

Not recorded (run via game-ai scripts before project restructuring).

## Configuration

| Parameter | Value |
|-----------|-------|
| Population size | 12 |
| Elite size | 2 |
| Generations | 15 |
| Crossover probability | 0.7 |
| Mutation probability | 0.3 |
| Mutation sigma | 0.15 (Gaussian) |
| Tournament size | 3 |
| Chromosome length | 13 genes |
| Timesteps per chromosome | 50,000 |
| Training episodes | 40 |
| Evaluation episodes | 20 |
| Epsilon decay | 1.0 -> 0.05 over 10,000 steps |
| Replay buffer | 20,000 |
| Parallel workers | 3 (sharing RTX 3090) |
| Runtime | ~76 minutes |

## Results

### GA Convergence

| Generation | Best Fitness | Avg Fitness | Std | Diversity |
|:---:|:---:|:---:|:---:|:---:|
| 0 | 0.7425 | 0.6033 | 0.1035 | 0.846 |
| 5 | **0.7776** | **0.6807** | 0.1035 | 0.765 |
| 10 | 0.7776 | 0.6184 | 0.1530 | 0.281 |
| 14 | 0.7776 | 0.5696 | 0.1342 | 0.486 |

### Best Chromosome (Gen 5)

| Dimension | Start | End | Midpoint | Interpretation |
|-----------|:---:|:---:|:---:|----------------|
| Blur | sigma 6.24 | sigma 0.13 | 0.57 | Heavy blur, clears at ~57% of training |
| Resolution | 38px | 63px | 0.46 | 60% native res, full at ~46% |
| FOV | 0.58 | 0.94 | **0.08** | Opens very early (8% of training) |
| Color | alpha 0.19 | alpha 0.98 | **0.65** | Nearly grayscale, full color late (65%) |
| Sigmoid k | 3.87 | -- | -- | Moderate steepness |

### Baseline Comparison

| Condition | Eval Success |
|-----------|:---:|
| Full Perception | **76.7%** |
| GA chromosome #3 | 60.0% |
| GA chromosome #5 | 58.0% |
| GA chromosome #1 (best fitness) | 48.0% |
| Linear Development | 40.0% |
| Fixed 50% | 36.7% |

**Gate**: STOP — GA schedules do not beat Full Perception (best 60% vs 76.7%). But the GA independently discovered FOV-first, color-last ordering that mirrors biological infant development. Premature convergence at gen 5/15 suggests the search space was insufficiently explored.

## Next

Ran baselines (008) and evaluation (009) to validate findings. Then designed hand-crafted schedules informed by the GA's bio-inspired ordering (010).

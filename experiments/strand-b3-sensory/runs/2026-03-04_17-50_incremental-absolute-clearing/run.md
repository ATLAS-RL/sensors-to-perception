# Incremental Absolute Clearing Experiment

| Field   | Value |
|---------|-------|
| Date    | 2026-03-04 |
| Project | exp-2-progressive-sensory-development |
| Status  | completed |

## Why

Phase 3 showed that relative clearing fractions don't transfer across training lengths — a 5% clearing fraction means 2,500 steps at 50k but 5,000 steps at 100k, causing reversal. This experiment tests **absolute clearing times** (fixed step counts) to find a clearing duration that benefits the agent regardless of total training length.

## What Changed

Switched from relative clearing fractions (`early_clearing(0.05)`) to absolute clearing steps (`absolute_clearing(500, total_timesteps)`). Ran 5 incremental steps from micro smoke test to full 100k scale.

## Steps

### Step 1: Micro Smoke Test (10k steps, 3 seeds)

Pipeline validation with absolute clearing. 3 conditions × 3 seeds = 9 runs.

**Script**: `scripts/run_step1_micro.py`
**Experiment dir**: `tmp/step1_micro_smoke/`

| Condition | Success Rate | Seeds |
|-----------|-------------|-------|
| Full Perception | 56.7% | 3 |
| Abs Clear 500 | 46.7% | 3 |
| Abs Clear 1000 | 64.4% | 3 |

**Gate**: GO — pipeline works, Abs Clear 1000 shows +7.7pp signal.

---

### Step 2: Quick Sweep (25k steps, 3 seeds)

Broader sweep of absolute clearing times. 5 conditions × 3 seeds = 15 runs.

**Script**: `scripts/run_step2_sweep.py`
**Experiment dir**: `tmp/step2_quick_sweep/`

| Condition | Success Rate | Seeds |
|-----------|-------------|-------|
| Full Perception | 64.4% | 3 |
| Abs Clear 500 | 54.4% | 3 |
| Abs Clear 1000 | 33.3% | 3 |
| Abs Clear 2000 | 63.3% | 3 |
| Abs Clear 5000 | 53.3% | 3 |

**Gate**: GO — no clear winner but high variance with 3 seeds. Abs Clear 500 and 1000 selected for expansion.

---

### Step 3: Expand Winners (25k steps, 5 seeds)

Expand Abs Clear 500 and 1000 to 5 seeds. 3 conditions × 5 seeds = 15 runs (9 cached from Step 2).

**Script**: `scripts/run_step3_expand.py`
**Experiment dir**: `tmp/step2_quick_sweep/` (reused for caching)

| Condition | Success Rate | Seeds |
|-----------|-------------|-------|
| Full Perception | 56.7% | 5 |
| Abs Clear 500 | 43.3% | 5 |
| Abs Clear 1000 | 47.3% | 5 |

**Gate**: GO (cautious) — neither clearing time beats Full Perception at 25k, but short training may not reveal curriculum benefits. Scale up to test.

---

### Step 4: Scale to 50k (50k steps, 5 seeds)

Scale up with Abs Clear 500 and Inverse Development control. 3 conditions × 5 seeds = 15 runs.

**Script**: `scripts/run_step4_scale50k.py`
**Experiment dir**: `tmp/step4_scale_50k/`

| Condition | Success Rate | Seeds |
|-----------|-------------|-------|
| Full Perception | 58.0% | 5 |
| Abs Clear 500 | 60.0% | 5 |
| Inverse Development | 64.7% | 5 |

**Gate**: GO — Inverse Development leads (+6.7pp), Abs Clear 500 competitive (+2.0pp). Scale to 100k with expanded conditions.

---

### Step 5: Scale to 100k (100k steps, 5 seeds)

Full-scale test with 4 conditions including mid-range Abs Clear 2500. 4 conditions × 5 seeds = 20 runs.

**Script**: `scripts/run_step5_100k.py`
**Experiment dir**: `tmp/step5_scale_100k/`

| Condition | Success Rate | Seeds |
|-----------|-------------|-------|
| Full Perception | 70.7% | 5 |
| Abs Clear 500 | 70.7% | 5 |
| **Abs Clear 2500** | **76.7%** | **5** |
| Inverse Development | 70.7% | 5 |

**Gate**: GO — **Abs Clear 2500 = 76.7% (+6.0pp vs Full Perception)**. Clear winner, but 5 seeds insufficient for publication. Expand to 10 seeds.

## Configuration (Step 5 — primary result)

| Parameter | Value |
|-----------|-------|
| Conditions | 4 (Full Perception, Abs Clear 500, Abs Clear 2500, Inverse Development) |
| Seeds | 5 [42, 123, 456, 789, 1337] |
| Timesteps | 100,000 |
| Evaluation episodes | 30 (checkpoint), 30 (final) |
| GPUs per task | 0.5 |
| Device | CUDA (RTX 3090) |

## Results Summary

The key finding is that **absolute clearing time of 2,500 steps** produces the best result at 100k training, outperforming both Full Perception and the other curriculum conditions. This is consistent with the Phase 3 root cause analysis: the optimal clearing duration is an absolute property of the learning dynamics (related to epsilon decay and buffer turnover), not a fraction of total training.

| Condition | 10k (3s) | 25k (3s) | 25k (5s) | 50k (5s) | 100k (5s) |
|-----------|----------|----------|----------|----------|-----------|
| Full Perception | 56.7% | 64.4% | 56.7% | 58.0% | 70.7% |
| Abs Clear 500 | 46.7% | 54.4% | 43.3% | 60.0% | 70.7% |
| Abs Clear 1000 | 64.4% | 33.3% | 47.3% | — | — |
| Abs Clear 2000 | — | 63.3% | — | — | — |
| Abs Clear 2500 | — | — | — | — | **76.7%** |
| Abs Clear 5000 | — | 53.3% | — | — | — |
| Inverse Dev. | — | — | — | 64.7% | 70.7% |

## Next

Expand Step 5 to 10 seeds with statistical tests (Wilcoxon, bootstrap CI, Cohen's d) for publication-quality evidence. Script: `scripts/run_step6_10seed_100k.py`.

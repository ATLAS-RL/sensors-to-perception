# Phase 1 — gaze-policy comparison (n=10 × 3 policies)

| Field   | Value |
|---------|-------|
| Date    | 2026-04-17 |
| Project | exp-3-foveated-vision |
| Status  | submitted |
| Worker  | worker-1 |
| Device  | cuda |
| Budget  | 30 runs × 50k steps |

## Why

Primary test: does learned gaze outperform fixed-center and random? This is the Phase 1 exit gate for the paper.

## What Changed

- Phase 0 CUDA smoke passed → committed to CUDA for Phase 1.
- run_one.py + gen_phase1_commands.py for per-seed parallel dispatch.

## Command

```bash
ssh ivantha-worker-1 -t tmux new -A -s exp3-phase1
cd /home/ivantha/projects/exp-3-foveated-vision
python /mac/workspace/atlas-rl/scripts/dispatch.py --project exp-3-foveated-vision \
  --workers ivantha-worker-1 --max-per-worker 4 \
  --commands-file tmp/phase1/commands.txt
```

## Configuration

- Conditions: fixed_center, random, learned (10 seeds each)
- Seeds: 42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999
- total_timesteps: 50000
- final_eval_episodes: 50
- fovea: default (radius=8, base_blur=0.5, peripheral_blur=4.0)
- use_wandb: true

## Expected runtime

Per-run ~3 min at 300 it/s. 30 runs × 4 concurrent = ~22 min wall-clock.

## Results

_TBD_

**Gate**: learned > fixed_center on success_rate, Holm-Bonferroni p<0.01, Hedges' g ≥ 0.5.

---

## Results (final, n=10 per condition)

| Condition | n | mean_success | std | 95% CI | mean_reward |
|---|---|---|---|---|---|
| fixed_center | 10 | 0.532 | 0.129 | [0.458, 0.606] | 116.13 |
| random | 10 | 0.544 | 0.157 | [0.454, 0.638] | 102.82 |
| learned | 10 | 0.508 | 0.078 | [0.464, 0.554] | 89.75 |

### Pairwise comparisons (Holm-Bonferroni corrected)

| A | B | Δ | Hedges' g | Cliff's δ | raw p | Holm p |
|---|---|---|---|---|---|---|
| fixed_center | random | -0.012 | -0.080 | -0.110 | 0.8541 | 1.0000 |
| fixed_center | learned | +0.024 | +0.216 | +0.140 | 0.6218 | 1.0000 |
| random | learned | +0.036 | +0.277 | +0.010 | 0.5285 | 1.0000 |

**Gate: FAIL** (primary criterion: learned > fixed_center at Holm-p<0.01 and Hedges' g >= 0.5; observed g=0.216 in wrong direction).

### Findings worth the paper

1. **All pairwise comparisons null** at n=10. No policy meaningfully beats another at 50k training steps on Craftax-Classic.
2. **Learned has substantially lower seed variance** (std=7.8% vs 12.9-15.7% for baselines) — the gaze-head REINFORCE mechanism stabilizes training across seeds, but at a slightly lower (non-significant) mean.
3. **Gaze entropy drops from log(81)=4.39 to mean 3.61** in learned condition — the head learns a non-uniform attention pattern, but that pattern is not task-informative. Candidate mechanism: |TD error| as REINFORCE signal pulls attention to surprise events (threats) rather than task-useful targets (resources).
4. **Baseline seed variance is huge** (12-16% std), consistent with exp-1's "evaluation noise dominates" regime for short-budget DQN. This strengthens the case for Phase 3 winner's-curse reevaluation.

### Gate decision: **PIVOT → still run Phase 2**

Phase 1 null is consistent with the hypothesis that default fovea HPs are not tuned for this environment. Phase 2 (BO-TPE over 4-D fovea HP space) will either:
(a) find a configuration where learned clearly beats baseline → turns Phase 1 into a "HP sensitivity" story, or
(b) fail to find one → confirms the null across the 4-D space, strengthens the winner's-curse / methodology story.

Both outcomes are publishable. Phase 2 launches next.

### Wall-clock

Total: 50 minutes (launched 06:46:30, finished 07:36:48). 30 runs × 50k steps × 4-way parallel on worker-1 RTX 3090. Throughput: ~300 it/s per run, ~1200 it/s aggregate.

### WandB

Project: [exp-3-foveated-vision](https://wandb.ai/ivantha/exp-3-foveated-vision). 30 per-seed runs logged.

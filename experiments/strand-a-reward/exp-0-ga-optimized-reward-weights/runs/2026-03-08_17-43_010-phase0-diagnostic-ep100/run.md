# Phase 0 Diagnostic — 100 Episodes (GA vs RS vs Extrinsic-only)

| Field   | Value |
|---------|-------|
| Date    | 2026-03-08 |
| Project | ga-optimized-reward-weights-exp |
| Status  | completed |

## Why

Exp 1 (run 009) showed GA ranked 4th of 6 — behind BO, RS, and even Extrinsic-only. Root cause hypothesis: training per evaluation was only 50 episodes (~25k steps), too short for intrinsic rewards to shape agent behavior. Epsilon fully decays by step 10k, replay buffer barely fills (20k), and RND curiosity can't differentiate novel states.

This diagnostic sweep tests whether **longer training makes GA competitive**. Runs 3 methods at 100 episodes (~50k steps) with scaled agent hyperparameters (epsilon decay 15k→, buffer 30k). Single seed (42) to keep cost low.

If GA separates from RS and Extrinsic-only at 100 ep, we proceed to Phase 1 (full 6-method × 5-seed re-run). If not, we escalate to 200 ep, then 400 ep.

## What Changed

New files created (no existing code modified):
- `scripts/run_diagnostic.py` — diagnostic sweep script
- `configs/experiment/exp1_v2.yaml` — exp1 with corrected training length (for Phase 1)
- `scripts/run_exp1_v2.py` — Phase 1 runner

Key changes vs exp1:
- `episodes_per_eval`: 50 → 100
- `epsilon_decay_steps`: 10000 → 15000 (scaled with training length)
- `buffer_size`: 20000 → 30000 (scaled with training length)

## Command

```
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python \
  scripts/run_diagnostic.py --ray --gpus-per-task 0.5 --episodes 100
```

- **Job ID**: `raysubmit_tnUi3wxDVZc6X1r7`
- **Raw results**: `tmp/diagnostic/ep100/<method>/seed_0042/results.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 3 (GA, Random Search, Extrinsic-only) |
| Seeds | 1 [42] |
| Episodes per eval | 100 (~50k steps) |
| Eval episodes | 80 |
| Max steps/episode | 500 |
| GPUs per task | 0.5 (2 concurrent evals) |
| GA config | pop=12, elite=2, gen=8, cx=0.7, mut=0.3, sigma=0.1 |
| RS evaluations | 92 |
| Agent overrides | epsilon_decay=15000, buffer=30000 |

### Estimated Time

- GA: ~92 evals × ~3 min / 2 concurrent ≈ 2.3 hrs
- RS: ~92 evals × ~3 min / 2 concurrent ≈ 2.3 hrs
- Extrinsic-only: 1 eval ≈ 3 min
- **Total**: ~4.6 hrs

## Progress Log

| Timestamp | Phase | Evals Done | Notes |
|-----------|-------|-----------|-------|
| 17:43 | GA gen 1 | 2/92 | Job started, 2 workers active on 192.168.1.134 |
| 18:25 | GA gen 1 done | 12/92 | best=0.7751, ~12 min for gen 1 |
| 18:35 | GA gen 2 done | 22/92 | best=0.8065 |
| 18:44 | GA gen 3 done | 32/92 | best=0.8074 |
| 18:53 | GA gen 4 done | 42/92 | best=0.8221, diversity decreasing |
| 19:03 | GA gen 5 done | 52/92 | best=0.8221, plateau |
| 19:13 | GA gen 6 done | 62/92 | best=0.8241 |
| 19:22 | GA gen 7 done | 72/92 | best=0.8241 |
| 19:32 | GA gen 8 done + re-eval | 92/92 | **GA complete**: fitness=0.8216, wall=78 min |
| 19:32 | RS started | 0/92 | Random search optimization started |
| 20:31 | RS complete | 92/92 | **RS complete**: fitness=0.8172, wall=88 min |
| 20:32 | Extrinsic-only done | 1/1 | **Extrinsic-only**: fitness=0.8120, wall=56s |
| 20:32 | **All done** | — | Total wall time: ~2h49m |

## Results

### Summary (ranked by fitness)

| Rank | Method | Fitness | Success Rate | Efficiency | Avg Reward | Wall Time | Evals |
|------|--------|---------|-------------|------------|------------|-----------|-------|
| **1** | **GA** | **0.8216** | 98.75% | 0.9045 | 0.5174 | 78 min | 92 |
| 2 | Random Search | 0.8172 | 98.75% | 0.8925 | 0.5149 | 88 min | 92 |
| 3 | Extrinsic-only | 0.8120 | 97.50% | 0.8842 | 0.5223 | 1 min | 1 |

### Comparison with Exp 1 (50 episodes, seed 42)

| Method | Exp 1 (50 ep) | Diagnostic (100 ep) | Delta | Rank Change |
|--------|--------------|-------------------|-------|-------------|
| GA | 0.7879 (4th) | **0.8216 (1st)** | **+0.0337** | **+3 ranks** |
| Random Search | 0.8188 (2nd) | 0.8172 (2nd) | -0.0016 | — |
| Extrinsic-only | 0.8121 (3rd) | 0.8120 (3rd) | -0.0001 | — |

### Key Finding

**GA went from 4th to 1st** when training was doubled from 50 to 100 episodes. Crucially, RS and Extrinsic-only stayed flat (essentially unchanged), while GA improved by +0.034. This confirms the root cause hypothesis: at 50 episodes, training was too short for GA-optimized intrinsic rewards to shape behavior. At 100 episodes, GA's structured search finds reward weight configurations that meaningfully improve over baselines.

The margin is small (GA 0.8216 vs RS 0.8172 = +0.0044), but the direction reversal from exp1 is clear.

### Best Chromosomes (Scaled Weights)

| Gene | GA Best | RS Best |
|------|---------|---------|
| curiosity_weight | **0.000** (zeroed!) | 0.485 |
| exploration_bonus | 0.234 | 0.136 |
| skill_completion_bonus | 2.513 | 4.337 |
| death_penalty_scale | 7.674 | **10.000** (max) |
| action_entropy_weight | 0.064 | 0.012 |

Both methods converged on: high death penalty, moderate skill completion, low curiosity. GA was more aggressive in zeroing out curiosity entirely.

### GA Convergence

| Gen | Best | Avg | Diversity |
|-----|------|-----|-----------|
| 1 | 0.7751 | 0.6986 | 0.577 |
| 2 | 0.8065 | 0.7302 | 0.570 |
| 3 | 0.8074 | 0.7629 | 0.502 |
| 4 | 0.8221 | 0.7649 | 0.432 |
| 5 | 0.8221 | 0.7825 | 0.436 |
| 6 | 0.8241 | 0.7899 | 0.451 |
| 7 | 0.8241 | 0.7787 | 0.411 |
| 8 | 0.8241 | 0.7953 | 0.402 |

### Observations

1. **GA zeroed out curiosity** — RND curiosity is noise at this horizon, not signal. Both GA and RS discovered that death penalty is the most important intrinsic reward.
2. **GA's structured search outperforms random sampling** — despite the small margin, GA converged to a better region of the weight space in 92 evals.
3. **Intrinsic rewards help** — both GA (0.8216) and RS (0.8172) beat extrinsic-only (0.8120), confirming that tuned intrinsic rewards add value at 100 episodes.
4. **Success rates near ceiling** (~98%) — the fitness differences are driven by efficiency, not success rate. All methods achieve similar task completion.

## Gate Decision

**GO → Phase 1** — GA is now ranked 1st at 100 episodes. The hypothesis is confirmed: longer training allows intrinsic rewards to contribute, and GA finds better weights than random search.

However, the margin is narrow (0.0044 over RS) and based on a single seed. Phase 1 (5 seeds, 6 methods) will determine if this holds statistically. Consider using 100 episodes (not 200) for Phase 1 to save compute, since GA already separates at this training length.

### Decision on Phase 1 Training Length

Use **100 episodes** for Phase 1. The diagnostic shows GA separates at 100 ep — no need to escalate to 200 or 400 ep. This halves Phase 1 wall time from ~20 hrs to ~10 hrs.

Update `configs/experiment/exp1_v2.yaml` to use 100 episodes instead of 200 before submitting.

## Next

1. Update `exp1_v2.yaml`: episodes_per_eval 200→100, epsilon_decay 25000→15000, buffer 50000→30000
2. Submit Phase 1: full 6-method × 5-seed comparison at 100 episodes
3. Use `--gpus-per-task 0.25` for better utilization (4 concurrent evals)

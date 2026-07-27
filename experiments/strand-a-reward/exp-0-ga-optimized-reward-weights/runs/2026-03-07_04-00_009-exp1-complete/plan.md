# GA-Optimized Reward Weights Experiment Campaign — Current Plan

## Status as of 2026-03-07

- **Phase 0**: Completed — cluster setup, smoke test passed (GA gen 1 fitness 0.7999)
- **Phase 1**: **Completed** — all 30 runs done. GA ranks 4th of 6. Gate 1: STOP/PIVOT.
- **Phase 2-5**: Not started — contingent on pivot decision

## Exp 1 Results Summary

| Rank | Method | Mean ± Std |
|------|--------|-----------|
| 1 | Bayesian Opt | 0.8289 ± 0.0027 |
| 2 | Random Search | 0.8193 ± 0.0042 |
| 3 | Extrinsic-only | 0.8133 ± 0.0141 |
| 4 | GA | 0.8029 ± 0.0098 |
| 5 | Hand-tuned | 0.5992 ± 0.1244 |
| 6 | Uniform | 0.5362 ± 0.0729 |

Omnibus: H=25.26, p=0.000124 (significant). Pairwise corrected p-values cannot reach p<0.05 with n=5 (Holm-Bonferroni floor is 0.1190).

## Cluster Setup

| Machine | Role | GPU |
|---------|------|-----|
| Mac Studio (192.168.1.240) | Ray head node | None — never run training here |
| worker-0 (ivantha-ryzen.local) | Ray worker | RTX 3090 (24 GB VRAM) |

### Commands to Start Cluster

```bash
# Head node (Mac)
cd /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp
uv run ray start --head --port=6380 --dashboard-host=0.0.0.0 --dashboard-port=8265 --num-gpus=0 --node-ip-address=192.168.1.240

# Worker-0
ssh worker-0 "cd /home/ivantha/projects/ga-optimized-reward-weights-exp && JAX_PLATFORM_NAME=cpu .venv/bin/ray start --address=192.168.1.240:6380 --num-gpus=1"
```

### Submit Command

```bash
cd /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp1_comparison.py --ray --gpus-per-task 0.5
```

### Ray Packaging Gotcha

`tmp/` is in `.gitignore`, so `ray job submit --working-dir .` excludes cached results. To resume with cached results via Ray:
1. Temporarily remove `tmp/` from `.gitignore`
2. Submit the job
3. Restore `.gitignore`

Or run without `--ray` flag for local execution (but worker must have `src/` available).

## Publication Criteria

- Kruskal-Wallis omnibus p < 0.05 (**MET**: p=0.000124)
- Pairwise Wilcoxon p < 0.05 (Holm-Bonferroni corrected) for GA vs each baseline (**NOT MET**: n=5 too small)
- Cohen's d > 0.5 (medium effect) for GA vs strongest optimizer baseline (**NOT MET**: GA loses to BO, RS, and extrinsic-only)
- BCa bootstrap CIs that exclude zero (**NOT MET**: GA CIs overlap with RS and extrinsic-only)
- Results consistent across 5+ seeds (**MET**: results are consistent, but consistently show GA loses)

**Current assessment**: Publication criteria NOT met for a GA-superiority claim. Need to pivot.

---

## Gate 1 Decision: STOP / PIVOT

GA does not beat any optimizer baseline. Options:

### Option A: Pivot to Exp 5 — Scaling Study

Test whether GA advantage emerges at different compute budgets (more training episodes per eval, more generations). The hypothesis: GA may outperform at longer horizons where intrinsic rewards become more important.

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp5_scaling.py --ray --gpus-per-task 0.5
```

### Option B: Redesign GA

- Increase generations from 8 to 30+
- Increase population from 12 to 20+
- Increase training per evaluation from 50 to 200+ episodes
- Different fitness function (success-only instead of balanced)

### Option C: Reframe Narrative

Change thesis from "GA is best" to comparative study:
- "How do different optimization methods compare for reward weight tuning?"
- GA's advantage: parallelizable, interpretable population dynamics
- BO's advantage: sample-efficient sequential optimization
- Document the negative result honestly

### Option D: Increase Seeds to 10

Add seeds [2024, 7, 314, 999, 12345] to get n=10 per group. This enables corrected pairwise significance but won't change the ranking (effect sizes are too large in the wrong direction).

---

## Remaining Phases (if pivoting)

### Phase 2: Exp 7 — Fitness Function Ablation (~12h probe)

Still potentially valuable — if a different fitness function dramatically improves GA performance, it could justify re-running Exp 1 with the better fitness function.

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp7_fitness.py --ray --gpus-per-task 0.5
```

### Phase 3: Exp 3 — Operator Ablation (~16h probe)

Lower priority now — optimizing GA operators is moot if GA fundamentally underperforms.

### Phase 4: Selective Depth Experiments

| Priority | Experiment | Rationale (updated) |
|----------|-----------|---------------------|
| 1 | **Exp 5: Scaling** | Critical — tests if GA advantage emerges at higher compute |
| 2 | Exp 6: Transfer | Still cheap and interesting regardless of GA rank |
| 3 | Exp 7: Fitness | Could unlock GA improvement |
| 4 | Exp 4: Gene Sensitivity | Mechanistic insight still valuable for thesis |
| 5 | Exp 3: Operators | Skip unless GA is competitive after other pivots |
| 6 | Exp 2: Hyperparameters | Skip |

### Phase 5: Final Analysis & Write-up

```bash
cd /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp
.venv/bin/python scripts/analyze_results.py --results-dir tmp --figures-dir tmp/figures
```

---

## Contingency Plans

- **GA doesn't beat BO** (CURRENT): Reframe around GA's parallelizability and reliability. Run Exp 5 to show GA advantage at low budgets.
- **High variance across seeds**: Increase to 10 seeds (add seeds 2024, 7, 314, 999, 12345).
- **Compute budget tight**: Cut Exp 2 entirely, reduce Exp 4 to single-gene only.
- **Pipeline errors on Ray**: Fall back to local execution without `--ray` flag.

## Critical Files

- `scripts/run_exp1_comparison.py` — Core comparison script
- `scripts/analyze_results.py` — Statistical analysis & figures
- `configs/experiment/exp1_main_comparison.yaml` — Exp 1 config
- `src/training/runner.py` — ExperimentRunner with resumability
- `src/analysis/statistics.py` — Kruskal-Wallis, Wilcoxon, Cohen's d, BCa bootstrap
- `src/training/ray_evaluator.py` — Ray distributed evaluation

## Completed Runs

| Run | Directory | Status |
|-----|-----------|--------|
| 007 | `runs/2026-03-06_12-35_007-exp1-smoke-test/` | completed |
| 008 | `runs/2026-03-06_12-46_008-exp1-partial/` | superseded by 009 |
| 009 | `runs/2026-03-07_04-00_009-exp1-complete/` | completed |

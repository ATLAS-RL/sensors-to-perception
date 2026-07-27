# GA-Optimized Reward Weights Experiment Campaign — Current Plan

## Status as of 2026-03-06

- **Phase 0**: Completed — cluster setup, smoke test passed (GA gen 1 fitness 0.7999)
- **Phase 1**: Partial — GA and Random Search complete, BO/fixed methods pending
- **Phase 2-5**: Not started

## Cluster Setup

| Machine | Role | GPU |
|---------|------|-----|
| Mac Studio (192.168.1.240) | Ray head node | None — never run training here |
| worker-0 (ivantha-ryzen.local) | Ray worker | RTX 3090 (24 GB VRAM) |

### Environment Fixes Applied This Session

1. Added `opencv-python-headless>=4.5.0` to `pyproject.toml`
2. Recreated local `.venv` with Python 3.11.13 (cluster requires exact match)
3. Installed `ray[default]` via `--extra distributed` in local venv
4. On worker-0: recreated `.venv` with Python 3.11.13, installed `--extra distributed`
5. Restarted Ray worker from `ga-optimized-reward-weights-exp` directory (was `psd-exp`)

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

## Publication Criteria

- Kruskal-Wallis omnibus p < 0.05
- Pairwise Wilcoxon p < 0.05 (Holm-Bonferroni corrected) for GA vs each baseline
- Cohen's d > 0.5 (medium effect) for GA vs strongest optimizer baseline
- BCa bootstrap CIs that exclude zero
- Results consistent across 5+ seeds

---

## Phase 1: Exp 1 — Main Comparison (IN PROGRESS)

**6 methods × 5 seeds = 30 runs**

### Completed (10/30 runs)

| Method | Mean ± Std | Seeds Done |
|--------|-----------|------------|
| GA | 0.8029 ± 0.0088 | 5/5 |
| Random Search | 0.8193 ± 0.0037 | 5/5 |
| Bayesian Opt | — | 0/5 |
| Hand-tuned | — | 0/5 |
| Uniform | — | 0/5 |
| Extrinsic-only | — | 0/5 |

### To Resume

Resubmit the same command — the runner skips completed seeds automatically. The results are cached in `tmp/exp1/ga/` and `tmp/exp1/random_search/`.

**Note**: When running via Ray, results are written to the Ray working directory, not the local `tmp/`. The completed results have been copied to the local `tmp/exp1/` directory. On resume via Ray, the runner may not see the local results (it reads from its own working directory). Options:
1. Copy `tmp/exp1/` into the Ray cache before resubmitting
2. Run without `--ray` flag for remaining methods (simpler, uses local dirs directly)

### Remaining Work (~6-7 GPU-hours)

1. Bayesian Optimization: 5 seeds × 92 trials each (~5h)
2. Hand-tuned: 5 seeds × 1 eval each (~25 min)
3. Uniform: 5 seeds × 1 eval each (~25 min)
4. Extrinsic-only: 5 seeds × 1 eval each (~25 min)

### Gate 1 Decision (after all 30 runs)

| Outcome | Action |
|---------|--------|
| GA beats all baselines (p<0.05, d>0.5) | **GO** to Phase 2 |
| GA beats RS but not BO | **PIVOT** — focus on Exp 5 (scaling) |
| GA doesn't beat any optimizer | **STOP** — redesign GA or reframe narrative |
| High variance (d<0.5) | **PIVOT** — increase to 10 seeds |

### Early Concern

Random Search currently beats GA (0.8193 vs 0.8029). If this holds and BO also beats GA, this maps to the "STOP/PIVOT" contingency. Possible reframing:
- GA's value is **reliability** (low variance across population) not peak performance
- GA may show advantage at **lower compute budgets** (Exp 5 scaling study)
- The fitness landscape may be too flat at 50 episodes for GA's selection pressure

---

## Phase 2: Exp 7 — Fitness Function Ablation (~12h probe)

**5 fitness functions × 1 seed first, then 5 seeds if warranted**

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp7_fitness.py --ray --gpus-per-task 0.5
```

Fitness functions:
- Balanced: 0.4×success + 0.3×efficiency + 0.3×reward (default)
- Success-only: 1.0×success
- Reward-only: 1.0×reward
- Success-heavy: 0.7×success + 0.15×efficiency + 0.15×reward
- Efficiency-heavy: 0.15×success + 0.7×efficiency + 0.15×reward

**Gate 2**: GO if balanced fitness is best or tied. PIVOT if a different fitness function is clearly superior.

## Phase 3: Exp 3 — Operator Ablation (~16h probe)

**7 operator configs × 1 seed first, then 5 seeds if warranted**

```bash
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp3_operators.py --ray --gpus-per-task 0.5
```

Operator combinations: tournament/roulette/rank selection × uniform/one-point/blend crossover × gaussian/polynomial/adaptive mutation.

## Phase 4: Selective Depth Experiments

| Priority | Experiment | Runs | GPU-hours | Rationale |
|----------|-----------|------|-----------|-----------|
| 1 | Exp 6: Transfer | 45 | ~8 | Tests generalizability |
| 2 | Exp 5: Scaling | 75 | ~100 | Shows where GA advantage emerges vs budget |
| 3 | Exp 4: Gene Sensitivity | 25-75 | ~40-110 | Mechanistic insight |
| 4 | Exp 2: Hyperparameters | 30-60 | ~90-180 | Robustness check (skip if time-constrained) |

## Phase 5: Final Analysis & Write-up

```bash
cd /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp
.venv/bin/python scripts/analyze_results.py --results-dir tmp --figures-dir tmp/figures
```

---

## Contingency Plans

- **GA doesn't beat BO**: Reframe around GA's parallelizability and reliability. Run Exp 5 to show GA advantage at low budgets.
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

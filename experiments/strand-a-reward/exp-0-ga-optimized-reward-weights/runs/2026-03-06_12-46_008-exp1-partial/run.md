# Exp 1 Main Comparison — Partial (GA + Random Search complete)

| Field   | Value |
|---------|-------|
| Date    | 2026-03-06 |
| Project | ga-optimized-reward-weights-exp |
| Status  | partial |

## Why

Full 6-method × 5-seed main comparison to test whether GA-optimized reward weights outperform baselines under equal compute budget (~92 evaluations each). This is the core experiment for the thesis.

## What Changed

From smoke test (run 007):
- No code changes — same pipeline validated in smoke test
- Clean start with all corrupted cache cleared

## Command

```
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp1_comparison.py --ray --gpus-per-task 0.5
```

- **Job ID**: `raysubmit_1WNgXe81sn7nWyz8`
- **Raw results**: `tmp/exp1/<method>/seed_<N>/results.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Conditions | 6 (GA, Random Search, Bayesian Opt, Hand-tuned, Uniform, Extrinsic-only) |
| Seeds | 5 [42, 123, 456, 789, 1337] |
| Episodes per eval | 50 |
| Eval episodes | 80 |
| Max steps/episode | 500 |
| GPUs per task | 0.5 |
| GA config | pop=12, elite=2, gen=8, cx=0.7, mut=0.3, sigma=0.1 |
| RS/BO evaluations | 92 |

## Results

### Completed Methods

| Method | Seed 42 | Seed 123 | Seed 456 | Seed 789 | Seed 1337 | Mean ± Std |
|--------|---------|----------|----------|----------|-----------|------------|
| **GA** | 0.7879 | 0.8039 | 0.8080 | 0.8004 | 0.8142 | **0.8029 ± 0.0088** |
| **Random Search** | 0.8188 | 0.8258 | 0.8189 | 0.8189 | 0.8142 | **0.8193 ± 0.0037** |

### Not Yet Run
- Bayesian Optimization (BO seed 42 was in progress at ~step 9/92 when stopped — no result saved)
- Hand-tuned (fixed weights)
- Uniform (fixed weights)
- Extrinsic-only (fixed weights)

### GA Convergence (seed 42, representative)

| Gen | Best | Avg | Diversity |
|-----|------|-----|-----------|
| 1 | 0.7999 | 0.7032 | 0.5785 |
| 2 | 0.8151 | 0.7175 | 0.4104 |
| 3 | 0.8151 | 0.7490 | 0.4596 |
| 4 | 0.8171 | 0.7283 | 0.4725 |
| 5 | 0.8200 | 0.7563 | 0.4742 |
| 6 | 0.8247 | 0.8067 | 0.3343 |
| 7 | 0.8247 | 0.8057 | 0.2578 |
| 8 | 0.8247 | 0.8037 | 0.3070 |

### Preliminary Analysis

**Random Search beats GA** (0.8193 vs 0.8029) with lower variance (0.0037 vs 0.0088). This is the opposite of the hypothesis.

Possible explanations:
1. **Equal compute budget (92 evals)** — with only 8 generations at pop=12, the GA doesn't have enough evolutionary pressure. RS explores freely while GA "wastes" evaluations on offspring near already-good solutions.
2. **Flat fitness landscape** — if many weight combinations yield similar performance, structured search (GA) has no advantage over random sampling.
3. **Short training (50 episodes)** — evaluation noise may be too high for GA's selection pressure to differentiate good from mediocre chromosomes.

**Gate**: Pending — need BO and fixed-weight baselines before making Gate 1 decision. If BO also beats GA, this maps to the contingency plan: *"GA doesn't beat any optimizer → STOP or PIVOT"*.

## Resuming

To resume this experiment, simply resubmit the same command:
```
cd /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python scripts/run_exp1_comparison.py --ray --gpus-per-task 0.5
```

The runner will automatically skip GA and Random Search (results cached in `tmp/exp1/`) and continue with Bayesian Opt, then the fixed-weight methods.

**Important**: The results are saved in the local `tmp/exp1/` directory. Make sure the Ray job's working directory picks them up. If the Ray working directory is isolated, you may need to copy `tmp/exp1/` into the Ray cache first. Alternatively, run without `--ray` to use local execution:
```
cd /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp
DEVICE=cuda .venv/bin/python scripts/run_exp1_comparison.py --gpus-per-task 0.5
```

## Next

1. Complete remaining 4 methods (BO, Hand-tuned, Uniform, Extrinsic-only)
2. Run `analyze_results.py --experiments 1` for full statistical analysis
3. Make Gate 1 decision based on complete results

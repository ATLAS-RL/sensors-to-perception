# Resume Exp1 v2 — GA Reward Weight Comparison (100 Episodes)

| Field   | Value |
|---------|-------|
| Date    | 2026-03-09 |
| Project | ga-optimized-reward-weights-exp |
| Status  | partial |
| Parent  | 011-phase1-exp1v2-100ep |

## Why

Run 011 crashed mid-run (head node raylet crash from resource contention). Only GA seeds 42 and 123 completed. Resuming to complete the remaining 28 of 30 evaluations.

## Completed (from run 011)

| Method | Seed | Optimization Best | Re-eval Score |
|--------|------|-------------------|---------------|
| GA | 42 | 0.8193 | 0.7475 |
| GA | 123 | 0.8132 | 0.7268 |

## Remaining Work

The resumable runner will skip seeds with existing `results.json` and process:
- GA: seeds 456, 789, 1337
- Random Search: all 5 seeds (42, 123, 456, 789, 1337)
- Bayesian Optimization: all 5 seeds
- Hand-tuned: all 5 seeds
- Uniform: all 5 seeds
- Extrinsic-only: all 5 seeds

Total: 28 evaluations remaining.

## Command

```
cd /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp
RAY_ADDRESS=192.168.1.240:6380 .venv/bin/ray job submit --no-wait --working-dir . \
  -- /Users/ivantha/workspace/atlas-rl/ga-optimized-reward-weights-exp/.venv/bin/python \
  scripts/run_exp1_v2.py --ray --gpus-per-task 0.25
```

- **Job ID (stopped)**: `raysubmit_TKYsTS5cfTE7PYk9` — stopped to apply parallelization
- **Job ID (stopped)**: `raysubmit_79xZjcpfPK6akygS` — stopped to pin to worker-0
- **Job ID (current)**: `raysubmit_aYxYWh8FzK36L2bi` — batch-parallel, pinned to worker-0
- **Raw results**: `tmp/exp1_v2/<method>/seed_<N>/results.json`

## What Changed (Parallelization)

Batch-parallel chromosome evaluation to fully utilize the 2-GPU cluster:

- **`evolution.py`**: `evaluate_population()` now detects `evaluate_batch` on the evaluator and submits all unevaluated chromosomes (10 per gen) as a single batch.
- **`random_search.py`**: Generates all 92 chromosomes upfront and evaluates them in one `evaluate_batch()` call.
- **`ray_evaluator.py`**: `evaluate_batch()` now uses `ray.wait()` for streaming completion + progress logging.
- **Bayesian Opt**: Left sequential (TPE needs feedback from each trial to suggest the next).

Expected speedup: GA ~10x per generation (10 evals in parallel vs 1), RS ~8-12x (92 evals queued, 8 GPU slots).

## Configuration

Same as run 011. See that entry for full configuration table.

## Verification

- Ray dashboard: http://192.168.1.240:8265
- GPU monitoring: `ssh -t ivantha-worker-0 "watch -n 5 nvidia-smi"`
- Progress: `find tmp/exp1_v2 -name "results.json" -path "*/seed_*/*" | wc -l` (target: 30, starting at: 2)

## Progress Log

| Timestamp | Event | Notes |
|-----------|-------|-------|
| 06:22 | Run entry created | 2/30 seeds cached from run 011 |
| 06:22 | Job submitted | `raysubmit_TKYsTS5cfTE7PYk9` |
| 06:35 | Job stopped | Stopped to apply batch-parallel evaluation changes |
| 06:36 | Code updated | Parallelized GA population eval + RS batch eval via `evaluate_batch()` |
| 06:36 | Job resubmitted | `raysubmit_79xZjcpfPK6akygS` — with batch parallelism |
| 06:54 | Job stopped | Tasks were split across workers; user wants worker-0 only |
| 06:56 | Code updated | Added `--node-ip` flag with `NodeAffinitySchedulingStrategy` |
| 06:56 | Job resubmitted | `raysubmit_aYxYWh8FzK36L2bi` — pinned to worker-0 (192.168.1.134) |

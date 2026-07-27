# Phase 0 smoke on worker-1 — first end-to-end CUDA run

| Field   | Value |
|---------|-------|
| Date    | 2026-04-18 |
| Project | exp-5-reward-sensory-coevolution |
| Status  | completed |
| Worker  | ivantha-worker-1 |

## Why

Phase 0 gate. Before committing to the ~115 GPU-h Phase 1 campaign, prove the entire pipeline works on real Craftax + CUDA:

1. `random_search` on the 18-D joint space with a tiny budget (4 evals) finishes without NaNs.
2. `CoevolutionEvaluator` can: decode `x`, build a wrapped Craftax env, auto-advance progress, train a DDQN, evaluate, return a valid `FitnessResult`.
3. `results.json` and WandB logs are produced with the expected shape.

Two sub-runs:

- **Run A (pipeline smoke).** `random_search × seed=42 × budget=4 × training_episodes=10 × eval_episodes=5` — under 5 minutes on CUDA. Checks the full joint pipeline.
- **Run B (sanity reproduction).** `extrinsic_only × seed=42 × training_episodes=100 × eval_episodes=80` at `--space joint` with `full_perception` schedule. Should reproduce exp-1's Phase 1 `extrinsic_only × seed=42` fitness within ±0.02 — confirms the joint pipeline does not perturb the reward-only axis.

## What Changed

- New repo `ATLAS-RL/exp-5-reward-sensory-coevolution` (4 commits on main: initial scaffold → design spaces → optimizer-layer rewrite → CoevolutionEvaluator).
- Worker-1 bootstrapped: rsync of exp-5 + exp-0 to `/home/ivantha/projects/`, `uv sync --all-extras`, 49/49 tests pass.
- GPU: RTX 3090, 23.7 GB free of 24.5 GB.

## Command

```bash
# Run A: pipeline smoke
python ../scripts/dispatch.py --project exp-5-reward-sensory-coevolution \
    --workers ivantha-worker-1 --max-per-worker 1 \
    -- uv run python scripts/run_phase0_single.py \
       --method random_search --seed 42 --env craftax --space joint \
       --budget 4 --training-episodes 10 --eval-episodes 5 --max-steps 500 \
       --device cuda --output-dir tmp/phase0-smoke \
       --wandb --wandb-tags phase0-smoke,worker-1

# Run B: sanity reproduction (extrinsic-only under full_perception schedule)
python ../scripts/dispatch.py --project exp-5-reward-sensory-coevolution \
    --workers ivantha-worker-1 --max-per-worker 1 \
    -- uv run python scripts/run_phase0_single.py \
       --method extrinsic_only --seed 42 --env craftax --space joint \
       --training-episodes 100 --eval-episodes 80 --max-steps 500 \
       --device cuda --output-dir tmp/phase0-sanity \
       --wandb --wandb-tags phase0-sanity,worker-1
```

## Configuration

| Parameter | Run A | Run B |
|-----------|-------|-------|
| Method | random_search | extrinsic_only |
| Budget | 4 | 1 |
| Training episodes | 10 | 100 |
| Eval episodes | 5 | 80 |
| Max steps | 500 | 500 |
| Device | cuda | cuda |
| Space | joint (18-D) | joint (18-D, fixed extrinsic + full_perception) |

## Results

**Run A (pipeline smoke).** `random_search × seed=42 × budget=4` on the 18-D joint space.

| Metric | Value |
|--------|-------|
| best_fitness | 0.8176 |
| n_evaluations | 4 |
| wall_time | 31.9 s |
| success_rate (best) | 1.0000 |
| efficiency | 0.8836 |
| average_reward (normalized) | 0.5085 |

No NaNs. Per-eval wall time ≈ 8 s on CUDA (well below our 55-s budget estimate for Phase 1, which will use longer training_episodes=100).

**Run B (sanity reproduction).** `extrinsic_only × seed=42` on joint space with `full_perception` sensors.

| Metric | Value |
|--------|-------|
| best_fitness | 0.7968 |
| wall_time | 55.7 s |
| success_rate | 0.9375 |
| efficiency | 0.8851 |
| average_reward (normalized) | 0.5209 |
| best_x (reward) | [0, 0, 0, 0, 0] ✓ extrinsic only |
| best_x (sensory[:5]) | [0, 0, 0.5, 1, 1] ✓ full_perception encoding |

**Comparison to exp-1 Phase 1 seed=42 `extrinsic_only`:**

| Source | fitness | Δ |
|--------|---------|---|
| exp-1/tmp/phase1-full/extrinsic_only/seed_0042 | 0.8030 | — |
| **exp-5 Run B (this run)** | **0.7968** | **−0.0062** |

Delta = 0.0062, **well within the ±0.02 acceptance threshold**. The joint-pipeline + AutoProgressDevelopmentalWrapper + CoevolutionEvaluator does not measurably perturb the reward-only axis when sensors are held at full fidelity. Phase 0 sanity reproduction **passes**.

## Next

- **Gate cleared.** Proceed to Task P1.1 (adapt Phase 1 campaign runner) and P1.2 (full Phase 1 dispatch).
- WandB runs archived under https://wandb.ai/ivantha/exp-5-reward-sensory-coevolution.
- Also note: `scripts/run_campaign.py` and `scripts/reevaluate*.py` were copied from exp-1 verbatim and still use the old chromosome contract; they will be rewritten in Task P1.1 before Phase 1 dispatch.

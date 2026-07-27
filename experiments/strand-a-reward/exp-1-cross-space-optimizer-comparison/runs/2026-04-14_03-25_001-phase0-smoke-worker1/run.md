# Phase 0 smoke — all 7 optimizers on Craftax, worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-04-14 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090, 24 GB) |

## Why

Phase 0 exit gate per `PLAN.md` §Phase 0: confirm all implemented optimizers run end-to-end on Craftax-Classic with `JAX_PLATFORM_NAME=cpu` on worker-1. This is the **pilot** stage (~15 min per knowledge-base gate convention) — before scaling to Phase 1 confirmation runs at n=10 seeds. Specifically validates:

1. exp-1's path dependency on `exp-0-ga-optimized-reward-weights/` resolves correctly on the shared CIFS mount (`/mac/workspace/...` from worker-1's perspective).
2. The unified `optimize(eval_fn, space, budget, seed)` interface works for GA, RS, BO, CMA-ES, and three fixed-method baselines.
3. pycma-based CMA-ES (new, not in exp-0) integrates cleanly with exp-0's `FitnessResult` chromosome encoding.
4. `scripts/run_phase0_single.py` produces the expected `tmp/<output>/<method>/seed_XXXX/results.json` tree.

**PBT is deferred** per PLAN.md §10 risk table and §Tier-1/2/3 cut-points (integration complexity; defer to Phase 2+).

## What Changed

- New repo `exp-1-cross-space-optimizer-comparison/` scaffolded from scratch (initial commit).
- Added `exp-0-ga-optimized-reward-weights/` as editable path dependency in `pyproject.toml` (`uv add --editable`), and `cma>=3.3.0` (pycma) for CMA-ES.
- Renamed package root `src/` → `exp1/` to avoid conflict with exp-0's `src/`.
- Implemented `exp1.baselines.{ga,random_search,bayesian_opt,cma_es,extrinsic_only,uniform,hand_tuned}` — each with unified `optimize(eval_fn, space, budget, seed)` returning `OptimizerResult`.
- Implemented `exp1.design_spaces.reward_weights.RewardWeightSpace` (thin wrapper over exp-0's chromosome).
- Implemented `exp1.evaluation.mock.MockEvaluator` for local smoke + `exp1.evaluation.craftax.CraftaxEvaluator` (re-export of exp-0's `FitnessEvaluator`).
- Local smoke on MockEvaluator with budget=8 confirmed all 7 optimizers produce `results.json` and meet `pytest tests/` gate.

See `diff.patch` for the full code changes.

## Command

From Mac:

```bash
ssh worker-1 -t tmux new -A -s exp1-phase0 \
  "cd /mac/workspace/exp-1-cross-space-optimizer-comparison && \
   ENV=craftax BUDGET=12 SEED=42 TRAINING_EPISODES=5 EVAL_EPISODES=3 MAX_STEPS=200 \
   OUTPUT_DIR=tmp/phase0-smoke DEVICE=cuda \
   bash scripts/run_phase0_all.sh 2>&1 | tee runs/2026-04-14_03-25_001-phase0-smoke-worker1/dispatch.log"
```

- **Raw results**: `tmp/phase0-smoke/<method>/seed_0042/results.json`

## Configuration

| Parameter | Value |
|-----------|-------|
| Methods | ga, random_search, bayesian_opt, cma_es, extrinsic_only, uniform, hand_tuned |
| Seeds | [42] |
| Design space | reward_weights (5-gene continuous) |
| Environment | Craftax-Classic (`variant=classic`) |
| Budget (search methods) | 12 evaluations |
| Budget (fixed methods) | 1 evaluation |
| Training episodes per eval | 5 |
| Eval episodes per eval | 3 |
| Max steps per episode | 200 |
| JAX_PLATFORM_NAME | cpu (Craftax on CPU; PyTorch on CUDA) |
| Max per worker | 1 (sequential; pilot-scale smoke) |
| WandB | disabled for this smoke (enabled from Phase 1 onward) |

## Results

All 7 optimizers completed on worker-1. Git SHA `9181004c0`, hostname `ivantha-worker-1`. Total wall time ~125 s (≈3 min). No crashes.

| Method | Best fitness | n_evals | Wall (s) |
|--------|-------------:|--------:|---------:|
| random_search  | 0.8291 | 12 | 25.5 |
| cma_es         | 0.7634 | 12 | 25.8 |
| extrinsic_only | 0.7111 |  1 |  6.3 |
| bayesian_opt   | 0.6539 | 12 | 26.9 |
| uniform        | 0.2948 |  1 |  6.4 |
| ga             | 0.2915 | 12 | 27.9 |
| hand_tuned     | 0.2330 |  1 |  5.4 |

**Gate**: **GO** — every method produced a well-formed `results.json` with a captured `git_sha`, `hostname`, and `history` trace. CMA-ES (new pycma wrapper) ran cleanly. The exp-0 path-dep via `uv add --editable` resolved correctly on the shared CIFS mount, with JAX on CPU and PyTorch on CUDA as intended.

### Caveats (non-blocking)

- The fitness ordering is not scientifically meaningful at this scale: budget=12/pop=12 = **1 GA generation**, so GA is essentially random sampling with selection pressure. Smoke confirms pipeline, not optimizer quality.
- JAX CPU fallback is explicit (`JAX_PLATFORM_NAME=cpu`), so the "CUDA-enabled jaxlib not installed" warning is expected and correct for this setup.
- A PyTorch warning about non-writable NumPy arrays fires from `dqn_agent.py:126`; pre-existing in exp-0, unrelated to exp-1.
- WandB was intentionally disabled for this smoke; Phase 1 onward will enable per the knowledge base convention.

## Next

1. Phase 0 reproduce-Run-014 gate: single run at exp-0 Run 014 settings (`ga`, seed=42, budget=92, training_episodes=100, eval_episodes=80) to check the exp-1 GA wrapper produces fitness within 1% of exp-0's 0.7475. Expected runtime ~90 min on worker-1.
2. Enable WandB logging in `exp1.evaluation.craftax` before anything beyond Phase 0 smoke.
3. After reproduce-check: start Phase 1 confirmation (all 7 methods × 10 seeds × budget=92 × full training) per PLAN.md §Phase 1.


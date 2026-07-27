# Phase 1 sanity — 7 methods × 3 seeds at reduced scale, worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-04-14 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

**Sanity gate** per knowledge-base escalate-gradually convention (pilot → sanity → full). Smoke (Run #001) validated pipeline connectivity at budget=12/1gen. Run #002 (reproduce-check) validates GA delivers Run 014's ~0.7475 at full scale. This sanity run answers the question smoke cannot: **with a full GA generation ladder (budget=24 → 2 generations) and realistic training horizons (25 training / 20 eval episodes), is between-method fitness variance non-degenerate enough to justify the full-scale commit?**

Running 3 seeds × 7 methods in parallel with `scripts/run_campaign.py --max-concurrent 6` alongside Run #002 (single-GPU is shared, ~27× VRAM headroom per exp-0 Run 014 patterns). First runs of exp-1 with WandB enabled.

Scale rationale:
- budget=24 gives GA 2 generations (pop=12) — still small but provides mutation/crossover feedback.
- CMA-ES default popsize at d=5 is ~9, so budget=24 covers ~2.5 CMA generations.
- BO with 24 trials is within TPE's useful regime (Optuna default).
- training=25, eval=20, max_steps=300 → ~13.5k steps per chromosome eval. Roughly 1/4 of full scale — lets us finish in ~20 min instead of ~2 hrs.

## What Changed

- WandB wiring added to `scripts/run_phase0_single.py` (commit d153be8)
- New `scripts/run_campaign.py` drives parallel (method × seed) grid (commit d153be8)

No optimizer code changes since `9181004`.

## Command

```bash
ssh worker-1 -t tmux new -A -s exp1-phase1-sanity \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda \
   uv run python scripts/run_campaign.py \
     --methods ga,random_search,bayesian_opt,cma_es,extrinsic_only,uniform,hand_tuned \
     --seeds 42,123,456 \
     --env craftax --budget 24 --training-episodes 25 --eval-episodes 20 --max-steps 300 \
     --output-dir tmp/phase1-sanity --max-concurrent 6 \
     --wandb --wandb-project exp-1-cross-space-optimizer-comparison \
     --campaign-tag phase1-sanity \
     2>&1 | tee runs/2026-04-14_05-35_003-phase1-sanity/dispatch.log"
```

- **Raw results**: `tmp/phase1-sanity/<method>/seed_<NNNN>/results.json`
- **WandB**: `ivantha/exp-1-cross-space-optimizer-comparison`, tag `phase1-sanity`

## Configuration

| Parameter | Value |
|-----------|-------|
| Methods | ga, random_search, bayesian_opt, cma_es, extrinsic_only, uniform, hand_tuned |
| Seeds | [42, 123, 456] |
| Budget (search) | 24 |
| Budget (fixed) | 1 |
| Training episodes | 25 |
| Eval episodes | 20 |
| Max steps | 300 |
| Max concurrent | 6 |
| WandB project | exp-1-cross-space-optimizer-comparison |
| Concurrent with | Run #002 reproduce-check (same worker, shared GPU) |

## Results

Campaign completed in 1492 s (~25 min wall — much faster than the ~2 hr estimate, because concurrency=6 and budget=24 made search methods finish in ~12 min each). 20/21 tasks succeeded on first run; one task re-run required for RS seed=42 (intermittent WandB-on-CIFS `BlockingIOError` fixed by setting `WANDB_DIR=/tmp/wandb-local` for the re-run). All results on git `9181004`.

| Method | n | mean fitness | std | min | max |
|--------|---|-------------:|------:|------:|------:|
| **ga**            | 3 | **0.8279** | 0.0041 | 0.8253 | 0.8326 |
| bayesian_opt      | 3 | 0.8169 | 0.0062 | 0.8098 | 0.8213 |
| random_search     | 3 | 0.8140 | 0.0099 | 0.8030 | 0.8220 |
| cma_es            | 3 | 0.8091 | 0.0121 | 0.7971 | 0.8214 |
| extrinsic_only    | 3 | 0.8060 | 0.0297 | 0.7787 | 0.8375 |
| hand_tuned        | 3 | 0.6077 | 0.0988 | 0.5070 | 0.7046 |
| uniform           | 3 | 0.4595 | 0.2162 | 0.2112 | 0.6062 |

(Updated after RS seed=42 re-run at 06:28; RS added one slightly lower seed dropping its mean from 0.8194 to 0.8140, shifting RS below BO. GA still #1 by 0.011 margin.)

**Gate**: **GO** — between-method spread 0.368 (GA 0.828 vs Uniform 0.460) well above the 0.05 threshold. All 21 results landed (20 first pass, 1 re-run). GA has the tightest seed-to-seed variance (σ=0.004) of any search method.

### Headline signal (preliminary)

**GA wins at sanity scale**, inverting the Run 014 finding (where GA was worst at full scale). The four search methods (GA, RS, BO, CMA-ES) cluster within 0.02 of each other, so ordering differences at n=3 are not yet statistically decisive — but the *direction* (GA top, not bottom) is the opposite of Run 014's negative result. This is the horizon × optimizer interaction that PLAN.md §Phase 3.1 (mechanism analysis) was designed to probe, and it shows up mechanically in the sanity data. If it holds at mid (budget=48, training=50) and reverses at full (budget=96, training=100) we have a principled "GA wins when fitness noise is low relative to genotype effect" story.

### Operational notes

- WandB-on-CIFS intermittent failures (1/21) resolved by moving `WANDB_DIR` to local disk (`/tmp/wandb-local`). All future campaigns will include this in the dispatch environment.
- GPU utilization at concurrency=6: 89% peak during search methods, dropping to 13% when only fixed-method tasks run (each takes ~40 s vs ~12 min for search). Worker-1 is compute-bound on DQN forward passes + Craftax JAX-CPU stepping, not GPU-bound. Means concurrency > 6 would mostly contend on CPU cores (8-core Ryzen).
- `n_evaluations=22` for GA (not budget=24): exp-0's `EvolutionEngine` uses elite carry-over so a handful of chromosomes are cached across generations. Expected behaviour, doesn't affect fitness.

## Next

- **Mid Phase 1** (task #21, scaled down): 7 methods × 3 seeds × budget=48, training=50, eval=40, max_steps=400. Expected ~50-60 min at concurrency=6 on worker-1. Validates whether the GA lead holds at 2× the sanity horizon.
- After mid: **full Phase 1 n=5** seeds at Run 014 settings (budget=96, training=100, eval=80, max_steps=500). That's the direct-comparability test: does exp-1 reproduce Run 014's fitness ordering? ~8 hr at concurrency=6.
- If full n=5 shows a stable signal: expand to n=10 per PLAN.md publication standard.

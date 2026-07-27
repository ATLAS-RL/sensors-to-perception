# Phase 1 horizon-2x — 4th ladder point (budget=192, train=200), worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-04-15 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

**Task E (from the post-n=10 followup plan):** extend the scale ladder from 3 points (sanity b=24, mid b=48, full b=96) to 4 points by adding a 2× scaled horizon point (budget=192, train=200, eval=160, max_steps=600). Reason: the paper's central claim is *training-horizon × optimizer interaction*. Three points read as a trend; four points read as a mechanism curve. This single extension materially strengthens H1 without needing Phase 2.

Seeds reuse `[42,123,456,789,1337]` — the same first 5 seeds from the n=10 full campaign — so per-seed horizon-paired analysis (for each seed, compare best_fitness at h=100 vs h=200) is possible downstream.

## What Changed

No code changes since `b12dfbb`. `scripts/run_campaign.py` already accepts all required flags; only the CLI values differ.

## Command

```bash
ssh worker-1 -t tmux new -A -s exp1-horizon2x \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda WANDB_DIR=/tmp/wandb-local \
   uv run python scripts/run_campaign.py \
     --methods ga,random_search,bayesian_opt,cma_es,extrinsic_only,uniform,hand_tuned \
     --seeds 42,123,456,789,1337 \
     --env craftax --budget 192 --training-episodes 200 --eval-episodes 160 --max-steps 600 \
     --output-dir tmp/phase1-horizon2x --max-concurrent 6 \
     --wandb --wandb-project exp-1-cross-space-optimizer-comparison \
     --campaign-tag phase1-horizon2x-n5 \
     2>&1 | tee runs/2026-04-15_06-00_010-phase1-horizon2x/dispatch.log"
```

- **Raw results**: `tmp/phase1-horizon2x/<method>/seed_<NNNN>/results.json`
- **WandB**: tag `phase1-horizon2x-n5`, group by method

## Configuration

| Parameter | sanity (done) | mid (done) | full (done) | **horizon2x (this run)** |
|-----------|--------------:|-----------:|------------:|-------------------------:|
| Budget (search) | 24 | 48 | 96 | **192** |
| Training episodes | 25 | 50 | 100 | **200** |
| Eval episodes | 20 | 40 | 80 | **160** |
| Max steps | 300 | 400 | 500 | **600** |
| Seeds | 3 | 3 | 10 (5+5) | **5** (42,123,456,789,1337) |
| Total search tasks | 12 | 12 | 20 | **20** (5 seeds × 4 search methods) |
| Total fixed tasks | 9 | 9 | 15 | **15** (5 seeds × 3 fixed methods) |
| Env.steps per chromosome | ~13.5k | ~36k | ~90k | **~240k** |

Total tasks: 35. At ~5.8h per search task under 6-way concurrency (≈ 2× the full-scale per-chromo wall), expected wall time **~20-25h** end-to-end.

## Results

35/35 tasks completed. Campaign dispatched 2026-04-15 09:12 worker-1, last task (CMA-ES seed 1337) landed 2026-04-17 ~04:30. Total wall ~43h (search tasks ~10.9h/GA, ~12.6h/RS, ~12.5h/BO, ~7.6h/CMA-ES; fixed methods ~2 min each). One `uv.lock` CIFS flake on uniform seed 1337 (rc=2, retried successfully via direct venv invocation).

### h=200 raw optimization-phase fitness (n=5)

| Method | h=200 mean | h=100 mean | Δ |
|--------|----------:|----------:|-----:|
| BO | 0.8304 | 0.8242 | +0.006 |
| CMA-ES | 0.8277 | 0.8252 | +0.002 |
| GA | 0.8261 | 0.8173 | +0.009 |
| RS | 0.8151 | 0.8127 | +0.002 |
| Extrinsic | 0.7861 | 0.8144 | −0.028 |
| Hand-tuned | 0.7341 | 0.6001 | +0.134 |
| Uniform | 0.5915 | 0.5585 | +0.033 |

Key observations:
- All 4 search methods gain modestly at h=200 (+0.002 to +0.009), with GA gaining most.
- **Extrinsic drops −0.028**: pure extrinsic reward loses effectiveness at longer horizon.
- **Hand-tuned surges +0.134**: a sensible intrinsic+extrinsic mix benefits enormously from longer training.
- Uniform high-variance at h=200 (std 0.11 vs h=100 std 0.06).

### Winner's-curse gap comparison (h=100 vs h=200)

| Method | h=100 gap | h=200 gap | Δ |
|--------|----------:|----------:|-----:|
| GA | +0.096 | +0.071 | −0.025 (shrinks) |
| BO | +0.057 | +0.082 | +0.025 (grows) |
| RS | +0.052 | +0.083 | +0.032 (grows) |
| CMA-ES | +0.040 | +0.067 | +0.026 (grows) |
| Extrinsic | +0.002 | +0.001 | flat |
| Hand-tuned | −0.021 | +0.065 | +0.086 (sign flip) |

GA is the only search method whose winner's-curse gap reduces with longer horizon. All others grow, partially canceling their raw-fitness gains.

### Post-correction ranking at h=200

| Rank | Method | Post-correction |
|-----:|--------|----------------:|
| 1 | Extrinsic | 0.785 |
| 2 | CMA-ES | 0.763 |
| 3 | GA | 0.755 |
| 4 | BO | 0.749 |
| 5 | RS | 0.732 |
| 6 | Hand-tuned | 0.669 |
| 7 | Uniform | 0.648 |

**Extrinsic still wins post-correction at h=200**, but margin over CMA-ES narrows (0.022 vs 0.024 at h=100). GA jumps from #5→#3 thanks to its shrinking gap.

## Reeval passes (h=200)

Both winner's-curse re-evaluation passes completed:
- Pass A (offset +10000): 35/35 reevaluation.json, ~50 min at concurrency 2
- Pass B (offset +20000): 35/35 reevaluation_b.json, ~50 min at concurrency 2

See `runs/2026-04-17_02-20_013-phase1-horizon2x-reeval/` for dispatch details.

## Next

Completed — see `runs/2026-04-17_HH-MM_014-phase1-analysis-final/` for the 4-point ladder + gap robustness analysis.

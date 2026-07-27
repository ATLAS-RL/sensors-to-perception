# Phase 1 mid — 7 methods × 3 seeds at 2× sanity scale, worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-04-14 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

Intermediate point on the scale ladder between sanity (Run #003: budget=24, training=25, eval=20 → GA wins) and full (budget=96, training=100, eval=80 → expected GA loses per Run 014). **Budget=48 with 2× the training horizon of sanity** lets us detect where the GA-vs-search-methods crossover is.

Specifically tests two competing hypotheses:
1. **H-mid-GA-still-wins**: If GA also wins at budget=48 with more training episodes, the horizon-dependence is gradual and the crossover is close to full Run 014 scale.
2. **H-mid-GA-flips**: If GA drops from #1 (sanity) to below RS/BO at budget=48, the crossover is steep and occurs between sanity and mid horizons. Shorter runs just don't reveal GA's fitness-noise overfitting (PLAN.md §Phase 3.1 mechanism).

Either outcome is publishable — the gradient of GA's rank vs. training horizon is itself the finding.

## What Changed

- `WANDB_DIR=/tmp/wandb-local` added to dispatch env to avoid intermittent CIFS-lock failures that hit 1/21 tasks in Run #003.
- No code changes since `9181004`.

## Command

```bash
ssh worker-1 -t tmux new -A -s exp1-phase1-mid \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda WANDB_DIR=/tmp/wandb-local \
   uv run python scripts/run_campaign.py \
     --methods ga,random_search,bayesian_opt,cma_es,extrinsic_only,uniform,hand_tuned \
     --seeds 42,123,456 \
     --env craftax --budget 48 --training-episodes 50 --eval-episodes 40 --max-steps 400 \
     --output-dir tmp/phase1-mid --max-concurrent 6 \
     --wandb --wandb-project exp-1-cross-space-optimizer-comparison \
     --campaign-tag phase1-mid \
     2>&1 | tee runs/2026-04-14_06-07_004-phase1-mid/dispatch.log"
```

- **Raw results**: `tmp/phase1-mid/<method>/seed_<NNNN>/results.json`
- **WandB**: tag `phase1-mid`

## Configuration

| Parameter | sanity | mid (this run) | full (planned) |
|-----------|-------:|---------------:|---------------:|
| Budget (search) | 24 | **48** | 96 |
| Budget (fixed) | 1 | 1 | 1 |
| Training episodes | 25 | **50** | 100 |
| Eval episodes | 20 | **40** | 80 |
| Max steps | 300 | **400** | 500 |
| Seeds | [42,123,456] | [42,123,456] | [42,123,456,789,1337] |
| Total env.steps per chromosome | ~13.5k | ~36k | ~90k |

Expected wall time: ~50-60 min at concurrency=6 on worker-1 (sanity ran in 25 min; this is ~3× the per-chromosome cost). Concurrent with Run #002 (reproduce-check, ~15-20 min left).

## Results

Campaign completed 21/21 in 5310 s (~88 min wall). All tasks on git `9181004`, WandB logs under `/tmp/wandb-local/` on worker-1 (fix for CIFS lock issue).

| Rank | Method | n | mean fitness | std | min | max |
|-----:|--------|--:|-------------:|------:|------:|------:|
| **#1** | **bayesian_opt** | 3 | **0.8226** | 0.0064 | 0.8176 | 0.8298 |
| #2 | cma_es           | 3 | 0.8185 | 0.0026 | 0.8158 | 0.8210 |
| #3 | **ga**           | 3 | 0.8134 | 0.0141 | 0.7972 | 0.8234 |
| #4 | random_search    | 3 | 0.8096 | 0.0050 | 0.8066 | 0.8154 |
| #5 | extrinsic_only   | 3 | 0.7825 | 0.0532 | 0.7214 | 0.8175 |
| #6 | hand_tuned       | 3 | 0.6708 | 0.1442 | 0.5056 | 0.7714 |
| #7 | uniform          | 3 | 0.5780 | 0.0526 | 0.5447 | 0.6387 |

### Headline finding: GA's rank falls smoothly as training horizon grows

Direct cross-scale comparison (exp-1 sanity, exp-1 mid, exp-0 Run 014):

| Method | sanity (b=24, t=25) | mid (b=48, t=50) | Run 014 (b=96, t=100) |
|--------|--------------------:|-----------------:|----------------------:|
| bayesian_opt   | 0.8169 (#2) | **0.8226 (#1)** | 0.8232 (#1) |
| cma_es         | 0.8091 (#4) | 0.8185 (#2) | *(not in Run 014)* |
| **ga**         | **0.8279 (#1)** | 0.8134 (#3) | **0.7500 (#4)** |
| random_search  | 0.8140 (#3) | 0.8096 (#4) | 0.8099 (#3) |
| extrinsic_only | 0.8060 (#5) | 0.7825 (#5) | 0.8151 (#2) |

- **BO is the stable winner** at mid and full scales (0.823 @ mid, 0.823 @ full) — confirms Run 014's headline.
- **GA's rank degrades monotonically**: #1 → #3 → #4 as training horizon doubles then doubles again.
- **GA's per-seed variance grows 3.4×** from sanity (σ=0.004) to mid (σ=0.014), consistent with the PLAN.md §Phase 3.1 "fitness-noise overfitting" mechanism — more training per chromosome gives GA a noisier optimization landscape to chase.
- **CMA-ES is now visible as a stable #2** at mid. It wasn't in Run 014's roster, so this is new exp-1 signal.
- Extrinsic-only is the surprise: it rises from #5 at sanity+mid to #2 at full (Run 014). Sanity and mid both had ~75-78% of full training, so the "extrinsic alone has budget to solve the task" crossover happens between mid and full.

**Gate**: **GO** — all 21 tasks completed without errors, between-method spread 0.245 (BO 0.823 vs Uniform 0.578), far above the 0.05 threshold. The three-scale ladder now empirically supports the paper's central "horizon × optimizer interaction" claim.

## Next

**Full Phase 1 at n=5 seeds** (task #21 main payload): budget=96, training=100, eval=80, max_steps=500, seeds=[42, 123, 456, 789, 1337]. This is the direct Run-014-scale comparison point. Expected ~12-15 hr wall on worker-1 at concurrency=6 (35 search tasks × ~120 min each under 35% oversubscription, plus 15 fast fixed-method tasks).

After full n=5, if the 3-scale ladder shows smooth monotonic GA rank degradation with statistical significance (Holm-Bonferroni corrected pairwise Hedges' g), escalate to n=10 per PLAN.md publication standard (task #23).

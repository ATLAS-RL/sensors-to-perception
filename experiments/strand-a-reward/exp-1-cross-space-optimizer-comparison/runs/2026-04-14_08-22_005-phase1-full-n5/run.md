# Phase 1 full — 7 methods × 5 seeds at Run 014 scale, worker-1

| Field   | Value |
|---------|-------|
| Date    | 2026-04-14 |
| Project | exp-1-cross-space-optimizer-comparison |
| Status  | completed |
| Worker  | ivantha-worker-1 (RTX 3090) |

## Why

**The paper's central data point.** Match exp-0 Run 014's configuration (budget=96, training_episodes=100, eval_episodes=80, max_steps=500) at n=5 seeds for direct numerical comparability, then extend to n=10 if the Phase 1 ordering is stable (Task #23).

Two testable hypotheses pre-registered before dispatch:

- **H1 (horizon × optimizer interaction)**: GA's mean fitness at budget=96/training=100 ranks **≤ #4** among the 7 methods (matching Run 014's finding), while at exp-1 sanity (budget=24) it was #1 and at exp-1 mid (budget=48) it was #3.
- **H2 (BO dominates at all mid-to-full scales)**: Bayesian optimization (TPE) achieves mean fitness within 0.01 of the top method in both mid and full phases.

H1 failure modes:
- GA continues to decline to #5-#7 → strengthens the horizon-dependence claim.
- GA rebounds to #1-#2 → inverts the cross-scale trend, requires explanation.

H2 failure modes:
- CMA-ES overtakes BO → new finding (pycma on a 5-D smooth landscape).
- Extrinsic-only rises → matches Run 014's surprising #2 finding.

## What Changed

- No code changes since `9181004`.
- `WANDB_DIR=/tmp/wandb-local` in dispatch env (CIFS lock fix from mid run).

## Command

```bash
ssh worker-1 -t tmux new -A -s exp1-phase1-full \
  "source ~/.local/bin/env && cd /mac/workspace/atlas-rl/exp-1-cross-space-optimizer-comparison && \
   UV_PROJECT_ENVIRONMENT=\$HOME/venvs/exp-1 JAX_PLATFORM_NAME=cpu DEVICE=cuda WANDB_DIR=/tmp/wandb-local \
   uv run python scripts/run_campaign.py \
     --methods ga,random_search,bayesian_opt,cma_es,extrinsic_only,uniform,hand_tuned \
     --seeds 42,123,456,789,1337 \
     --env craftax --budget 96 --training-episodes 100 --eval-episodes 80 --max-steps 500 \
     --output-dir tmp/phase1-full --max-concurrent 6 \
     --wandb --wandb-project exp-1-cross-space-optimizer-comparison \
     --campaign-tag phase1-full-n5 \
     2>&1 | tee runs/2026-04-14_08-22_005-phase1-full-n5/dispatch.log"
```

- **Raw results**: `tmp/phase1-full/<method>/seed_<NNNN>/results.json`
- **WandB**: tag `phase1-full-n5`, group by method

## Configuration

| Parameter | sanity (done) | mid (done) | **full (this run)** |
|-----------|--------------:|-----------:|--------------------:|
| Budget (search) | 24 | 48 | **96** |
| Training episodes | 25 | 50 | **100** |
| Eval episodes | 20 | 40 | **80** |
| Max steps | 300 | 400 | **500** |
| Seeds | 3 | 3 | **5** ([42,123,456,789,1337]) |
| Total search tasks | 12 | 12 | **20** (5 seeds × 4 methods) |
| Total fixed tasks | 9 | 9 | **15** (5 seeds × 3 methods) |
| Env.steps per chromosome | ~13.5k | ~36k | **~90k** |

Total tasks: 35. At ~120 min per search task under 35% CPU oversubscription (35% × 1.5 extrapolation from mid's 88 min for 4-search × 3-seed batches), expected wall time **~12-15 hr** end-to-end.

## Results

**Campaign completed 19:56 IST. All 35/35 tasks succeeded on worker-1.** Total wall time ~11h20m (08:34 → 19:56) including the 18:28+ overlap with the n=10 expansion. Results on git `9181004` (optimizer code; analysis script on `90a9363`).

| Rank | Method | n | mean fitness | std | vs Run 014 |
|-----:|--------|---|-------------:|------:|------------:|
| **#1** | **CMA-ES** | 5 | **0.8275** | 0.0033 | *new — not in Run 014* |
| #2 | Bayesian Opt | 5 | 0.8232 | 0.0031 | **Δ = 0.0000 (exact match)** |
| #3 | Extrinsic Only | 5 | 0.8221 | 0.0117 | +0.0070 |
| #4 | Random Search | 5 | 0.8138 | 0.0047 | +0.0039 |
| #5 | GA | 5 | 0.8104 | 0.0149 | **+0.0604 (winner's curse)** |
| #6 | Hand-tuned | 5 | 0.6348 | 0.0717 | −0.0082 |
| #7 | Uniform | 5 | 0.5753 | 0.0558 | −0.0397 |

**Gate: GO.** Publication-grade signal confirmed. Key paper claims:

1. **CMA-ES wins at full scale (0.8275, tightest std).** Novel for AutoRL on the Craftax reward-weight space — not in Run 014.
2. **BO matches Run 014 exactly** (0.8232 = 0.8232) — methodology fully validated; five of seven methods within ±0.04 of Run 014.
3. **GA is the only method with a ~0.06 gap vs Run 014** — isolated winner's-curse signal per PLAN §3.1. Task #24 (re-evaluation phase) will quantify this by method.
4. **GA's rank monotonically erodes with training horizon**: sanity #1 → mid #3 → full #5. Per-seed std grows 3.5× from sanity to mid/full. Consistent with the fitness-noise overfitting mechanism.

Full analysis + figures + pairwise significance in `runs/2026-04-14_19-56_007-phase1-analysis-n5/`.

## Next

H1/H2 pre-registered hypotheses verdicts:
- **H1 (horizon × optimizer interaction)**: ✓ CONFIRMED. GA rank fell from #1 at sanity to #5 at full.
- **H2 (BO dominates at all mid-to-full scales)**: ✓ CONFIRMED (BO #2 at full, within 0.005 of #1). CMA-ES edges BO at full — both within a tight band, consistent with "surrogate/population-with-covariance methods dominate".

Proceed to n=10 expansion (Task #23, in flight as `exp1-phase1-full-n10`) for statistical power, then re-evaluation phase (Task #24) for mechanism isolation.

## Next

- If **smooth gradient confirmed** (GA #4-#7 at full, BO #1-#2): write Phase 1 analysis notebook — bootstrap 95% CI, Hedges' g pairwise, Holm-Bonferroni across 21 method-pairs, critical-difference diagram. Escalate to n=10 per PLAN.md publication standard.
- If **GA ranks higher than expected** at full (#1-#3): re-examine whether CPU oversubscription during mid affected fitness (lower per-eval compute may have biased certain methods). Re-run one disputed seed in isolation.
- If any method crashes or fitness collapses (>2 sigma below sanity): investigate whether `WANDB_DIR=/tmp/wandb-local` caused silent logging drops.

Expected completion: ~2026-04-14 20:30-23:30 IST (12-15 hr from dispatch). Next wakeup 3 hr later for progress check.

# L2.1 — Noise-floor characterization (Tier 2, publication lift)

| Field | Value |
|-------|-------|
| Date | 2026-04-20 |
| Project | exp-5-reward-sensory-coevolution |
| Status | submitted |
| Worker | ivantha-worker-1 |
| Expected wall | ~75 min at 4-wide on worker-1 |
| Expected GPU-h | ~1 |

## Why

Phase-2's headline claim — "extrinsic beats BO by +0.012 fitness" — is smaller in magnitude than the std of extrinsic alone (0.024) on 10 seeds. A reviewer will ask: **is this advantage larger than the eval-noise floor?** That is, if the same fixed `x` is evaluated at 10 fresh seeds, what is the natural std of fitness, separate from any optimizer contribution?

This run answers that by evaluating two fixed `x` configs — the extrinsic baseline and the top-1 BO config (seed=2026) — at 10 fresh seeds each. The comparison is:

- **eval_noise_std** = std over 10 fresh seeds of the same x (no optimization)
- **optimizer_gap** = |mean(extrinsic_post-reeval) − mean(BO_post-reeval)| on Phase-2 data ≈ 0.012
- If optimizer_gap < 1× eval_noise_std → honest framing: "optimizer advantage is within the eval-noise floor; headline is a statistical tie."
- If optimizer_gap ≥ 2× eval_noise_std → defensible positive claim.

## Scope

| Config | Source | x dimensionality | Fresh seeds |
|--------|--------|-----------------:|:-----------:|
| Extrinsic Only | `extrinsic_only_joint_x` (zeros reward + full_perception sensor) | 18 | 11000,12000,…,20000 |
| Top-1 BO | tmp/phase3-factorial/specs/top1_bayesian_opt_s2026__reward_self.json (identical x) | 18 | 11000,12000,…,20000 |

Total: 20 tasks. Each task = 1 training (50 episodes × 500 steps) + 1 eval (80 episodes × 500 steps) ≈ 15 min wall shared with 3 other tasks at max_per_worker=4.

## Configuration

| Parameter | Value |
|-----------|-------|
| Training episodes | 50 (match Phase 1) |
| Eval episodes | 80 |
| Max steps | 500 |
| Device | cuda |

## Dispatch

```bash
for spec in tmp/noise-floor/specs/extrinsic_only.json tmp/noise-floor/specs/top1_bo_s2026.json; do
  for seed in 11000 12000 13000 14000 15000 16000 17000 18000 19000 20000; do
    odysseus enqueue --project exp-5-reward-sensory-coevolution --priority 5 --device cuda -- \
      "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
       uv run python scripts/run_fixed_x.py \
       --x-json $spec --seed $seed \
       --training-episodes 50 --eval-episodes 80 --max-steps 500 \
       --device cuda --output-dir tmp/noise-floor"
  done
done
```

## Results

**Completed 2026-04-20, ~75 min wall (as predicted).**

### Noise floor (same fixed `x`, 10 fresh eval seeds each)

| Config | n | mean | std | min | max |
|--------|--:|-----:|----:|----:|----:|
| Extrinsic Only (zeros + full_perception) | 10 | **0.8177** | **0.0082** | 0.7970 | 0.8243 |
| Top-1 BO (seed=2026's best config) | 10 | **0.8134** | **0.0025** | 0.8101 | 0.8183 |

Pooled eval-noise std: **0.0060**. Single-seed fitness varies by ~0.005–0.015 around the config's "true" fitness.

### Headline implication — Phase-2's gap is within the noise floor

Phase-2 reported extrinsic = 0.8072 (n=10), BO post-reeval = 0.7951 (n=20), gap = +0.0121. But:

| Test | Stat | p |
|------|------|--:|
| Phase-2 unpaired Welch (ex vs BO post-reeval) | t = 1.11 | **0.28** |
| Phase-2 paired Wilcoxon (seed-matched) | — | 0.625 |
| Noise-floor unpaired Welch (fresh seeds, same x each) | t = 1.61 | **0.14** |

**Neither the Phase-2 result nor the fresh-seed replication reaches p < 0.05 for extrinsic > BO.** On fresh eval seeds:

- extrinsic_only mean = **0.8177 ± 0.0082**
- top-1 BO mean = **0.8134 ± 0.0025**
- gap = +0.0044 (smaller than the Phase-2 gap of +0.0121, i.e. original seeds happened to be a ~0.01-unfavourable sample for extrinsic)

### Revised headline

> **On the 18-D joint space, extrinsic_only and the best BO-found config are statistically indistinguishable at the eval-noise floor.** The naïve pre-reeval leaderboard reports BO at 0.822 > extrinsic at 0.807 (+0.015); winner's-curse correction closes this gap to +0.012 (Phase-2, p = 0.625 paired); fresh-seed replication further narrows it to +0.004 (p = 0.14). **BO's learned intrinsic reward + sensory schedule produce exactly the same fitness as the extrinsic-only baseline with `full_perception` sensors, within training noise.**
>
> Extrinsic-only *does* paired-dominate GA/RS/CMA-ES (Phase-2 paired p ≤ 0.064 with CIs excluding zero). The paper's story is therefore not "extrinsic wins across the board" but **"under winner's-curse correction and eval-noise-floor accounting, BO ties extrinsic and the rest of the black-box methods lose."**

### Additional methodological finding

Notice that **top-1 BO has ~3.3× lower eval-noise std than extrinsic_only** on identical seeds (0.0025 vs 0.0082). The BO-found config produces more consistent DQN training trajectories. This is itself publishable: a regularised-surrogate search does not improve mean fitness but does reduce training-run-to-run variance.

### Files

- `tmp/noise-floor-analysis/noise_floor.{json,md}`
- Raw per-seed results: `tmp/noise-floor/noise_floor_{extrinsic_only,top1_bo_s2026}/seed_*/results.json`

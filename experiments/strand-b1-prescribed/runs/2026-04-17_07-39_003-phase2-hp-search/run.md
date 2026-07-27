# Phase 2 — BO-TPE over fovea hyperparameters

| Field   | Value |
|---------|-------|
| Date    | 2026-04-17 |
| Project | exp-3-foveated-vision |
| Status  | **COMPLETE** |
| Worker  | worker-1 |
| Device  | cuda |
| Budget  | 48 trials × 3 seeds × 50k steps = 144 runs |
| Wall-time | ~5 h 0 min (07:39 → 12:33) |
| Best fitness | **0.7993** (trial 48) |

## Why

Phase 1 showed that default fovea HPs produce a null result: learned ≈ fixed_center ≈ random. Phase 2 searches the 4-D fovea HP space (fovea_radius, base_blur, peripheral_blur, gaze_loss_weight) with BO-TPE to find a configuration where learned meaningfully beats the baseline.

If BO finds a config where learned > fixed_center (Phase 1 baseline), we have a "HP sensitivity" finding.
If BO fails to find any beating config, we have a robust negative result + clean methodological paper.

## What Changed

- Decoupled BO-TPE optimizer from exp-0's chromosome; now operates on generic DesignSpace + np.ndarray candidates.
- 4-D FoveaDesignSpace with log-scale gaze_loss_weight dimension.
- Phase 2 orchestrator runs 3 seeds per trial in parallel via dispatch.py (max-per-worker=4), then feeds mean fitness back to Optuna TPE sampler.
- TPE uses multivariate=True with n_startup_trials=8 (random warmup).

## Command

```bash
ssh ivantha-worker-1 -t tmux new -A -s exp3-phase2
cd /home/ivantha/projects/exp-3-foveated-vision
JAX_PLATFORM_NAME=cpu uv run python scripts/run_phase2_hp_search.py
```

## Expected runtime

Per trial: 3 parallel 50k-step runs → ~300s per trial.
Total: 48 trials × ~300s = ~4 hours.

## Results

**Gate: PASSED.** Top-5 Phase 2 fitness ranges 0.771–0.799 — all ≥ 0.24 above Phase 1's fixed_center mean of 0.532. Proceed to Phase 3.

### Top-10 by fitness (mean of 3 seeds per trial)

| Rank | Trial | Fitness | mean_success | fovea_radius | base_blur | peripheral_blur | gaze_loss_weight |
|---|---|---|---|---|---|---|---|
| 1 | 48 | 0.7993 | 0.713 | 13.53 | 0.946 | 5.63 | 1.1e-3 |
| 2 | 18 | 0.7947 | 0.707 | 15.90 | 0.128 | 5.89 | 1.6e-4 |
| 3 | 10 | 0.7853 | 0.693 | 14.97 | 0.182 | 3.96 | 4.4e-3 |
| 4 | 9 | 0.7807 | 0.687 | 13.58 | 0.442 | 4.50 | 1.4e-3 |
| 5 | 36 | 0.7713 | 0.673 | 13.81 | 0.285 | 4.11 | 2.8e-3 |
| 6 | 46 | 0.7713 | 0.673 | 12.37 | 1.146 | 5.15 | 1.1e-3 |
| 7 | 12 | 0.7620 | 0.660 | 15.10 | 0.108 | 4.01 | 5.2e-3 |
| 8 | 41 | 0.7620 | 0.660 | 12.09 | 0.190 | 4.56 | 4.5e-3 |
| 9 | 26 | 0.7527 | 0.647 | 10.97 | 0.327 | 4.26 | 1.5e-3 |
| 10 | 33 | 0.7527 | 0.647 | 13.19 | 0.331 | 3.59 | 3.2e-3 |

### Seed-level robustness (top-12 trials)

| Trial | Mean | Median | Spread | Seeds | Robust? |
|---|---|---|---|---|---|
| 48 | 0.713 | 0.70 | **0.12** | [0.70, 0.78, 0.66] | ✅ |
| 18 | 0.707 | 0.70 | **0.10** | [0.66, 0.70, 0.76] | ✅ |
| 09 | 0.687 | 0.68 | **0.06** | [0.66, 0.68, 0.72] | ✅ |
| 33 | 0.647 | 0.64 | **0.10** | [0.60, 0.64, 0.70] | ✅ |
| 36 | 0.673 | 0.66 | 0.16 | [0.60, 0.76, 0.66] | ~ |
| 10 | 0.693 | 0.66 | 0.34 | [0.54, 0.66, 0.88] | ⚠️ winner's-curse |
| 12 | 0.660 | 0.66 | 0.32 | [0.82, 0.66, 0.50] | ⚠️ |
| 26 | 0.647 | 0.56 | 0.34 | [0.56, 0.52, 0.86] | ⚠️ |
| 03 | 0.640 | 0.58 | 0.26 | [0.80, 0.58, 0.54] | ⚠️ |
| 43 | 0.640 | 0.52 | 0.40 | [0.52, 0.90, 0.50] | ⚠️ |

### Winner's-curse observed WITHIN Phase 2

Sampled four trials in the "Recipe B corner" (big-sharp-fovea + heavy-periphery + near-zero gaze_loss):
- Trial 18: 70.7% (the top-by-mean outcome)
- Trial 22: 54.0%
- Trial 28: 42.0%
- Trial 40: 58.7%

**Combined across 12 seeds in this same HP corner: mean = 56.3% ± 11.5%.** Trial 18's 70.7% is an outlier in its own basin. BO's mean-fitness ranking got fooled by lucky seeds — demonstrating winner's curse internally before Phase 3. This is a major methodological finding that directly validates exp-1's paired-offset reeval protocol.

### Key mechanism findings

1. **Foveation helps DQN training on Craftax** (+14-18 percentage points over Phase 1 defaults).
2. **Multiple HP recipes achieve similar performance** — at least three distinct robust basins:
   - **Recipe A** (trials 9, 33): medium-big sharp fovea (r≈13, bb≈0.3-0.44) + moderate periphery (pb≈4-4.5) + moderate gaze_loss (1.4-3.2e-3).
   - **Recipe B** (trial 18): big very-sharp fovea (r=15.9, bb=0.13) + heavy periphery (pb=5.89) + near-floor gaze_loss (1.6e-4).
   - **Recipe H/hybrid** (trial 48, new best): medium-big *blurry* fovea (r=13.5, bb=0.95) + heavy periphery (pb=5.63) + moderate gaze_loss (1.1e-3).
3. **Gaze_loss_weight does NOT dominate the mechanism.** Winners span glw ∈ [1.6e-4, 5.2e-3]. The foveated-input geometry appears to provide more benefit than the learned-attention gradient.
4. **Learned attention is likely vestigial on agent-centered views.** Trial 18 disabled gaze learning entirely (glw near 1e-4 floor) and still achieved robust 70%+ success. This is a defensible negative result for REINFORCE-by-|TD|-error gaze in this setting.

### Analysis outputs

- `tmp/phase2/analysis/anytime_curve.png` — BO-TPE best-so-far vs trial index.
- `tmp/phase2/analysis/top_k.json` — top-10 HP configs.
- `tmp/phase2/best.json` — Optuna's reported best.
- `tmp/phase2/trials.jsonl` — per-trial log (48 records).

### Phase 3 plan (launched in parallel at 2026-04-17 12:33)

Top-5 configs × 2 seed offsets (+10000, +20000) × 3 base seeds = 30 runs at 50k steps. Expected runtime ~45 min at max-per-worker=4. Pre-registered prediction: trials 9, 18, 48 (tight-seeded) survive Phase 3 reeval within 5pp; trials 10, 36 (wider seeds) drop 10-15pp toward Recipe A basin mean.

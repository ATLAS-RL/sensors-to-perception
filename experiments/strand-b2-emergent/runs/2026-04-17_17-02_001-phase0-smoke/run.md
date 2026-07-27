# Phase 0 — infra + CUDA-deadlock check (exp-4)

| Field | Value |
|---|---|
| Date | 2026-04-17 |
| Project | exp-4-emergent-foveation |
| Status | **COMPLETE (CUDA pass, no deadlock)** |
| Worker | ivantha-worker-1 |
| Device | cuda (with cpu fallback on deadlock) |
| Budget | 2 conditions × 1 seed × 5k steps = 2 runs |
| Wall-time target | ~15-30 min |

## Why

Gate for the rest of exp-4. Verify end-to-end on real Craftax:

1. The differentiable-blur pipeline (validated locally with 9 tests) does not deadlock under Craftax + CUDA. (exp-2 aux+CUDA+Craftax has a known deadlock; we test for it here.)
2. Both mask policies we depend on — `learned` (with entropy penalty β=1e-3) and `none` (pixel baseline) — train to completion without NaN/Inf.
3. `mask/entropy`, `mask/top1_mass`, `mask/radial_r` metrics are logged to WandB for live diagnosis.

## Pre-registered predictions

- **`learned_b1e-3`**: at 5k steps, mask entropy should drop modestly from log(81)≈4.39 toward ~3.5-4.0. Full collapse to one-hot is unlikely on Craftax at 5k (much harder than DummyEnv where it collapsed in 1500 steps at β=5e-3).
- **`pixel_baseline`**: no mask; final_mask is `null`. Should complete fastest (no mask-head forward, no blur).
- **Success rate at 5k**: both conditions likely 0-10%. This is a smoke test, not a learning test — we are gating on *no crash* and *finite losses*, not on performance.

## Command

```bash
# From Mac
cd /Users/ivantha/workspace/atlas-rl
python scripts/dispatch.py \
    --project exp-4-emergent-foveation \
    --workers ivantha-worker-1 \
    --max-per-worker 1 \
    -- uv run python scripts/run_phase0_smoke.py experiment.device=cuda
```

Worker-1 setup (one-time before dispatching):
```bash
ssh worker-1 "mkdir -p ~/projects/exp-4-emergent-foveation && \
    ln -sfn /mac/workspace/atlas-rl/exp-4-emergent-foveation/src ~/projects/exp-4-emergent-foveation/src && \
    ln -sfn /mac/workspace/atlas-rl/exp-4-emergent-foveation/scripts ~/projects/exp-4-emergent-foveation/scripts && \
    ln -sfn /mac/workspace/atlas-rl/exp-4-emergent-foveation/configs ~/projects/exp-4-emergent-foveation/configs && \
    ln -sfn /mac/workspace/atlas-rl/exp-4-emergent-foveation/tests ~/projects/exp-4-emergent-foveation/tests && \
    cp /mac/workspace/atlas-rl/exp-4-emergent-foveation/pyproject.toml ~/projects/exp-4-emergent-foveation/ && \
    cd ~/projects/exp-4-emergent-foveation && uv sync"
```

## Gate criteria

| Signal | Gate |
|---|---|
| Both runs produce `results.json` | **required** (no crash, no deadlock) |
| train/loss is finite throughout | **required** |
| WandB run visible for each condition | **required** |
| `mask/entropy` < log(81) at step 5k for learned | nice-to-have; flags β=1e-3 is too weak otherwise |
| Wall-time per run < 15 min on CUDA | timing sanity |

## Results

Total wall-time: **62s** for both conditions combined on worker-1 CUDA. No deadlock.

### learned_b1e-3 (seed=42, 5k steps)

- eval_success_rate: **40.0%** (10 eval episodes)
- eval_avg_reward: **79.04**
- final_mask_entropy: **0.000** ← **full collapse to one-hot**
- final_mask_top1_mass: **1.000**
- radial_r: −0.316
- unique top-1 tiles visited across training: **6**
- wall-time: 30s

### pixel_baseline (seed=42, 5k steps)

- eval_success_rate: **60.0%**
- eval_avg_reward: **68.50**
- wall-time: 19s (no mask head → faster)

### Device verdict

- CUDA: **no deadlock**. RTX 3090, full 5k steps of both conditions completed.
- No need to fall back to CPU. Phases 1-3 proceed on CUDA.

## Key finding: β=1e-3 is too aggressive

At 5k steps, the β=1e-3 entropy penalty dominates the TD signal and collapses the mask to a full one-hot (entropy=0, top1_mass=1.0). This is almost certainly *permanent* — once mask=one-hot, gradient to other logits is ~0, so the mask cannot escape. Only 6 unique top-1 tiles were ever visited.

This matches the local DummyEnv smoke (β=5e-3 collapsed in 1500 steps). Combined evidence: **β needs to be much smaller than 1e-3 for the emergence claim to stand a chance.**

### Plan adjustment

The original β grid {0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2} is shifted too far right. Recalibrate to:

```
β ∈ {0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3}
```

Before committing to the full Phase 1 (40 runs × 50k steps), run a cheap **β-calibration micro-sweep** (4 β values × 3 seeds × 5k steps = 12 runs, ~10 min on worker-1) to pick a β that *doesn't collapse* but still peaks entropy below log(81). That β becomes Phase 1's `learned_beta_default` for the head-to-head comparison.

## Next

1. ✅ Phase 0 gate passed (no deadlock, losses finite, mask head trains).
2. **Next:** β-calibration micro-sweep (β ∈ {0, 1e-5, 1e-4, 1e-3} × seeds {42, 123, 456} × 5k steps).
3. Based on that: pick a default-β that stays below the collapse boundary, then dispatch full Phase 1 with the 4-condition comparison.
4. Phase 2 β sweep uses the recalibrated grid.

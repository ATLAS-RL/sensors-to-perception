# Phase 0 — CUDA smoke test

| Field   | Value |
|---------|-------|
| Date    | 2026-04-17 |
| Project | exp-3-foveated-vision |
| Status  | submitted |
| Worker  | worker-1 |
| Device  | cuda |

## Why

First time running the gaze-augmented DQN on real Craftax with CUDA. Phase 0 gate: does CUDA deadlock (exp-2 aux+CUDA+Craftax precedent) with the gaze head attached?

## What Changed

- exp-3 scaffold + FoveatedObservationWrapper + gaze head on DuelingQNetwork
- Agent select_action returns (action, gaze_idx); REINFORCE-weighted gaze loss
- Trainer calls set_gaze BEFORE env.step

## Command

```bash
ssh ivantha-worker-1 -t tmux new -A -s exp3-phase0-cuda
# inside tmux:
cd /home/ivantha/projects/exp-3-foveated-vision
PATH=$HOME/.local/bin:$PATH JAX_PLATFORM_NAME=cpu \
  uv run python scripts/run_phase0_smoke.py experiment.device=cuda
```

## Configuration

- total_timesteps: 5000
- max_steps_per_episode: 200
- seed: 42
- gaze_policy: learned
- fovea: default (radius=8, base_blur=0.5, peripheral_blur=4.0, num_blur_levels=5)
- use_wandb: true (project=exp-3-foveated-vision)

## Results

_TBD_

**Gate**: CUDA completes 5k steps without hang → GO Phase 1 on GPU. Else → CPU fallback for Phase 1.

## Next

If CUDA passes: launch Phase 1 gaze-comparison (n=10 × 3 policies × 50k steps).

---

## Results (final)

- **CUDA smoke PASSED in 28 seconds** on worker-1 (RTX 3090, CUDA 13.0).
- 5000 steps × 1 seed × learned-gaze policy completed cleanly.
- Throughput: ~300 it/s (peak).
- No deadlock, no CUDA OOM, no hang.
- Gaze entropy dropped from 4.39 → 4.25 within the first episode (10 episodes into training).
- eval_success_rate = 10% (expected to be low at 5k steps; this is a smoke gate, not a learning test).

**Gate: GO → Phase 1 on CUDA, --max-per-worker=4 is safe.**

## Next

Launch Phase 1 (n=10 × 3 policies × 50k steps × CUDA, max-per-worker=4).

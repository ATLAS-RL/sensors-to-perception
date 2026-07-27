"""Quick smoke test for exp-3 on DummyEnv — no JAX/Craftax required.

Runs a short training job with the learned gaze policy and verifies:
  - training doesn't crash
  - loss is finite
  - gaze entropy drops from log(81) as the agent learns
  - all 3 gaze policies (learned, fixed_center, random) run cleanly
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Make 'src' importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from omegaconf import OmegaConf

from exp3.training.trainer import train_single_run


def _make_cfg(total_timesteps: int = 2000) -> OmegaConf:
    """Build a minimal Hydra-style config for the smoke test."""
    return OmegaConf.create(
        {
            "agent": {
                "network": {
                    "encoder": {
                        "input_channels": 3,
                        "input_height": 63,
                        "input_width": 63,
                        "conv_channels": [32, 64, 64],
                        "kernel_sizes": [8, 4, 3],
                        "strides": [4, 2, 1],
                        "feature_dim": 512,
                    },
                    "q_network": {
                        "hidden_dims": [256, 128],
                        "dueling": True,
                        "noisy": False,
                    },
                },
                "learning": {
                    "learning_rate": 3.0e-4,
                    "gamma": 0.99,
                    "batch_size": 32,
                    "buffer_size": 5000,
                    "learning_starts": 200,
                    "train_frequency": 4,
                    "gradient_steps": 1,
                },
                "target": {"update_frequency": 500, "tau": 1.0},
                "exploration": {
                    "epsilon_start": 1.0,
                    "epsilon_end": 0.05,
                    "epsilon_decay_steps": 2000,
                },
                "double_dqn": True,
                "gaze": {
                    "num_tiles": 81,
                    "gaze_loss_weight": 1.0e-3,
                    "gaze_entropy_beta": 0.0,
                    "gaze_head_hidden": 256,
                },
            },
            "reward": {
                "intrinsic": {
                    "rnd": {"enabled": False},
                    "exploration": {"enabled": False},
                    "skill_completion": {"enabled": False},
                    "death_penalty": {"enabled": False},
                    "action_entropy": {"enabled": False},
                },
                "normalization": {"enabled": False},
            },
            "task": {"craftax": {"variant": "Craftax-Classic-v0", "image_size": None}},
            "training": {
                "total_timesteps": total_timesteps,
                "max_steps_per_episode": 100,
            },
            "fovea": {
                "fovea_radius": 8.0,
                "base_blur": 0.5,
                "peripheral_blur": 4.0,
                "blur_falloff": 0.3,
                "num_blur_levels": 5,
            },
            "gaze": {"fixed_tile_idx": 40},
        }
    )


def main():
    print("=" * 70)
    print("exp-3 dummy-env smoke test")
    print("=" * 70)

    # --- 1: learned gaze policy, verify loss finite and entropy drops ---
    cfg = _make_cfg(total_timesteps=1500)

    print("\n[1] Learned gaze policy on DummyEnv (1.5k steps)...")
    result = train_single_run(
        cfg=cfg,
        seed=42,
        gaze_policy="learned",
        device="cpu",
        use_dummy_env=True,
        checkpoint_interval=1000,
        checkpoint_eval_episodes=5,
        final_eval_episodes=10,
        show_progress=False,
    )

    print(f"   total_episodes: {result['total_episodes']}")
    print(f"   eval_success_rate: {result['eval_success_rate']:.2%}")
    print(f"   eval_avg_reward: {result['eval_avg_reward']:.3f}")
    print(f"   final_gaze_entropy: {result['final_gaze_entropy']:.3f}")
    print(f"   unique_tiles_visited: {sum(1 for v in result['gaze_tile_visits'] if v > 0)}")

    # Uniform entropy over 81 tiles = log(81) ≈ 4.394
    # After training, entropy should be below uniform.
    log_uniform = math.log(81.0)
    assert math.isfinite(result["final_gaze_entropy"]), "NaN entropy"
    assert result["final_gaze_entropy"] < log_uniform, (
        f"Gaze entropy {result['final_gaze_entropy']:.3f} >= log(81) = {log_uniform:.3f}; "
        "agent didn't learn anything"
    )
    assert math.isfinite(result["eval_avg_reward"]), "NaN eval reward"

    # --- 2: fixed-center gaze runs clean ---
    print("\n[2] Fixed-center gaze policy (500 steps)...")
    cfg2 = _make_cfg(total_timesteps=500)
    r2 = train_single_run(
        cfg=cfg2,
        seed=42,
        gaze_policy="fixed_center",
        device="cpu",
        use_dummy_env=True,
        checkpoint_interval=1000,
        final_eval_episodes=5,
        show_progress=False,
    )
    tile_visits = np.array(r2["gaze_tile_visits"])
    # Only tile 40 should have been visited in training
    assert tile_visits[40] > 0
    assert (
        tile_visits.sum() == tile_visits[40]
    ), f"fixed_center visited tiles other than 40: {np.nonzero(tile_visits)[0].tolist()}"
    print(f"   tile_visits[40]: {int(tile_visits[40])} (only tile 40 visited) OK")

    # --- 3: random gaze runs clean ---
    print("\n[3] Random gaze policy (500 steps)...")
    cfg3 = _make_cfg(total_timesteps=500)
    r3 = train_single_run(
        cfg=cfg3,
        seed=42,
        gaze_policy="random",
        device="cpu",
        use_dummy_env=True,
        checkpoint_interval=1000,
        final_eval_episodes=5,
        show_progress=False,
    )
    tile_visits3 = np.array(r3["gaze_tile_visits"])
    unique_visited = int((tile_visits3 > 0).sum())
    assert (
        unique_visited >= 20
    ), f"random policy visited only {unique_visited} tiles; expected >= 20"
    print(f"   unique_tiles_visited: {unique_visited} (>= 20 for random) OK")

    print("\n" + "=" * 70)
    print("SMOKE TEST PASSED ✓")
    print("=" * 70)


if __name__ == "__main__":
    main()

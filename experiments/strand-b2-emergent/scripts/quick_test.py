"""Quick smoke test for exp-4 on DummyEnv — no JAX/Craftax required.

Runs short training jobs over the mask policies exp-4 supports and verifies:
  - training doesn't crash, losses are finite
  - learned mask entropy drops below log(81) when beta > 0
  - uniform / onehot_center / none baselines all run cleanly
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from omegaconf import OmegaConf

from exp4.training.trainer import train_single_run


def _make_cfg(total_timesteps: int = 2000) -> OmegaConf:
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
                "mask": {
                    "policy": "learned",
                    "beta": 1.0e-3,
                    "sigma_max": 4.0,
                    "pyramid_levels": 5,
                    "head_hidden": 256,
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
        }
    )


def main():
    print("=" * 70)
    print("exp-4 dummy-env smoke test")
    print("=" * 70)

    log_uniform = math.log(81.0)

    # --- 1: learned mask with beta > 0 on DummyEnv ---
    print(
        f"\n[1] Learned soft mask, beta=5e-3 "
        f"(1.5k steps, entropy target < log(81) = {log_uniform:.3f})..."
    )
    cfg = _make_cfg(total_timesteps=1500)
    r1 = train_single_run(
        cfg=cfg,
        seed=42,
        mask_policy="learned",
        mask_beta=5e-3,
        device="cpu",
        use_dummy_env=True,
        checkpoint_interval=1000,
        checkpoint_eval_episodes=5,
        final_eval_episodes=10,
        show_progress=False,
    )
    stats = r1["final_mask_stats"]
    print(f"   eval_success_rate: {r1['eval_success_rate']:.2%}")
    print(f"   eval_avg_reward:   {r1['eval_avg_reward']:.3f}")
    print(f"   final_mask_entropy: {stats['entropy']:.3f}")
    print(f"   final_mask_top1_mass: {stats['top1_mass']:.3f}")
    print(f"   final_mask_radial_r: {stats['radial_r']:.3f}")
    assert math.isfinite(stats["entropy"]), "NaN entropy"
    assert math.isfinite(r1["eval_avg_reward"]), "NaN eval reward"
    assert stats["entropy"] < log_uniform, (
        f"mask entropy {stats['entropy']:.3f} >= log(81) = {log_uniform:.3f}; "
        "learned mask didn't peak at all"
    )

    # --- 2: pixel baseline (no mask) ---
    print("\n[2] Pixel baseline (no mask) (500 steps)...")
    cfg2 = _make_cfg(total_timesteps=500)
    r2 = train_single_run(
        cfg=cfg2,
        seed=42,
        mask_policy="none",
        device="cpu",
        use_dummy_env=True,
        checkpoint_interval=1000,
        final_eval_episodes=5,
        show_progress=False,
    )
    assert r2["final_mask"] is None
    assert math.isfinite(r2["eval_avg_reward"])
    print(f"   eval_avg_reward: {r2['eval_avg_reward']:.3f} (no mask) OK")

    # --- 3: uniform mask baseline ---
    print("\n[3] Uniform mask baseline (500 steps)...")
    cfg3 = _make_cfg(total_timesteps=500)
    r3 = train_single_run(
        cfg=cfg3,
        seed=42,
        mask_policy="uniform",
        device="cpu",
        use_dummy_env=True,
        checkpoint_interval=1000,
        final_eval_episodes=5,
        show_progress=False,
    )
    m3 = np.array(r3["final_mask"])
    assert np.allclose(m3, 1.0 / 81, atol=1e-6)
    print("   mask is exactly uniform OK")

    # --- 4: onehot_center baseline ---
    print("\n[4] Onehot-center mask baseline (500 steps)...")
    cfg4 = _make_cfg(total_timesteps=500)
    r4 = train_single_run(
        cfg=cfg4,
        seed=42,
        mask_policy="onehot_center",
        device="cpu",
        use_dummy_env=True,
        checkpoint_interval=1000,
        final_eval_episodes=5,
        show_progress=False,
    )
    m4 = np.array(r4["final_mask"])
    assert np.argmax(m4) == 40 and m4[40] == 1.0
    print("   mask is one-hot at tile 40 OK")

    print("\n" + "=" * 70)
    print("SMOKE TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()

"""CPU smoke test for the Crafter cross-environment replication.

Runs a few hundred steps of EACH arm (prescribed_t9, fixed_centre) on the
DummyCrafterEnv fallback (no real ``crafter`` install needed: the adapter's
inner ``FoveatedCrafterEnv`` auto-falls-back to ``DummyCrafterEnv`` when
``crafter`` is unimportable). Asserts:

  * training completes without a NaN loss,
  * the gaze entropy is finite,
  * ``results.json`` is written into the per-seed output dir,
  * the odysseus progress sidecar (``.odysseus_progress.json``) advances.

Usage::

    python scripts/quick_test.py                 # ~30 s on CPU
    python scripts/quick_test.py --timesteps 800 # longer smoke
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from exp3.sensory.crafter_fovea import FoveaHP  # noqa: E402
from exp3.training.config import load_crossenv_config  # noqa: E402
from exp3.training.runner import ExperimentRunner  # noqa: E402

PROGRESS_SIDECAR = ".odysseus_progress.json"

TRIAL9_FOVEA_HP = FoveaHP(
    fovea_radius=13.577349437974163,
    base_blur=0.44240159876394114,
    peripheral_blur=4.50269698154904,
    blur_falloff=0.3,
    num_blur_levels=5,
    native_size=64,
    grid_size=8,
)

ARMS = {
    "prescribed_t9": {"gaze_policy": "learned", "fovea_hp": TRIAL9_FOVEA_HP},
    "fixed_centre": {"gaze_policy": "fixed_center", "fovea_hp": None},
}


def _run_arm(condition: str, timesteps: int, tmp_root: Path) -> None:
    arm = ARMS[condition]
    cfg = load_crossenv_config()
    # Tiny budget + small episode cap so learning_starts is reached quickly.
    cfg.training.max_steps_per_episode = 60
    out_dir = tmp_root / condition
    runner = ExperimentRunner(
        cfg=cfg,
        output_dir=str(out_dir),
        device="cpu",
        use_dummy_env=True,  # force DummyCrafterEnv: deterministic, no real crafter
        use_wandb=False,
        total_timesteps=timesteps,
        final_eval_episodes=3,
        checkpoint_interval=max(timesteps // 2, 1),
        checkpoint_eval_episodes=2,
    )
    result = runner.run_condition(
        name=condition,
        gaze_policy=arm["gaze_policy"],
        seeds=[42],
        experiment_name="smoke",
        fovea_hp=arm["fovea_hp"],
        seed_output_dir=out_dir,
    )

    # --- assertions ---
    result_path = out_dir / "results.json"
    assert result_path.exists(), f"{condition}: results.json not written at {result_path}"
    with result_path.open() as f:
        seed_result = json.load(f)

    reward_mean = result["eval_reward_mean"]
    assert math.isfinite(reward_mean), f"{condition}: non-finite eval_reward_mean {reward_mean}"

    gaze_ent = seed_result.get("final_gaze_entropy")
    assert gaze_ent is not None and math.isfinite(
        float(gaze_ent)
    ), f"{condition}: non-finite gaze entropy {gaze_ent}"

    # NUM_TILES geometry sanity via the recorded gaze visits length.
    visits = seed_result.get("gaze_tile_visits", [])
    assert len(visits) == 64, f"{condition}: expected 64 gaze tiles, got {len(visits)}"

    sidecar = out_dir / PROGRESS_SIDECAR
    assert sidecar.exists(), f"{condition}: progress sidecar missing at {sidecar}"
    with sidecar.open() as f:
        prog = json.load(f)
    assert prog["step"] >= timesteps, (
        f"{condition}: progress did not advance to total "
        f"(step={prog['step']}, total={prog['total']})"
    )

    print(
        f"  [{condition}] OK  eval_reward_mean={reward_mean:.4f} "
        f"gaze_entropy={float(gaze_ent):.3f} progress_step={prog['step']}/{prog['total']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 2)[0])
    parser.add_argument("--timesteps", type=int, default=400)
    args = parser.parse_args()

    print("=" * 70)
    print("Crafter cross-env smoke (DummyCrafterEnv fallback, CPU)")
    print("=" * 70)

    with tempfile.TemporaryDirectory(prefix="crossenv_smoke_") as td:
        tmp_root = Path(td)
        for condition in ARMS:
            print(f"Arm: {condition} ({args.timesteps} timesteps)")
            _run_arm(condition, args.timesteps, tmp_root)

    print("=" * 70)
    print("SMOKE PASSED: both arms trained, results.json + progress sidecar OK")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

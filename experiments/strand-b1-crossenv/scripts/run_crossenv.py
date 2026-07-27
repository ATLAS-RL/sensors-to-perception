"""Cross-environment replication runner: foveated DDQN on Crafter.

Trains one seed of one arm of the exp-3 -> Crafter cross-environment replication
and writes ``results.json`` (plus the odysseus progress sidecar) directly into
``--output-dir``. Idempotent: re-running a completed seed short-circuits.

Two arms (mirroring exp-3's prescribed-vs-fixed-centre headline contrast):

  * ``prescribed_t9``  — learned gaze head + the exp-3 BO-TPE trial-9 fovea HPs
    (the TRUE post-winner's-curse winner: base_blur=0.442, peripheral_blur=4.50,
    fovea_radius=13.58), scaled to Crafter's 64x64 / 8x8 geometry.
  * ``fixed_centre``   — gaze pinned to the centre tile (32), fovea HPs from the
    config defaults.

CLI (odysseus-style positional k=v tokens + flags)::

    python scripts/run_crossenv.py seed=42 condition=prescribed_t9 \
        --output-dir runs/<campaign>/seeds/prescribed_t9_seed_0042 \
        --total-timesteps 50000 --final-eval-episodes 50 --device auto
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from atlas_commons.runtime import ProgressWriter  # noqa: E402

from exp3.sensory.crafter_fovea import FoveaHP  # noqa: E402
from exp3.training.config import load_crossenv_config  # noqa: E402
from exp3.training.runner import ExperimentRunner  # noqa: E402

# exp-3 BO-TPE trial-9 fovea HPs — the TRUE post-winner's-curse winner.
# Constructed explicitly (NOT via crafter_fovea_hp(), whose 0.946/5.63 defaults
# are the pre-correction, WRONG values; see CLAUDE.md "HP confusion" caveat).
TRIAL9_FOVEA_HP = FoveaHP(
    fovea_radius=13.577349437974163,
    base_blur=0.44240159876394114,
    peripheral_blur=4.50269698154904,
    blur_falloff=0.3,
    num_blur_levels=5,
    native_size=64,
    grid_size=8,
)

# Arm registry: (gaze_policy, fovea_hp). gaze_loss_weight stays at the trainer
# default (1e-3 from configs/agent/dqn.yaml), NOT the searched 1.41e-3.
ARMS = {
    "prescribed_t9": {"gaze_policy": "learned", "fovea_hp": TRIAL9_FOVEA_HP},
    "fixed_centre": {"gaze_policy": "fixed_center", "fovea_hp": None},
}


def _parse_kv_tokens(tokens):
    """Parse odysseus-style positional ``key=value`` tokens."""
    out = {}
    for tok in tokens:
        if "=" not in tok:
            raise SystemExit(f"Unrecognized positional token (expected key=value): {tok!r}")
        key, val = tok.split("=", 1)
        out[key.strip()] = val.strip()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 2)[0])
    parser.add_argument("--output-dir", required=True, help="per-seed output dir")
    parser.add_argument("--total-timesteps", type=int, default=50000)
    parser.add_argument("--final-eval-episodes", type=int, default=50)
    parser.add_argument("--device", default="auto", help="cuda | cpu | mps | auto")
    parser.add_argument("--no-wandb", action="store_true", help="disable WandB logging")
    args, extra = parser.parse_known_args()

    kv = _parse_kv_tokens(extra)
    if "seed" not in kv or "condition" not in kv:
        raise SystemExit("Required positional tokens: seed=<int> condition=<arm>")
    seed = int(kv["seed"])
    condition = kv["condition"]
    if condition not in ARMS:
        raise SystemExit(f"Unknown condition {condition!r}; choose from {sorted(ARMS)}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log = logging.getLogger("run_crossenv")

    output_dir = Path(args.output_dir)
    result_path = output_dir / "results.json"
    if result_path.exists():
        log.info("cached: %s already exists, skipping seed=%d %s", result_path, seed, condition)
        return 0

    arm = ARMS[condition]
    cfg = load_crossenv_config()

    # Progress sidecar built here so it advances even if the trainer's own
    # output_dir wiring changes; the runner also passes output_dir through.
    progress_writer = ProgressWriter(output_dir=str(output_dir), total=args.total_timesteps)
    progress_writer.update(0, force=True)

    log.info(
        "Training crossenv arm=%s seed=%d device=%s timesteps=%d -> %s",
        condition,
        seed,
        args.device,
        args.total_timesteps,
        output_dir,
    )

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir=str(output_dir),
        device=args.device,
        use_wandb=not args.no_wandb,
        wandb_project=str(cfg.logging.wandb_project),
        total_timesteps=args.total_timesteps,
        final_eval_episodes=args.final_eval_episodes,
    )

    runner.run_condition(
        name=condition,
        gaze_policy=arm["gaze_policy"],
        seeds=[seed],
        experiment_name="crossenv",
        fovea_hp=arm["fovea_hp"],
        seed_output_dir=output_dir,
    )

    progress_writer.update(args.total_timesteps, force=True)
    log.info("Done: results at %s", result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

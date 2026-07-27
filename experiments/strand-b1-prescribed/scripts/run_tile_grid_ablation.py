"""Tile-grid ablation for trial-9 prescribed foveation.

Strengthening run for the CoRL 2026 paper. The headline +10.8 pp advantage was
established at GRID_SIZE=9 (81 tiles). Reviewers will ask whether the gain is
specific to that grid choice. This script reruns trial 9 at GRID_SIZE=7 (49
tiles, TILE_SIZE=9) and GRID_SIZE=21 (441 tiles, TILE_SIZE=3) holding every
other fovea hyperparameter constant, so the comparison isolates the gaze
action-space size from the foveal geometry.

Substrate constraint: GRID_SIZE must divide NATIVE_SIZE=63 evenly. Of the clean
divisors {1, 3, 7, 9, 21, 63}, 7 and 21 are the natural near-9x9 neighbours.

The seed scheme is the same paired-offset structure as the 9x9 seed bump
(base seeds {42, 123, 456} times offsets {+30000, +40000, +50000, +60000})
so the per-seed values pair structurally with the 9x9 sample. n=10 per grid
uses bump indices 0..9.

Dispatch (worker-1-only is enforced by odysseus project config):

    cd /Users/ivantha/workspace/atlas-rl/exp-3-foveated-vision
    odysseus enqueue-seeds --project exp-3-foveated-vision \
        --campaign-id 2026-05-21_HH-MM_corl-tile-grid-ablation \
        --condition trial9_grid7  --seeds 0-9 --priority 7 \
        --cmd-template 'uv run python scripts/run_tile_grid_ablation.py +grid_size=7 +bump_index={seed}'
    odysseus enqueue-seeds --project exp-3-foveated-vision \
        --campaign-id 2026-05-21_HH-MM_corl-tile-grid-ablation \
        --condition trial9_grid21 --seeds 0-9 --priority 7 \
        --cmd-template 'uv run python scripts/run_tile_grid_ablation.py +grid_size=21 +bump_index={seed}'
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from atlas_commons import campaign_dir
from omegaconf import DictConfig

from exp3.sensory import FoveaHP
from exp3.training.runner import ExperimentRunner

# Trial 9 fovea hyperparameters, verbatim from tmp/phase2/trials.jsonl line 9.
# Held constant across the grid sweep so the only varying axis is GRID_SIZE.
TRIAL9_FOVEA_RADIUS = 13.577349437974163
TRIAL9_BASE_BLUR = 0.44240159876394114
TRIAL9_PERIPHERAL_BLUR = 4.50269698154904

# gaze_loss_weight remains at the trainer default 1e-3, matching the canonical
# n=18 headline (the trial-9 footnote in main.tex documents this).

VALID_GRID_SIZES = (7, 21)

TOTAL_STEPS = 50_000
FINAL_EVAL_EPISODES = 50

BASE_SEEDS = [42, 123, 456]
FIRST_NEW_OFFSET = 30_000
OFFSET_STEP = 10_000


def training_seed(bump_index: int) -> int:
    """Same scheme as run_seedbump_trial9.py so per-seed values pair across grids."""
    band = bump_index // len(BASE_SEEDS)
    offset = FIRST_NEW_OFFSET + band * OFFSET_STEP
    base = BASE_SEEDS[bump_index % len(BASE_SEEDS)]
    return offset + base


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    if "bump_index" not in cfg or "grid_size" not in cfg:
        raise SystemExit(
            "Pass +grid_size=<int> +bump_index=<int>. Example: "
            "uv run python scripts/run_tile_grid_ablation.py +grid_size=7 +bump_index=0"
        )

    grid_size = int(cfg.grid_size)
    if grid_size not in VALID_GRID_SIZES:
        raise SystemExit(
            f"grid_size={grid_size} not in {VALID_GRID_SIZES}. "
            "7 and 21 are the substrate-clean near-9 alternatives."
        )

    bump_index = int(cfg.bump_index)
    seed = training_seed(bump_index)

    cfg.training.total_timesteps = TOTAL_STEPS
    # configs/agent/dqn.yaml hardcodes gaze.num_tiles = 81 (the 9x9 default).
    # Override per-grid so the Q-network gaze head matches the wrapper's
    # NUM_TILES (49 for 7x7, 441 for 21x21). Without this the agent emits
    # 81-way logits while the wrapper expects [0, grid*grid - 1].
    cfg.agent.gaze.num_tiles = grid_size * grid_size

    hp = FoveaHP(
        fovea_radius=TRIAL9_FOVEA_RADIUS,
        base_blur=TRIAL9_BASE_BLUR,
        peripheral_blur=TRIAL9_PERIPHERAL_BLUR,
        blur_falloff=float(cfg.fovea.blur_falloff),
        num_blur_levels=int(cfg.fovea.num_blur_levels),
        grid_size=grid_size,
    )

    condition = f"trial9_grid{grid_size}"
    campaign = campaign_dir(description="corl-tile-grid-ablation")

    runner = ExperimentRunner(
        cfg=cfg,
        device=str(cfg.experiment.device),
        use_dummy_env=False,
        checkpoint_interval=10_000,
        checkpoint_eval_episodes=10,
        final_eval_episodes=FINAL_EVAL_EPISODES,
        use_wandb=bool(cfg.logging.use_wandb),
        wandb_project=cfg.logging.wandb_project,
        wandb_notes=f"CoRL tile-grid ablation grid={grid_size} bump_index={bump_index} seed={seed}",
        wandb_tags=["tile-grid-ablation", f"grid{grid_size}", "trial9", "corl-2026"],
        campaign=campaign,
        total_timesteps=TOTAL_STEPS,
    )

    runner.run_condition(
        name=condition,
        gaze_policy="learned",
        seeds=[seed],
        experiment_name="corl_tile_grid_ablation",
        fovea_hp=hp,
    )


if __name__ == "__main__":
    main()

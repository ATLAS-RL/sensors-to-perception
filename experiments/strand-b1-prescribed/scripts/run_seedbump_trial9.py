"""Extend Trial 9 with learned gaze and the selected fovea geometry.

The six Phase 3 runs that selected Trial 9 used scripts/run_one.py with
--gaze-loss-weight 0.001410 (tmp/phase3/commands.txt, lines 19-24).
run_phase3_reevaluate.py is a different path. This runner uses the default
0.001, confirmed in all 120 extension configs. The June H1 pool combines
6 + 30 and the later sensitivity 6 + 120. Only the extensions enter the
July 120-vs-120 comparison. See trial9_cohorts.csv for the run-level join.

Dispatch (worker-1-only is enforced by odysseus project config):

    cd /Users/ivantha/workspace/atlas-rl/exp-3-foveated-vision
    odysseus enqueue-seeds --project exp-3-foveated-vision \
        --campaign-id 2026-05-15_HH-MM_corl-seed-bump-trial9 \
        --condition trial9_seedbump --seeds 0-11 --priority 7 \
        --cmd-template 'uv run python scripts/run_seedbump_trial9.py +bump_index={seed}'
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

# Full-precision Phase 2 geometry. Phase 3 passed four-decimal geometry
# and set the gaze coefficient separately on the agent.
TRIAL9_FOVEA_RADIUS = 13.577349437974163
TRIAL9_BASE_BLUR = 0.44240159876394114
TRIAL9_PERIPHERAL_BLUR = 4.50269698154904

CONDITION = "trial9_seedbump"
TOTAL_STEPS = 50_000  # Phase 3 training horizon
FINAL_EVAL_EPISODES = 50  # Phase 3 used 50

# Seeds already consumed by the six-run Phase 3 reeval pool. The bump MUST NOT
# re-emit any of these or the "fresh independent samples" claim is false.
# base seeds [42, 123, 456] x offsets {+10000, +20000}.
RESERVED_SEEDS = {10042, 10123, 10456, 20042, 20123, 20456}


BASE_SEEDS = [42, 123, 456]  # Phase 3 reeval base seeds (cfg.seeds[:3])
FIRST_NEW_OFFSET = 30_000  # existing pool used +10000 / +20000; start fresh at +30000
OFFSET_STEP = 10_000


def training_seed(bump_index: int) -> int:
    """Map a 0-based bump index to the actual training RNG seed.

    Scheme A (new offset bands, same 3 base seeds): mirrors the exp-1 / Phase-3
    paired-offset convention. The existing n pool used base seeds [42,123,456]
    at offsets +10000 / +20000; this continues the *same* grid at fresh bands
    +30000, +40000, +50000, +60000 so the pooled sample stays one coherent
    "offset-band x base-seed" design — the structure run.md and exp-1 Table 3
    already defend (offset-to-offset independence, r=0.078).

    Satisfies: deterministic (resume-safe under SIGTERM-and-requeue), disjoint
    from RESERVED_SEEDS, and structurally identical to the published pool.

    Args:
        bump_index: 0-based index supplied by `odysseus enqueue-seeds --seeds`.

    Returns:
        The integer seed handed to `train_single_run` for this process.
    """
    band = bump_index // len(BASE_SEEDS)
    offset = FIRST_NEW_OFFSET + band * OFFSET_STEP
    base = BASE_SEEDS[bump_index % len(BASE_SEEDS)]
    return offset + base


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    if "bump_index" not in cfg:
        raise SystemExit(
            "Pass +bump_index=<int> (odysseus substitutes {seed}). "
            "Example: uv run python scripts/run_seedbump_trial9.py +bump_index=0"
        )

    bump_index = int(cfg.bump_index)
    seed = training_seed(bump_index)
    if seed in RESERVED_SEEDS:
        raise SystemExit(
            f"seed {seed} collides with the existing six-run reeval pool "
            f"{sorted(RESERVED_SEEDS)} — the offset scheme is wrong."
        )

    cfg.training.total_timesteps = TOTAL_STEPS

    hp = FoveaHP(
        fovea_radius=TRIAL9_FOVEA_RADIUS,
        base_blur=TRIAL9_BASE_BLUR,
        peripheral_blur=TRIAL9_PERIPHERAL_BLUR,
        blur_falloff=float(cfg.fovea.blur_falloff),
        num_blur_levels=int(cfg.fovea.num_blur_levels),
    )

    # Reuse the same-day campaign so every enqueued seed appends to one campaign
    # dir; per-seed results.json under seeds/<cond>_seed_<NNNN>/ gives the
    # resume short-circuit (runner.py:93) and dashboard/retry contracts.
    campaign = campaign_dir(description="corl-seed-bump-trial9")

    runner = ExperimentRunner(
        cfg=cfg,
        device=str(cfg.experiment.device),
        use_dummy_env=False,
        checkpoint_interval=10_000,
        checkpoint_eval_episodes=10,
        final_eval_episodes=FINAL_EVAL_EPISODES,
        use_wandb=bool(cfg.logging.use_wandb),
        wandb_project=cfg.logging.wandb_project,
        wandb_notes=f"CoRL seed bump trial9 bump_index={bump_index} seed={seed}",
        wandb_tags=["seedbump", "trial9", "corl-2026"],
        campaign=campaign,
        total_timesteps=TOTAL_STEPS,
    )

    runner.run_condition(
        name=CONDITION,
        gaze_policy="learned",
        seeds=[seed],
        experiment_name="corl_seedbump",
        fovea_hp=hp,
    )


if __name__ == "__main__":
    main()

"""Seed bump — fixed-centre baseline, fresh independent seeds.

Companion to ``run_seedbump_trial9.py``. The CoRL/ICLR foveation headline
contrasts the prescribed-fovea winner (``prescribed_t9``, currently n=18) against
the ``fixed_centre`` baseline (currently n=10). The n-bump raises *both* arms to a
pre-registered n=36 so the +10.8 pp gap is tested at ~80-90 % power. This script
supplies the fixed-centre half: fresh, independent seeds that pool with the
existing Phase-1 ``fixed_center`` sample.

This is NOT a new trainer. It reuses the exact Phase-1 stack
(``run_phase1_gaze_comparison.py`` -> ``ExperimentRunner.run_condition`` ->
``train_single_run``) and only differs by training the fixed-centre condition
*only*, one seed per process, so ``odysseus enqueue-seeds`` can fan it across the
queue with resume-safety.

REPLICATION CONTRACT (do not "fix" without understanding the consequence). The
canonical ``fixed_centre`` n=10 lives at ``tmp/phase1/fixed_center/seed_*/`` and
was realised with:
  * ``gaze_policy="fixed_center"`` at ``cfg.gaze.fixed_tile_idx`` (centre tile 40);
  * fovea HP = **cfg.fovea defaults** (radius 8.0, base_blur 0.5, peripheral_blur
    4.0, blur_falloff 0.3, 5 levels) — Phase 1 passed ``fovea_hp=None`` and the
    trainer fell back to ``cfg.fovea`` (trainer.py:94). Verified against
    ``tmp/phase1/fixed_center/seed_0042/results.json``;
  * 50_000 training steps;
  * **50 final-eval episodes** — every existing Phase-1 results.json realised 50
    eval episodes, NOT the 100 the current source default advertises (the source
    drifted via the atlas-commons v0.2.0 migration *after* the Apr-17 data was
    generated). 50 also matches the trial9 seed-bump, so the whole bump stack is
    internally consistent. Passing 100 here would change the per-seed estimator
    and silently break poolability.
Replicate exactly. Do not pass trial9 fovea params; do not raise eval episodes.

Dispatch (worker-1-only enforced by odysseus project config):

    cd /Users/ivantha/workspace/atlas-rl/exp-3-foveated-vision
    odysseus enqueue-seeds --project exp-3-foveated-vision \
        --condition fixedcentre_seedbump --seeds 0-25 --priority 7 \
        --cmd-template 'uv run python scripts/run_seedbump_fixedcentre.py +bump_index={seed}'
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from atlas_commons import campaign_dir
from omegaconf import DictConfig

from exp3.training.runner import ExperimentRunner

CONDITION = "fixedcentre_seedbump"
TOTAL_STEPS = 50_000  # Phase 1 training horizon
FINAL_EVAL_EPISODES = 50  # realised Phase-1 value (see REPLICATION CONTRACT)

# Raw seeds already consumed by the n=10 Phase-1 fixed_center pool
# (tmp/phase1/fixed_center/seed_*/). The bump MUST NOT re-emit any of these,
# and its offset scheme starts well clear of them and of the trial9 prescribed
# seeds (+10000 .. +120000), so a fixed-centre seed can never alias either pool.
RESERVED_SEEDS = {42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999}

BASE_SEEDS = [42, 123, 456]  # same base triple as the prescribed arm
FIRST_NEW_OFFSET = 200_000  # clear of raw seeds AND trial9 offsets (+10k..+120k)
OFFSET_STEP = 10_000


def training_seed(bump_index: int) -> int:
    """Map a 0-based bump index to the actual training RNG seed.

    Offset-band scheme mirroring ``run_seedbump_trial9.py`` but anchored at
    +200000 so the fixed-centre seeds are disjoint from both the existing raw
    Phase-1 seeds and the prescribed-arm offset bands. Deterministic (resume-safe
    under SIGTERM-and-requeue) and structurally clean.

    Args:
        bump_index: 0-based index supplied by ``odysseus enqueue-seeds --seeds``.

    Returns:
        The integer seed handed to ``train_single_run`` for this process.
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
            "Example: uv run python scripts/run_seedbump_fixedcentre.py +bump_index=0"
        )

    bump_index = int(cfg.bump_index)
    seed = training_seed(bump_index)
    if seed in RESERVED_SEEDS:
        raise SystemExit(
            f"seed {seed} collides with the existing n=10 fixed_center pool "
            f"{sorted(RESERVED_SEEDS)} — the offset scheme is wrong."
        )

    cfg.training.total_timesteps = TOTAL_STEPS

    # Reuse the same-day campaign so every enqueued seed appends to one campaign
    # dir; per-seed results.json under seeds/<cond>_seed_<NNNN>/ gives the resume
    # short-circuit (runner.py:88) and the dashboard/retry contracts.
    campaign = campaign_dir(description="corl-seed-bump-fixedcentre")

    runner = ExperimentRunner(
        cfg=cfg,
        device=str(cfg.experiment.device),
        use_dummy_env=False,
        checkpoint_interval=10_000,
        checkpoint_eval_episodes=20,  # Phase 1 value
        final_eval_episodes=FINAL_EVAL_EPISODES,
        use_wandb=bool(cfg.logging.use_wandb),
        wandb_project=cfg.logging.wandb_project,
        wandb_notes=f"CoRL seed bump fixed-centre bump_index={bump_index} seed={seed}",
        wandb_tags=["seedbump", "fixed-centre", "corl-2026"],
        campaign=campaign,
        total_timesteps=TOTAL_STEPS,
    )

    # fovea_hp omitted (=None) so train_single_run falls back to cfg.fovea
    # defaults, exactly as Phase 1 did. gaze fixed at the centre tile.
    runner.run_condition(
        name=CONDITION,
        gaze_policy="fixed_center",
        seeds=[seed],
        experiment_name="corl_seedbump_fixedcentre",
    )


if __name__ == "__main__":
    main()

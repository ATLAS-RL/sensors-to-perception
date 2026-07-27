"""Seed bump — trial-9 prescribed-foveation winner, fresh independent seeds.

Strengthening run for the CoRL 2026 paper (papers/01-foveation-prescribed-vs-
emergent/2026-05-29_corl-2026/). Phase 3 reeval established trial 9 as the true
winner at success ~0.727. This script appends *fresh, independent* seed samples
so the pooled reeval n rises from 9 to ~20, the single most likely reviewer ask.

This is NOT a new trainer. It reuses the exact Phase 3 stack — `ExperimentRunner`
-> `train_single_run` — and only differs from `run_phase3_reevaluate.py` by (a)
training trial 9 *only* (not the full top-5) and (b) taking one seed per process
so `odysseus enqueue-seeds` can fan it across the queue with resume-safety.

REPLICATION CONTRACT (do not "fix" without understanding the consequence):
`run_phase3_reevaluate.py` builds `FoveaHP` from trial 9's decoded fovea params
but never threads `decoded["gaze_loss_weight"]` into `cfg.agent.gaze`. `FoveaHP`
has no gaze_loss_weight field, so the agent used the trainer default glw=1e-3
(see trainer.py:113), NOT the searched 1.41e-3 the README advertises. To keep
the new samples poolable with the existing n=9, we replicate Phase 3 EXACTLY:
fovea params from trial 9, gaze_loss_weight left at the 1e-3 default. Setting it
to 1.41e-3 would create a different condition and silently bias the headline.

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

# Trial 9 fovea hyperparameters — verbatim from tmp/phase2/trials.jsonl line 9
# (the Phase-2 record), mirroring run_phase3_reevaluate.py:71-77. gaze_loss_weight
# is intentionally absent here: FoveaHP has no such field and Phase 3 never
# overrode the agent default. See REPLICATION CONTRACT above.
TRIAL9_FOVEA_RADIUS = 13.577349437974163
TRIAL9_BASE_BLUR = 0.44240159876394114
TRIAL9_PERIPHERAL_BLUR = 4.50269698154904

CONDITION = "trial9_seedbump"
TOTAL_STEPS = 50_000  # Phase 3 training horizon
FINAL_EVAL_EPISODES = 50  # Phase 3 used 50

# Seeds already consumed by the n=9 Phase 3 reeval pool. The bump MUST NOT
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
            f"seed {seed} collides with the existing n=9 reeval pool "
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

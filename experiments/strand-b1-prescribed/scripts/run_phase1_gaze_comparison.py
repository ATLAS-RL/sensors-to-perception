"""Phase 1 — gaze-policy comparison (fixed_center vs random vs learned).

n=10 seeds × 3 conditions × 50k steps on Craftax.

Dispatch:
    odysseus dispatch --project exp-3-foveated-vision --workers worker-1 \
        --max-per-worker 4 \
        -- uv run python scripts/run_phase1_gaze_comparison.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from atlas_commons import campaign_dir, write_campaign_artifacts
from omegaconf import DictConfig

from exp3.training.runner import ExperimentRunner


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    # Phase 1 overrides
    total_steps = 50000
    cfg.training.total_timesteps = total_steps

    campaign = campaign_dir(description="phase1-gaze-comparison")
    write_campaign_artifacts(campaign, cfg)

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir="tmp/phase1",
        device=str(cfg.experiment.device),
        use_dummy_env=False,
        checkpoint_interval=10000,
        checkpoint_eval_episodes=20,
        final_eval_episodes=100,
        use_wandb=bool(cfg.logging.use_wandb),
        wandb_project=cfg.logging.wandb_project,
        wandb_notes="Phase 1: gaze-policy comparison (n=10, 50k steps)",
        wandb_tags=["phase1", "gaze-comparison"],
        campaign=campaign,
        total_timesteps=total_steps,
    )

    seeds = list(cfg.seeds)
    conditions = [
        ("fixed_center", "fixed_center"),
        ("random", "random"),
        ("learned", "learned"),
    ]

    results = runner.run_experiment(
        conditions=conditions,
        seeds=seeds,
        experiment_name="phase1_gaze_comparison",
    )

    print("\nPhase 1 summary")
    print("=" * 70)
    for cond in results["conditions"]:
        ci = cond["eval_success_ci"]
        print(
            f"  {cond['condition']:20s} "
            f"success={cond['eval_success_mean']:.3f} ± {cond['eval_success_std']:.3f} "
            f"(95% CI [{ci[0]:.3f}, {ci[1]:.3f}])"
        )


if __name__ == "__main__":
    main()

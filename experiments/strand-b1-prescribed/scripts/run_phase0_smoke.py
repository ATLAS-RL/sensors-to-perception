"""Phase 0 — infra + CUDA-deadlock check.

Runs a 5k-step Craftax training with the learned gaze policy on both CPU and
CUDA (device chosen via CLI override). Prints deadlock-or-pass verdict. If
CUDA hangs, the run times out and the next invocation should use device=cpu.

Usage (dispatched to worker-1):
    odysseus dispatch --project exp-3-foveated-vision --workers worker-1 \
        --max-per-worker 1 \
        -- uv run python scripts/run_phase0_smoke.py experiment.device=cuda

Then again with experiment.device=cpu for the comparison.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# make 'src' importable when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from atlas_commons import campaign_dir, write_campaign_artifacts
from omegaconf import DictConfig

from exp3.training.runner import ExperimentRunner


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    # Phase-0 override: small budget, single seed
    cfg.training.total_timesteps = 5000
    cfg.training.max_steps_per_episode = 200

    device = str(cfg.experiment.device)
    print(f"[phase0] device={device}, total_timesteps={cfg.training.total_timesteps}")

    campaign = campaign_dir(description=f"phase0-smoke-{device}")
    write_campaign_artifacts(campaign, cfg)

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir="tmp/phase0",
        device=device,
        use_dummy_env=False,
        checkpoint_interval=2500,
        checkpoint_eval_episodes=5,
        final_eval_episodes=10,
        use_wandb=bool(cfg.logging.use_wandb),
        wandb_project=cfg.logging.wandb_project,
        wandb_notes=f"Phase 0 smoke on {device}",
        wandb_tags=["phase0", device],
        campaign=campaign,
        total_timesteps=5000,
    )

    t0 = time.time()
    results = runner.run_experiment(
        conditions=[("phase0_learned", "learned")],
        seeds=[42],
        experiment_name=f"phase0_{device}",
    )
    elapsed = time.time() - t0
    print(f"[phase0] device={device} PASSED in {elapsed:.0f}s")
    for cond in results["conditions"]:
        print(
            f"  {cond['condition']}: "
            f"eval_success={cond['eval_success_mean']:.2%}, "
            f"eval_reward={cond['eval_reward_mean']:.2f}"
        )


if __name__ == "__main__":
    main()

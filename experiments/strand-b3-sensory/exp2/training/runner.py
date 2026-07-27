"""
Multi-seed, multi-condition experiment runner.

Orchestrates training across multiple conditions and seeds,
with resumability and result aggregation. Uses structlog for
colored, structured console output.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from atlas_commons import (
    finalize_seed,
    finish_wandb_run,
    get_logger,
    init_wandb_run,
)
from atlas_commons import seed_dir as make_seed_dir
from atlas_commons import (
    write_campaign_artifacts,
)
from omegaconf import DictConfig, OmegaConf

from exp2.sensory.schedule import SensorySchedule
from exp2.training.trainer import train_single_run

logger = get_logger(__name__)


class ExperimentRunner:
    """Runs experiments across multiple conditions and seeds."""

    def __init__(
        self,
        cfg: DictConfig,
        output_dir: str = "tmp",
        device: str = "auto",
        use_dummy_env: bool = False,
        checkpoint_interval: int = 10000,
        checkpoint_eval_episodes: int = 30,
        final_eval_episodes: int = 100,
        use_wandb: bool = False,
        wandb_project: str = "progressive-sensory-dev-exp",
        wandb_notes: Optional[str] = None,
        wandb_tags: Optional[List[str]] = None,
        campaign: Optional[Path] = None,
    ):
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.device = device
        self.use_dummy_env = use_dummy_env
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_eval_episodes = checkpoint_eval_episodes
        self.final_eval_episodes = final_eval_episodes
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project
        self.wandb_notes = wandb_notes
        self.wandb_tags = wandb_tags or []
        self.campaign = campaign
        if self.campaign is not None:
            write_campaign_artifacts(self.campaign, cfg)

    def run_condition(
        self,
        name: str,
        schedule: SensorySchedule,
        progress_mode: str,
        seeds: List[int],
        experiment_name: str = "exp",
        kwargs: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Run all seeds for a single condition.

        Checks for existing results before running each seed (resumability).
        """
        logger.info("Running condition", condition=name)

        condition_dir = self.output_dir / experiment_name / name.replace(" ", "_").lower()
        if self.campaign is None:
            condition_dir.mkdir(parents=True, exist_ok=True)

        seed_results = []
        for i, seed in enumerate(seeds):
            if self.campaign is not None:
                sd = make_seed_dir(self.campaign, name, seed)
                result_path = sd / "results.json"
            else:
                sd = None
                result_path = condition_dir / f"seed_{seed}" / "results.json"

            # Check for existing result (resumability)
            if result_path.exists():
                logger.info("Loaded cached result", seed=seed, progress=f"{i+1}/{len(seeds)}")
                with open(result_path) as f:
                    result = json.load(f)
                seed_results.append(result)
                continue

            logger.info("Training seed", seed=seed, progress=f"{i+1}/{len(seeds)}")

            wandb_run = init_wandb_run(
                project=self.wandb_project,
                experiment_name=experiment_name,
                method_or_condition=name,
                seed=seed,
                config=OmegaConf.to_container(self.cfg, resolve=True),
                notes=self.wandb_notes,
                extra_tags=[progress_mode] + self.wandb_tags,
                enabled=self.use_wandb,
                output_dir=str(sd) if sd is not None else str(condition_dir),
                seed_dir=sd,
            )

            t0 = time.time()
            result = train_single_run(
                cfg=self.cfg,
                schedule=schedule,
                progress_mode=progress_mode,
                seed=seed,
                device=self.device,
                use_dummy_env=self.use_dummy_env,
                checkpoint_interval=self.checkpoint_interval,
                checkpoint_eval_episodes=self.checkpoint_eval_episodes,
                final_eval_episodes=self.final_eval_episodes,
                wandb_run=wandb_run,
                **(kwargs or {}),
            )
            elapsed = time.time() - t0

            if sd is not None:
                finalize_seed(
                    sd,
                    condition=name,
                    seed=seed,
                    wandb_run=wandb_run,
                    status="completed",
                    final_metrics={
                        "eval_success_rate": float(result["eval_success_rate"]),
                        "eval_avg_reward": float(result["eval_avg_reward"]),
                    },
                )
            else:
                finish_wandb_run(wandb_run)

            logger.info(
                "Seed completed",
                seed=seed,
                eval_success=f"{result['eval_success_rate']:.1%}",
                eval_reward=f"{result['eval_avg_reward']:.2f}",
                elapsed=f"{elapsed:.0f}s",
            )

            # Save per-seed result
            result_path.parent.mkdir(parents=True, exist_ok=True)
            with open(result_path, "w") as f:
                json.dump(result, f, indent=2)

            seed_results.append(result)

        # Aggregate across seeds
        eval_successes = [r["eval_success_rate"] for r in seed_results]
        eval_rewards = [r["eval_avg_reward"] for r in seed_results]

        return {
            "condition": name,
            "progress_mode": progress_mode,
            "seeds": seeds,
            "seed_results": seed_results,
            "eval_success_mean": float(np.mean(eval_successes)),
            "eval_success_std": float(np.std(eval_successes)),
            "eval_success_ci": _bootstrap_ci(eval_successes),
            "eval_reward_mean": float(np.mean(eval_rewards)),
            "eval_reward_std": float(np.std(eval_rewards)),
            "eval_reward_ci": _bootstrap_ci(eval_rewards),
        }

    def run_experiment(
        self,
        conditions: List[Tuple],
        seeds: List[int],
        experiment_name: str = "exp",
    ) -> Dict[str, Any]:
        """Run a full experiment across all conditions and seeds.

        Args:
            conditions: List of (name, schedule, progress_mode) or
                (name, schedule, progress_mode, kwargs) tuples.
            seeds: List of random seeds.
            experiment_name: Name for output directory grouping.

        Returns:
            Dict with config, timing, and per-condition results.
        """
        logger.info(
            "Starting experiment",
            experiment=experiment_name,
            conditions=len(conditions),
            seeds_count=len(seeds),
            seeds=seeds,
            timesteps=self.cfg.training.total_timesteps,
            device=self.device,
        )

        all_results = []
        experiment_start = time.time()

        for cond in conditions:
            if len(cond) == 4:
                name, schedule, progress_mode, kwargs = cond
            else:
                name, schedule, progress_mode = cond
                kwargs = {}
            condition_result = self.run_condition(
                name, schedule, progress_mode, seeds, experiment_name, kwargs=kwargs
            )
            all_results.append(condition_result)

        total_time = time.time() - experiment_start

        # Save full results
        results_path = self.output_dir / experiment_name / "results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)

        output_data = {
            "experiment": experiment_name,
            "config": {
                "total_timesteps": self.cfg.training.total_timesteps,
                "max_steps_per_episode": self.cfg.training.max_steps_per_episode,
                "seeds": seeds,
                "device": self.device,
                "checkpoint_interval": self.checkpoint_interval,
                "final_eval_episodes": self.final_eval_episodes,
            },
            "total_time_seconds": total_time,
            "conditions": all_results,
        }

        with open(results_path, "w") as f:
            json.dump(output_data, f, indent=2, default=str)

        # Log summary
        _log_summary(experiment_name, all_results, total_time)

        return output_data


def _bootstrap_ci(data: List[float], n_boot: int = 10000, ci: float = 0.95) -> Tuple[float, float]:
    """Compute bootstrap confidence interval."""
    if len(data) < 2:
        return (float(np.mean(data)), float(np.mean(data)))

    arr = np.array(data)
    rng = np.random.default_rng(42)
    boot_means = np.array(
        [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    )

    alpha = (1 - ci) / 2
    lower = float(np.percentile(boot_means, 100 * alpha))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha)))
    return (lower, upper)


def _log_summary(name: str, results: List[Dict], total_time: float) -> None:
    """Log structured summary of experiment results."""
    for r in results:
        logger.info(
            "Condition result",
            condition=r["condition"],
            success_mean=f"{r['eval_success_mean']:.1%}",
            success_std=f"{r['eval_success_std']:.1%}",
            reward_mean=f"{r['eval_reward_mean']:.1f}",
            reward_std=f"{r['eval_reward_std']:.1f}",
        )
    logger.info("Experiment complete", experiment=name, total_time=f"{total_time:.0f}s")

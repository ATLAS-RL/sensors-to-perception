"""
Multi-seed, multi-condition runner for exp-4 emergent-foveation experiments.

A "condition" is a (mask_policy, mask_beta) pair. The runner trains each
condition over a seed list with resumability (cached results.json per seed
are reloaded, not re-run).
"""

from __future__ import annotations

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

from exp4.training.trainer import train_single_run

logger = get_logger(__name__)


Condition = Tuple[str, str, Optional[float]]  # (name, mask_policy, mask_beta)


class ExperimentRunner:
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
        wandb_project: str = "exp-4-emergent-foveation",
        wandb_notes: Optional[str] = None,
        wandb_tags: Optional[List[str]] = None,
        campaign: Optional[Path] = None,
        total_timesteps: Optional[int] = None,
        mask_sigma_max: Optional[float] = None,
        mask_pyramid_levels: Optional[int] = None,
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
        self.total_timesteps = total_timesteps
        self.mask_sigma_max = mask_sigma_max
        self.mask_pyramid_levels = mask_pyramid_levels
        if self.campaign is not None:
            write_campaign_artifacts(self.campaign, cfg)

    def run_condition(
        self,
        name: str,
        mask_policy: str,
        mask_beta: Optional[float],
        seeds: List[int],
        experiment_name: str = "exp",
    ) -> Dict[str, Any]:
        logger.info(
            "Running condition",
            condition=name,
            mask_policy=mask_policy,
            mask_beta=mask_beta,
        )

        condition_dir = self.output_dir / experiment_name / name.replace(" ", "_").lower()
        if self.campaign is None:
            condition_dir.mkdir(parents=True, exist_ok=True)

        seed_results: List[Dict] = []
        for i, seed in enumerate(seeds):
            if self.campaign is not None:
                sd = make_seed_dir(self.campaign, name, seed)
                result_path = sd / "results.json"
            else:
                sd = None
                result_path = condition_dir / f"seed_{seed}" / "results.json"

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
                extra_tags=[mask_policy] + self.wandb_tags,
                enabled=self.use_wandb,
                output_dir=str(sd) if sd is not None else str(condition_dir),
                seed_dir=sd,
            )

            t0 = time.time()
            result = train_single_run(
                cfg=self.cfg,
                seed=seed,
                mask_policy=mask_policy,
                mask_beta=mask_beta,
                mask_sigma_max=self.mask_sigma_max,
                mask_pyramid_levels=self.mask_pyramid_levels,
                device=self.device,
                use_dummy_env=self.use_dummy_env,
                checkpoint_interval=self.checkpoint_interval,
                checkpoint_eval_episodes=self.checkpoint_eval_episodes,
                final_eval_episodes=self.final_eval_episodes,
                wandb_run=wandb_run,
                total_timesteps=self.total_timesteps,
            )
            elapsed = time.time() - t0
            result["condition"] = name
            result["elapsed_seconds"] = float(elapsed)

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

            result_path.parent.mkdir(parents=True, exist_ok=True)
            with open(result_path, "w") as f:
                json.dump(result, f, indent=2, default=str)
            seed_results.append(result)

        eval_successes = [r["eval_success_rate"] for r in seed_results]
        eval_rewards = [r["eval_avg_reward"] for r in seed_results]

        return {
            "condition": name,
            "mask_policy": mask_policy,
            "mask_beta": mask_beta,
            "seeds": seeds,
            "seed_results": seed_results,
            "eval_success_mean": float(np.mean(eval_successes)),
            "eval_success_std": float(np.std(eval_successes)),
            "eval_reward_mean": float(np.mean(eval_rewards)),
            "eval_reward_std": float(np.std(eval_rewards)),
        }

    def run_experiment(
        self,
        conditions: List[Condition],
        seeds: List[int],
        experiment_name: str = "exp",
    ) -> Dict[str, Any]:
        logger.info(
            "Starting experiment",
            experiment=experiment_name,
            conditions=len(conditions),
            seeds_count=len(seeds),
            timesteps=self.total_timesteps or self.cfg.training.total_timesteps,
            device=self.device,
        )

        all_results: List[Dict] = []
        t_exp = time.time()
        for name, policy, beta in conditions:
            all_results.append(
                self.run_condition(
                    name=name,
                    mask_policy=policy,
                    mask_beta=beta,
                    seeds=seeds,
                    experiment_name=experiment_name,
                )
            )

        total_time = time.time() - t_exp
        results_path = self.output_dir / experiment_name / "results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(
                {
                    "experiment": experiment_name,
                    "total_time_seconds": total_time,
                    "conditions": all_results,
                },
                f,
                indent=2,
                default=str,
            )
        return {
            "experiment": experiment_name,
            "total_time_seconds": total_time,
            "conditions": all_results,
        }

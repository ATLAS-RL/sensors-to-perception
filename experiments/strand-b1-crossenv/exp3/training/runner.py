"""
Multi-seed, multi-condition runner for exp-3 foveated-vision experiments.

A "condition" is a (gaze_policy, fovea_hp) pair. The runner trains each
condition over a seed list with resumability.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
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

from exp3.sensory import FoveaHP
from exp3.training.trainer import train_single_run

logger = get_logger(__name__)


class ExperimentRunner:
    """Runs multi-seed, multi-condition fovea experiments."""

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
        wandb_project: str = "exp-3-foveated-vision",
        wandb_notes: Optional[str] = None,
        wandb_tags: Optional[List[str]] = None,
        campaign: Optional[Path] = None,
        total_timesteps: Optional[int] = None,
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
        if self.campaign is not None:
            write_campaign_artifacts(self.campaign, cfg)

    def run_condition(
        self,
        name: str,
        gaze_policy: str,
        seeds: List[int],
        experiment_name: str = "exp",
        fovea_hp: Optional[FoveaHP] = None,
        kwargs: Optional[Dict] = None,
        seed_output_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run all seeds for a single condition (gaze_policy + fovea_hp).

        When ``seed_output_dir`` is given (single-seed odysseus-style dispatch),
        ``results.json`` + the progress sidecar land directly in that directory,
        bypassing the campaign / condition_dir path derivation so the resume
        sentinel, sidecar, and results.json all agree on ``seed_output_dir``.
        """
        logger.info("Running condition", condition=name, gaze_policy=gaze_policy)

        condition_dir = self.output_dir / experiment_name / name.replace(" ", "_").lower()
        if self.campaign is None and seed_output_dir is None:
            condition_dir.mkdir(parents=True, exist_ok=True)

        seed_results: List[Dict] = []
        for i, seed in enumerate(seeds):
            if seed_output_dir is not None:
                sd = Path(seed_output_dir)
                sd.mkdir(parents=True, exist_ok=True)
                result_path = sd / "results.json"
            elif self.campaign is not None:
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
                extra_tags=[gaze_policy] + self.wandb_tags,
                enabled=self.use_wandb,
                output_dir=str(sd) if sd is not None else str(condition_dir),
                seed_dir=sd,
            )

            t0 = time.time()
            result = train_single_run(
                cfg=self.cfg,
                seed=seed,
                gaze_policy=gaze_policy,
                fovea_hp=fovea_hp,
                device=self.device,
                use_dummy_env=self.use_dummy_env,
                checkpoint_interval=self.checkpoint_interval,
                checkpoint_eval_episodes=self.checkpoint_eval_episodes,
                final_eval_episodes=self.final_eval_episodes,
                wandb_run=wandb_run,
                total_timesteps=self.total_timesteps,
                output_dir=str(sd) if sd is not None else None,
                **(kwargs or {}),
            )
            elapsed = time.time() - t0

            # Attach condition metadata for clarity in downstream analysis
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
            "gaze_policy": gaze_policy,
            "fovea_hp": asdict(fovea_hp) if fovea_hp is not None else None,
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
        conditions: List[Tuple[str, str]],
        seeds: List[int],
        experiment_name: str = "exp",
        fovea_hp: Optional[FoveaHP] = None,
    ) -> Dict[str, Any]:
        """Run a full experiment across all conditions and seeds.

        Args:
            conditions: List of (name, gaze_policy) tuples. All share one fovea_hp.
            seeds: Seed list.
        """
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

        for cond in conditions:
            name, gaze_policy = cond
            cond_result = self.run_condition(
                name=name,
                gaze_policy=gaze_policy,
                seeds=seeds,
                experiment_name=experiment_name,
                fovea_hp=fovea_hp,
            )
            all_results.append(cond_result)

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

        _log_summary(experiment_name, all_results, total_time)
        return {
            "experiment": experiment_name,
            "total_time_seconds": total_time,
            "conditions": all_results,
        }


def _bootstrap_ci(data: List[float], n_boot: int = 10000, ci: float = 0.95) -> Tuple[float, float]:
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
    for r in results:
        logger.info(
            "Condition result",
            condition=r["condition"],
            gaze_policy=r["gaze_policy"],
            success_mean=f"{r['eval_success_mean']:.1%}",
            success_std=f"{r['eval_success_std']:.1%}",
            reward_mean=f"{r['eval_reward_mean']:.1f}",
            reward_std=f"{r['eval_reward_std']:.1f}",
        )
    logger.info("Experiment complete", experiment=name, total_time=f"{total_time:.0f}s")

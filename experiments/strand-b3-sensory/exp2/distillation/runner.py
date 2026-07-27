"""
Multi-seed, multi-condition experiment runner for distillation experiments.

Orchestrates teacher training and distillation across multiple conditions
and seeds, with resumability and result aggregation.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from atlas_commons import (
    get_logger,
)
from atlas_commons import seed_dir as make_seed_dir
from atlas_commons import (
    write_campaign_artifacts,
)
from omegaconf import DictConfig

from exp2.distillation.trainer import train_distillation_run, train_teacher
from exp2.training.runner import _bootstrap_ci, _log_summary

logger = get_logger(__name__)


class DistillationExperimentRunner:
    """Runs distillation experiments across multiple conditions and seeds."""

    def __init__(
        self,
        cfg: DictConfig,
        output_dir: str = "tmp",
        device: str = "auto",
        use_dummy_env: bool = False,
        checkpoint_interval: int = 10000,
        checkpoint_eval_episodes: int = 30,
        final_eval_episodes: int = 100,
        distill_cfg: Optional[Dict] = None,
        campaign: Optional[Path] = None,
    ):
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.device = device
        self.use_dummy_env = use_dummy_env
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_eval_episodes = checkpoint_eval_episodes
        self.final_eval_episodes = final_eval_episodes
        self.distill_cfg = distill_cfg or {}
        self.campaign = campaign
        if self.campaign is not None:
            write_campaign_artifacts(self.campaign, cfg)

        # WandB configuration — read from Hydra config
        logging_cfg = getattr(cfg, "logging", None)
        self._wandb_enabled = bool(logging_cfg and getattr(logging_cfg, "use_wandb", False))
        self._wandb_project = (
            getattr(logging_cfg, "wandb_project", "progressive-sensory-dev-exp")
            if logging_cfg
            else "progressive-sensory-dev-exp"
        )

    def run_experiment(
        self,
        conditions: List[Tuple],
        seeds: List[int],
        experiment_name: str = "exp",
    ) -> Dict[str, Any]:
        """
        Run a full distillation experiment across all conditions and seeds.

        Args:
            conditions: List of (name, mode) or (name, mode, extra_kwargs) tuples.
                mode is one of: "pixel_baseline", "symbolic_baseline",
                "distill_q_values", "auxiliary_prediction", "progressive_withdrawal".
            seeds: List of random seeds.
            experiment_name: Name for output directory grouping.

        Returns:
            Dict with config, timing, and per-condition results.
        """
        logger.info(
            "Starting distillation experiment",
            experiment=experiment_name,
            conditions=len(conditions),
            seeds_count=len(seeds),
            seeds=seeds,
            timesteps=self.cfg.training.total_timesteps,
            device=self.device,
        )

        experiment_start = time.time()

        # Check if any condition needs a teacher
        needs_teacher = any(
            (cond[1] if len(cond) >= 2 else "") == "distill_q_values" for cond in conditions
        )

        # Teachers live inside the campaign when routing through runs/, else tmp/
        teacher_dir = (
            (self.campaign / "teachers")
            if self.campaign is not None
            else self.output_dir / experiment_name / "teachers"
        )
        teacher_paths = {}

        # Phase 1: Train teachers
        if needs_teacher:
            logger.info("Phase 1: Training teachers", seeds_count=len(seeds))
            for seed in seeds:
                teacher_path = teacher_dir / f"seed_{seed}" / "teacher.pt"
                teacher_paths[seed] = str(teacher_path)

                if teacher_path.exists():
                    logger.info("Teacher cached", seed=seed)
                    continue

                teacher_path.parent.mkdir(parents=True, exist_ok=True)
                logger.info("Training teacher", seed=seed)

                t0 = time.time()
                train_teacher(
                    cfg=self.cfg,
                    seed=seed,
                    device=self.device,
                    save_path=str(teacher_path),
                    use_dummy_env=self.use_dummy_env,
                    wandb_cfg={
                        "project": self._wandb_project,
                        "experiment_name": experiment_name,
                        "enabled": self._wandb_enabled,
                    },
                )
                elapsed = time.time() - t0
                logger.info("Teacher trained", seed=seed, elapsed=f"{elapsed:.0f}s")

        # Phase 2: Train all conditions
        all_results = []

        for cond in conditions:
            if len(cond) == 3:
                name, cond_mode, extra_kwargs = cond
            else:
                name, cond_mode = cond[0], cond[1]
                extra_kwargs = {}

            logger.info("Running condition", condition=name, mode=cond_mode)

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

                teacher_path = teacher_paths.get(seed) if cond_mode == "distill_q_values" else None

                t0 = time.time()
                result = train_distillation_run(
                    cfg=self.cfg,
                    mode=cond_mode,
                    seed=seed,
                    device=self.device,
                    distill_cfg={**self.distill_cfg, **extra_kwargs},
                    teacher_path=teacher_path,
                    use_dummy_env=self.use_dummy_env,
                    checkpoint_interval=self.checkpoint_interval,
                    checkpoint_eval_episodes=self.checkpoint_eval_episodes,
                    final_eval_episodes=self.final_eval_episodes,
                    wandb_cfg={
                        "project": self._wandb_project,
                        "experiment_name": experiment_name,
                        "enabled": self._wandb_enabled,
                    },
                    seed_dir=sd,
                    condition_name=name,
                )
                elapsed = time.time() - t0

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

            all_results.append(
                {
                    "condition": name,
                    "mode": cond_mode,
                    "seeds": seeds,
                    "seed_results": seed_results,
                    "eval_success_mean": float(np.mean(eval_successes)),
                    "eval_success_std": float(np.std(eval_successes)),
                    "eval_success_ci": _bootstrap_ci(eval_successes),
                    "eval_reward_mean": float(np.mean(eval_rewards)),
                    "eval_reward_std": float(np.std(eval_rewards)),
                    "eval_reward_ci": _bootstrap_ci(eval_rewards),
                }
            )

        total_time = time.time() - experiment_start

        # Save aggregate results. When a campaign is active, write inside the
        # campaign dir (which all workers share via CIFS). Otherwise fall back
        # to the legacy tmp/<experiment>/ path.
        if self.campaign is not None:
            results_path = self.campaign / f"aggregate_{experiment_name}.json"
        else:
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
                "distill_cfg": self.distill_cfg,
            },
            "total_time_seconds": total_time,
            "conditions": all_results,
        }

        try:
            with open(results_path, "w") as f:
                json.dump(output_data, f, indent=2, default=str)
        except PermissionError as e:
            # On CIFS with UID-mapping across Mac (uid=501) and workers
            # (uid=1000), a stale aggregate file can be unwriteable from the
            # other side. Per-seed results.json files are the source of truth,
            # so don't fail the whole experiment over the convenience roll-up.
            logger.warning(
                "Could not write aggregate results.json; per-seed files remain authoritative.",
                path=str(results_path),
                err=str(e),
            )

        _log_summary(experiment_name, all_results, total_time)

        return output_data

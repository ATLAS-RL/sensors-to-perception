"""Crafter cross-env sensory evaluator for Stage 2.

Mirrors `SensoryScheduleEvaluator` but substitutes the Crafter env for
Craftax-Classic. Phase 2's central claim — that search methods lose to
fixed baselines on the sensory-schedule space after winner's-curse
correction — is tested here on a different pixel environment with the
same task distribution to rule out Craftax-specific artifacts.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from exp0.baselines.fixed_weights import get_fixed_chromosome
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult
from exp0.training.trainer import evaluate_chromosome


def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


class CrafterSensoryEvaluator:
    """Evaluates a 13-gene schedule on Crafter under extrinsic-only rewards."""

    def __init__(
        self,
        image_size: Optional[tuple] = None,
        agent_config: Optional[Dict[str, Any]] = None,
        reward_config: Optional[Dict[str, Any]] = None,
        training_episodes: int = 50,
        eval_episodes: int = 20,
        max_steps_per_episode: int = 500,
        device: str = "cpu",
        verbose: bool = False,
    ):
        self.image_size = image_size
        self.agent_config = agent_config or {}
        self.reward_config = reward_config or {}
        self.training_episodes = training_episodes
        self.eval_episodes = eval_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.device = _resolve_device(device)
        self.verbose = verbose
        self.evaluations_count = 0
        self._reward_chromosome = get_fixed_chromosome("extrinsic_only")

    def _make_wrapped_env(self, schedule):
        from exp1.environments.crafter_wrapper import make_crafter_env
        from exp1.sensory import StepCountingDevelopmentalWrapper

        base = make_crafter_env(
            image_size=self.image_size,
            max_episode_steps=self.max_steps_per_episode,
        )
        total_steps = max(1, int(self.training_episodes) * int(self.max_steps_per_episode))
        return StepCountingDevelopmentalWrapper(base, schedule, total_steps=total_steps)

    def __call__(
        self,
        chromosome: RewardWeightChromosome,
        progress_callback=None,
    ) -> FitnessResult:
        self.evaluations_count += 1

        from exp1.design_spaces.sensory_schedules import SensoryScheduleSpace

        schedule = SensoryScheduleSpace().materialize(chromosome)

        env = self._make_wrapped_env(schedule)
        try:
            result = evaluate_chromosome(
                chromosome=self._reward_chromosome,
                env=env,
                agent_config=self.agent_config,
                reward_config=self.reward_config,
                training_episodes=self.training_episodes,
                eval_episodes=self.eval_episodes,
                max_steps_per_episode=self.max_steps_per_episode,
                device=self.device,
                callback=progress_callback,
            )
        finally:
            try:
                env.close()
            except Exception:
                pass

        return result

    def close(self) -> None:
        pass

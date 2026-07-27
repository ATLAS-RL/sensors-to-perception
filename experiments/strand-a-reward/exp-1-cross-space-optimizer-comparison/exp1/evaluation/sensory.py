"""Sensory-schedule evaluator for Phase 2.

Runs the same Craftax DDQN pipeline as Phase 1's `CraftaxEvaluator`, but:

  1. The incoming 13-gene chromosome is materialized into an exp-2
     `SensorySchedule` and used to wrap the env with
     `StepCountingDevelopmentalWrapper`. The wrapper drives
     `set_progress(step / max(1, total_steps - 1))` from its own
     observation count, so the trainer (vendored from exp-0) doesn't
     need a progress hook.

  2. Reward weights are frozen to `extrinsic_only` (all intrinsic = 0)
     via `get_fixed_chromosome`. Phase 2's research question is
     "does the optimizer ranking change on the sensory design space" —
     not "do intrinsic rewards help on top of curricula". Keeping
     rewards frozen isolates the sensory variable.

Returns the same `FitnessResult` shape as Phase 1 so optimizers and
`_Tracer` consume Phase 2 evaluations without any changes.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from exp0.baselines.fixed_weights import get_fixed_chromosome
from exp0.environments.craftax_wrapper import make_craftax_env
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


class SensoryScheduleEvaluator:
    """Evaluates a 13-gene sensory-schedule chromosome under extrinsic-only rewards."""

    def __init__(
        self,
        variant: str = "classic",
        image_size: Optional[tuple] = None,
        agent_config: Optional[Dict[str, Any]] = None,
        reward_config: Optional[Dict[str, Any]] = None,
        training_episodes: int = 50,
        eval_episodes: int = 20,
        max_steps_per_episode: int = 500,
        device: str = "cpu",
        verbose: bool = False,
    ):
        self.variant = variant
        self.image_size = image_size
        self.agent_config = agent_config or {}
        self.reward_config = reward_config or {}
        self.training_episodes = training_episodes
        self.eval_episodes = eval_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.device = _resolve_device(device)
        self.verbose = verbose
        self.evaluations_count = 0

        # Reward chromosome is fixed across every call — rewards are not the
        # variable under study in Phase 2. Built once so each call just pays
        # the training cost.
        self._reward_chromosome = get_fixed_chromosome("extrinsic_only")

    def _make_wrapped_env(self, schedule):
        """Return a fresh Craftax env wrapped with a per-chromosome schedule.

        A new env per evaluation matches `FitnessEvaluator`'s single-env
        reuse semantics closely enough: both reset state between calls.
        The wrapper advances progress via its observation counter.
        """
        from exp1.sensory import StepCountingDevelopmentalWrapper

        base = make_craftax_env(
            variant=self.variant,
            image_size=self.image_size,
            max_episode_steps=self.max_steps_per_episode,
        )
        total_steps = max(1, int(self.training_episodes) * int(self.max_steps_per_episode))
        return StepCountingDevelopmentalWrapper(base, schedule, total_steps=total_steps)

    def __call__(self, chromosome: RewardWeightChromosome) -> FitnessResult:
        self.evaluations_count += 1

        # Local import so the space drives the sensory package import.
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
            )
        finally:
            try:
                env.close()
            except Exception:
                pass

        return result

    def close(self) -> None:
        # No persistent env to tear down; each call constructs and closes its own.
        pass

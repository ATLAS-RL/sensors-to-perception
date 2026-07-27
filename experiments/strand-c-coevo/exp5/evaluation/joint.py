"""CoevolutionEvaluator — fitness function for the joint (reward × sensory) design space.

Decodes a normalized vector `x ∈ [0, 1]^18` into (chromosome, schedule), builds a
Craftax env wrapped with `AutoProgressDevelopmentalWrapper`, trains a DDQN agent
using exp-0's trainer with the decoded reward weights, and returns a `FitnessResult`
with the standard 0.4·success + 0.3·efficiency + 0.3·reward fitness formula.

This is the production evaluator for Phase 1–3. For Mac smoke tests, use
`exp5.evaluation.mock.MockEvaluator` instead.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from exp0.environments.craftax_wrapper import make_craftax_env
from exp0.ga.evolution import FitnessResult
from exp0.training.trainer import evaluate_chromosome

from exp5.design_spaces.joint import JointDesignSpace
from exp5.sensory.auto_progress_wrapper import AutoProgressDevelopmentalWrapper


class CoevolutionEvaluator:
    """Fitness evaluator for the joint reward × sensory design space.

    Signature matches the generic `EvalFn = Callable[[np.ndarray], FitnessResult]`
    used by all exp-5 optimizers.
    """

    def __init__(
        self,
        space: JointDesignSpace,
        variant: str = "classic",
        training_episodes: int = 100,
        eval_episodes: int = 80,
        max_steps_per_episode: int = 500,
        device: str = "cuda",
        agent_config: Optional[Dict[str, Any]] = None,
        reward_config: Optional[Dict[str, Any]] = None,
        progress_mode: str = "linear",
        verbose: bool = False,
    ):
        self.space = space
        self.variant = variant
        self.training_episodes = int(training_episodes)
        self.eval_episodes = int(eval_episodes)
        self.max_steps_per_episode = int(max_steps_per_episode)
        self.device = device
        self.agent_config = agent_config or {}
        self.reward_config = reward_config or {}
        self.progress_mode = progress_mode
        self.verbose = verbose
        self.evaluations_count = 0

    @property
    def total_training_steps(self) -> int:
        """Upper-bound step count used for `progress = step / total` linear schedule."""
        return self.training_episodes * self.max_steps_per_episode

    def __call__(self, x: np.ndarray) -> FitnessResult:
        self.evaluations_count += 1
        chromosome, schedule = self.space.decode(x)

        # Build a fresh env per call: the sensory wrapper carries per-schedule state
        # (progress counter, schedule itself) that must not leak across evaluations.
        base_env = make_craftax_env(
            variant=self.variant,
            max_episode_steps=self.max_steps_per_episode,
        )
        wrapped_env = AutoProgressDevelopmentalWrapper(
            base_env,
            schedule,
            total_training_steps=self.total_training_steps,
            mode=self.progress_mode,
        )

        try:
            result = evaluate_chromosome(
                chromosome=chromosome,
                env=wrapped_env,
                agent_config=self.agent_config,
                reward_config=self.reward_config,
                training_episodes=self.training_episodes,
                eval_episodes=self.eval_episodes,
                max_steps_per_episode=self.max_steps_per_episode,
                device=self.device,
            )
        finally:
            try:
                wrapped_env.close()
            except Exception:
                pass

        return result

    def close(self) -> None:
        pass

"""MinAtar cross-env evaluator for Phase 3 reward-weight retrains.

Mirrors `CrafterSensoryEvaluator` but for the Phase 1 reward-weight design
space: takes a 5-D `RewardWeightChromosome` directly (no sensory-schedule
materialisation, no developmental wrapper) and trains the DDQN under the
chromosome's intrinsic-reward weights on a MinAtar substrate.

The encoder is reconfigured for 10x10xN binary planes via
`MINATAR_AGENT_CONFIG` -- the standard Young & Tian (2019) MinAtar conv
config (3x3 stride 1, two layers, 128-dim feature head). This keeps the
"protocol is encoder-agnostic" claim observable in code rather than implicit.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult
from exp0.training.trainer import evaluate_chromosome

MINATAR_AGENT_CONFIG: Dict[str, Any] = {
    "network": {
        "encoder": {
            "input_channels": 4,
            "input_height": 10,
            "input_width": 10,
            "conv_channels": [16, 32],
            "kernel_sizes": [3, 3],
            "strides": [1, 1],
            "feature_dim": 128,
        }
    }
}


def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


class MinatarRewardEvaluator:
    """Evaluates a 5-gene reward-weight chromosome on MinAtar/Breakout."""

    def __init__(
        self,
        game: str = "breakout",
        agent_config: Optional[Dict[str, Any]] = None,
        reward_config: Optional[Dict[str, Any]] = None,
        training_episodes: int = 50,
        eval_episodes: int = 20,
        max_steps_per_episode: int = 500,
        device: str = "cpu",
        sticky_action_prob: float = 0.1,
        difficulty_ramping: bool = True,
        verbose: bool = False,
    ):
        self.game = game
        merged_agent_config: Dict[str, Any] = dict(MINATAR_AGENT_CONFIG)
        if agent_config:
            merged_agent_config.update(agent_config)
        self.agent_config = merged_agent_config
        self.reward_config = reward_config or {}
        self.training_episodes = training_episodes
        self.eval_episodes = eval_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.device = _resolve_device(device)
        self.sticky_action_prob = sticky_action_prob
        self.difficulty_ramping = difficulty_ramping
        self.verbose = verbose
        self.evaluations_count = 0

    def _make_env(self, seed: Optional[int] = None):
        from exp1.environments.minatar_wrapper import make_minatar_env

        return make_minatar_env(
            game=self.game,
            max_episode_steps=self.max_steps_per_episode,
            sticky_action_prob=self.sticky_action_prob,
            difficulty_ramping=self.difficulty_ramping,
            seed=seed,
        )

    def __call__(
        self,
        chromosome: RewardWeightChromosome,
        progress_callback=None,
    ) -> FitnessResult:
        self.evaluations_count += 1

        env = self._make_env()
        try:
            result = evaluate_chromosome(
                chromosome=chromosome,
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

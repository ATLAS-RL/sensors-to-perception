"""
Fitness Evaluator for GA chromosomes.

Provides evaluation interface for the evolution engine.
"""

from typing import Any, Callable, Dict, Optional

import torch

from ..environments.craftax_wrapper import make_craftax_env
from ..ga.chromosome import RewardWeightChromosome
from ..ga._types import FitnessResult
import logging
get_logger = logging.getLogger
from .trainer import evaluate_chromosome

logger = get_logger(__name__)


def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    return device


class FitnessEvaluator:
    """Evaluates chromosome fitness by training and testing DQN agents."""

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
        self._env = None

    def _get_env(self):
        if self._env is None:
            self._env = make_craftax_env(
                variant=self.variant,
                image_size=self.image_size,
                max_episode_steps=self.max_steps_per_episode,
            )
        return self._env

    def __call__(self, chromosome: RewardWeightChromosome) -> FitnessResult:
        self.evaluations_count += 1
        if self.verbose:
            weights = chromosome.get_scaled_weights()
            logger.debug(
                "Evaluating chromosome",
                eval_num=self.evaluations_count,
                **weights,
            )

        env = self._get_env()
        result = evaluate_chromosome(
            chromosome=chromosome,
            env=env,
            agent_config=self.agent_config,
            reward_config=self.reward_config,
            training_episodes=self.training_episodes,
            eval_episodes=self.eval_episodes,
            max_steps_per_episode=self.max_steps_per_episode,
            device=self.device,
        )

        if self.verbose:
            fitness = result.compute_fitness()
            logger.debug(
                "Evaluation result",
                success_rate=f"{result.success_rate:.2%}",
                efficiency=f"{result.efficiency:.4f}",
                avg_reward=f"{result.average_reward:.4f}",
                fitness=f"{fitness:.4f}",
            )

        return result

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def create_fitness_function(self) -> Callable[[RewardWeightChromosome], FitnessResult]:
        return self


class CachedEvaluator:
    """Evaluator with result caching."""

    def __init__(self, base_evaluator: FitnessEvaluator, cache_size: int = 100):
        self.base_evaluator = base_evaluator
        self.cache_size = cache_size
        self.cache: Dict[int, FitnessResult] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def __call__(self, chromosome: RewardWeightChromosome) -> FitnessResult:
        key = hash(chromosome)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        self.cache_misses += 1
        result = self.base_evaluator(chromosome)
        if len(self.cache) >= self.cache_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        self.cache[key] = result
        return result

    def get_cache_stats(self) -> Dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": self.cache_hits / total if total > 0 else 0.0,
            "cache_size": len(self.cache),
        }


class BatchEvaluator:
    """Evaluator that processes chromosomes in batches."""

    def __init__(
        self,
        base_evaluator: FitnessEvaluator,
        batch_callback: Optional[Callable[[int, int, FitnessResult], None]] = None,
    ):
        self.base_evaluator = base_evaluator
        self.batch_callback = batch_callback
        self.current_batch_size = 0
        self.current_index = 0

    def evaluate_batch(self, chromosomes: list) -> list:
        self.current_batch_size = len(chromosomes)
        results = []
        for i, chromosome in enumerate(chromosomes):
            self.current_index = i
            result = self.base_evaluator(chromosome)
            results.append(result)
            if self.batch_callback is not None:
                self.batch_callback(i, len(chromosomes), result)
        return results


def create_evaluator(config: Dict[str, Any]) -> FitnessEvaluator:
    task_config = config.get("task", {}).get("craftax", {})
    training_config = config.get("training", {})
    experiment_config = config.get("experiment", {})

    return FitnessEvaluator(
        variant=task_config.get("variant", "classic"),
        image_size=tuple(task_config["image_size"]) if task_config.get("image_size") else None,
        agent_config=config.get("agent", {}),
        reward_config=config.get("reward", {}),
        training_episodes=training_config.get("episodes_per_eval", 50),
        eval_episodes=20,
        max_steps_per_episode=training_config.get("max_steps_per_episode", 500),
        device=experiment_config.get("device", "auto"),
    )

"""
Trainer for DQN agents with composite rewards.

Handles single chromosome training and metric collection.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..agents.dqn_agent import DQNAgent, DQNConfig
from ..ga.chromosome import RewardWeightChromosome
from ..ga.evolution import FitnessResult
from ..rewards.composite import CompositeReward, CompositeRewardFactory, RewardWeights


def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    return device


@dataclass
class EpisodeResult:
    total_reward: float
    extrinsic_reward: float
    intrinsic_reward: float
    steps: int
    success: bool
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingMetrics:
    episodes_completed: int
    total_steps: int
    average_reward: float
    average_episode_length: float
    success_rate: float
    efficiency: float
    average_loss: float
    average_td_error: float
    reward_breakdown: Dict[str, float] = field(default_factory=dict)


class Trainer:
    """Trainer for DQN agent with chromosome-defined reward weights."""

    def __init__(
        self,
        env,
        agent_config: Dict[str, Any],
        reward_config: Dict[str, Any],
        max_steps_per_episode: int = 500,
        target_steps: int = 100,
        device: str = "cpu",
    ):
        self.env = env
        self.agent_config = agent_config
        self.reward_config = reward_config
        self.max_steps_per_episode = max_steps_per_episode
        self.target_steps = target_steps
        self.device = _resolve_device(device)

        obs_space = env.observation_space
        self.obs_shape = obs_space.shape
        self.num_actions = env.action_space.n

        self.reward_factory = CompositeRewardFactory(
            obs_shape=self.obs_shape,
            num_actions=self.num_actions,
            intrinsic_config=reward_config,
            device=self.device,
        )

        norm_config = reward_config.get("normalization", {})
        self.normalize_rewards = norm_config.get("enabled", False)
        clip_range_val = norm_config.get("clip_range", None)
        self.reward_clip_range = tuple(clip_range_val) if clip_range_val else None

        self.agent: Optional[DQNAgent] = None
        self.composite_reward: Optional[CompositeReward] = None
        self.episode_results: List[EpisodeResult] = []
        self.training_losses: List[float] = []
        self.training_td_errors: List[float] = []

    def _flatten_agent_config(self) -> Dict[str, Any]:
        flat = {}
        cfg = self.agent_config

        network = cfg.get("network", {})
        encoder = network.get("encoder", {})
        if "feature_dim" in encoder:
            flat["encoder_feature_dim"] = encoder["feature_dim"]
        if "conv_channels" in encoder:
            flat["conv_channels"] = tuple(encoder["conv_channels"])
        if "kernel_sizes" in encoder:
            flat["kernel_sizes"] = tuple(encoder["kernel_sizes"])
        if "strides" in encoder:
            flat["strides"] = tuple(encoder["strides"])

        q_network = network.get("q_network", {})
        if "hidden_dims" in q_network:
            flat["hidden_dims"] = tuple(q_network["hidden_dims"])
        if "dueling" in q_network:
            flat["dueling"] = q_network["dueling"]
        if "noisy" in q_network:
            flat["noisy"] = q_network["noisy"]

        learning = cfg.get("learning", {})
        for key in (
            "learning_rate",
            "gamma",
            "batch_size",
            "buffer_size",
            "learning_starts",
            "train_frequency",
            "gradient_steps",
        ):
            if key in learning:
                flat[key] = learning[key]

        target = cfg.get("target", {})
        if "update_frequency" in target:
            flat["target_update_frequency"] = target["update_frequency"]
        if "tau" in target:
            flat["tau"] = target["tau"]

        exploration = cfg.get("exploration", {})
        for key in ("epsilon_start", "epsilon_end", "epsilon_decay_steps"):
            if key in exploration:
                flat[key] = exploration[key]

        if "double_dqn" in cfg:
            flat["double_dqn"] = cfg["double_dqn"]

        return flat

    def setup_for_chromosome(self, chromosome: RewardWeightChromosome) -> None:
        flat_config = self._flatten_agent_config()

        config = DQNConfig(
            input_channels=self.obs_shape[2] if len(self.obs_shape) == 3 else self.obs_shape[0],
            input_height=self.obs_shape[0] if len(self.obs_shape) == 3 else self.obs_shape[1],
            input_width=self.obs_shape[1] if len(self.obs_shape) == 3 else self.obs_shape[2],
            num_actions=self.num_actions,
            device=self.device,
            **{k: v for k, v in flat_config.items() if hasattr(DQNConfig, k)},
        )
        self.agent = DQNAgent(config)

        weights = RewardWeights.from_dict(chromosome.get_scaled_weights())
        self.composite_reward = self.reward_factory.create(
            weights=weights,
            normalize_total=self.normalize_rewards,
            clip_range=self.reward_clip_range,
        )

        self.episode_results.clear()
        self.training_losses.clear()
        self.training_td_errors.clear()

    def run_episode(self, training: bool = True) -> EpisodeResult:
        obs, info = self.env.reset()
        self.composite_reward.reset()

        total_reward = 0.0
        extrinsic_total = 0.0
        intrinsic_total = 0.0
        steps = 0
        success = False

        for step in range(self.max_steps_per_episode):
            action = self.agent.select_action(obs, deterministic=not training)
            next_obs, extrinsic_reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            reward_info = self.composite_reward.compute(
                obs, action, next_obs, extrinsic_reward, info
            )
            self.composite_reward.update(obs, action, next_obs, info)
            self.agent.store_transition(obs, action, reward_info.total, next_obs, done)

            if training:
                train_result = self.agent.train_step()
                if train_result is not None:
                    self.training_losses.append(train_result["loss"])
                    self.training_td_errors.append(train_result["td_error"])

            total_reward += reward_info.total
            extrinsic_total += reward_info.extrinsic
            intrinsic_total += reward_info.intrinsic_total
            steps += 1
            obs = next_obs

            if done:
                success = info.get("success", False)
                break

        result = EpisodeResult(
            total_reward=total_reward,
            extrinsic_reward=extrinsic_total,
            intrinsic_reward=intrinsic_total,
            steps=steps,
            success=success,
            info=info,
        )
        self.episode_results.append(result)
        return result

    def train(
        self,
        num_episodes: int,
        callback: Optional[callable] = None,
        max_total_steps: Optional[int] = None,
    ) -> TrainingMetrics:
        total_steps = 0
        for episode in range(num_episodes):
            result = self.run_episode(training=True)
            total_steps += result.steps
            if callback is not None:
                callback(episode, result)
            if max_total_steps is not None and total_steps >= max_total_steps:
                break
        return self.get_metrics()

    def evaluate(self, num_episodes: int) -> TrainingMetrics:
        eval_results = []
        for _ in range(num_episodes):
            obs, info = self.env.reset()
            self.composite_reward.reset()
            total_reward = 0.0
            extrinsic_total = 0.0
            intrinsic_total = 0.0
            steps = 0
            success = False

            for step in range(self.max_steps_per_episode):
                action = self.agent.select_action(obs, deterministic=True)
                next_obs, extrinsic_reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                reward_info = self.composite_reward.compute(
                    obs, action, next_obs, extrinsic_reward, info
                )
                total_reward += reward_info.total
                extrinsic_total += reward_info.extrinsic
                intrinsic_total += reward_info.intrinsic_total
                steps += 1
                obs = next_obs

                if done:
                    success = info.get("success", False)
                    break

            eval_results.append(
                EpisodeResult(
                    total_reward=total_reward,
                    extrinsic_reward=extrinsic_total,
                    intrinsic_reward=intrinsic_total,
                    steps=steps,
                    success=success,
                )
            )

        return self._compute_metrics_from_results(eval_results)

    def get_metrics(self) -> TrainingMetrics:
        return self._compute_metrics_from_results(self.episode_results)

    def _compute_metrics_from_results(self, results: List[EpisodeResult]) -> TrainingMetrics:
        if not results:
            return TrainingMetrics(
                episodes_completed=0,
                total_steps=0,
                average_reward=0.0,
                average_episode_length=0.0,
                success_rate=0.0,
                efficiency=0.0,
                average_loss=0.0,
                average_td_error=0.0,
            )

        total_steps = sum(r.steps for r in results)
        successes = sum(1 for r in results if r.success)
        successful_steps = [r.steps for r in results if r.success]

        if successful_steps:
            avg_successful_steps = np.mean(successful_steps)
            efficiency = np.clip(
                1.0 - (avg_successful_steps - self.target_steps) / self.max_steps_per_episode,
                0.0,
                1.0,
            )
        else:
            avg_steps = np.mean([r.steps for r in results])
            efficiency = avg_steps / self.max_steps_per_episode * 0.5

        return TrainingMetrics(
            episodes_completed=len(results),
            total_steps=total_steps,
            average_reward=np.mean([r.total_reward for r in results]),
            average_episode_length=np.mean([r.steps for r in results]),
            success_rate=successes / len(results),
            efficiency=efficiency,
            average_loss=np.mean(self.training_losses) if self.training_losses else 0.0,
            average_td_error=np.mean(self.training_td_errors) if self.training_td_errors else 0.0,
            reward_breakdown={
                "extrinsic": np.mean([r.extrinsic_reward for r in results]),
                "intrinsic": np.mean([r.intrinsic_reward for r in results]),
            },
        )

    def get_fitness_result(self) -> FitnessResult:
        metrics = self.get_metrics()
        extrinsic_avg = metrics.reward_breakdown.get("extrinsic", metrics.average_reward)
        normalized_reward = 1.0 / (1.0 + np.exp(-extrinsic_avg / 20.0))
        survival_rate = metrics.average_episode_length / self.max_steps_per_episode

        return FitnessResult(
            success_rate=metrics.success_rate,
            efficiency=metrics.efficiency,
            average_reward=normalized_reward,
            episodes_completed=metrics.episodes_completed,
            total_steps=metrics.total_steps,
            extra_metrics={
                "average_loss": metrics.average_loss,
                "average_td_error": metrics.average_td_error,
                "average_episode_length": metrics.average_episode_length,
                "survival_rate": survival_rate,
                **metrics.reward_breakdown,
            },
        )


def evaluate_chromosome(
    chromosome: RewardWeightChromosome,
    env,
    agent_config: Dict[str, Any],
    reward_config: Dict[str, Any],
    training_episodes: int = 50,
    eval_episodes: int = 10,
    max_steps_per_episode: int = 500,
    device: str = "cpu",
    training_timesteps: Optional[int] = None,
    callback: Optional[callable] = None,
) -> FitnessResult:
    trainer = Trainer(
        env=env,
        agent_config=agent_config,
        reward_config=reward_config,
        max_steps_per_episode=max_steps_per_episode,
        device=device,
    )
    trainer.setup_for_chromosome(chromosome)
    trainer.train(
        num_episodes=training_episodes,
        max_total_steps=training_timesteps,
        callback=callback,
    )

    if eval_episodes > 0:
        eval_metrics = trainer.evaluate(num_episodes=eval_episodes)
        extrinsic_avg = eval_metrics.reward_breakdown.get("extrinsic", eval_metrics.average_reward)
        normalized_reward = 1.0 / (1.0 + np.exp(-extrinsic_avg / 20.0))
        return FitnessResult(
            success_rate=eval_metrics.success_rate,
            efficiency=eval_metrics.efficiency,
            average_reward=normalized_reward,
            episodes_completed=eval_metrics.episodes_completed,
            total_steps=eval_metrics.total_steps,
            extra_metrics={
                "average_loss": eval_metrics.average_loss,
                "average_td_error": eval_metrics.average_td_error,
                "average_episode_length": eval_metrics.average_episode_length,
                **eval_metrics.reward_breakdown,
            },
        )

    return trainer.get_fitness_result()

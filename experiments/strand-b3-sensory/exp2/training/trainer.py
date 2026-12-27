"""
Single-run training function for sensory development experiments.

Trains a DQN agent with a given sensory schedule and evaluates at
regular checkpoints and at the end of training.
"""

import os
from typing import Dict, Optional

import numpy as np
from atlas_commons import MetricTracker
from atlas_commons import seed_everything as set_all_seeds
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from exp2.agents.dqn_agent import DQNAgent, DQNConfig
from exp2.environments.craftax_wrapper import make_craftax_env
from exp2.environments.dummy_env import make_dummy_env
from exp2.rewards.composite import CompositeRewardFactory, RewardWeights
from exp2.sensory.schedule import SensorySchedule
from exp2.sensory.wrapper import DevelopmentalObservationWrapper


def _resolve_device(device: str) -> str:
    """Resolve 'auto' device to actual device string."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_single_run(
    cfg: DictConfig,
    schedule: SensorySchedule,
    progress_mode: str,
    seed: int,
    device: str = "auto",
    use_dummy_env: bool = False,
    checkpoint_interval: int = 10000,
    checkpoint_eval_episodes: int = 30,
    final_eval_episodes: int = 100,
    show_progress: bool = True,
    clear_buffer_at_step: Optional[int] = None,
    reset_epsilon_at_step: Optional[int] = None,
    reset_epsilon_to: float = 1.0,
    reset_rewards_at_step: Optional[int] = None,
    wandb_run=None,
) -> Dict:
    """
    Train a single DQN agent with a given sensory schedule and seed.

    Args:
        cfg: Hydra configuration with agent, reward, task sections.
        schedule: Sensory development schedule.
        progress_mode: How to set progress ("fixed_1.0", "fixed_0.0", "linear", "inverse").
        seed: Random seed.
        device: Device string ("auto", "cuda", "mps", "cpu").
        use_dummy_env: If True, use dummy env instead of Craftax.
        checkpoint_interval: Steps between checkpoint evaluations.
        checkpoint_eval_episodes: Episodes per checkpoint evaluation.
        final_eval_episodes: Episodes for final evaluation.
        show_progress: Whether to show tqdm progress bar.

    Returns:
        Dict with keys: seed, total_episodes, total_steps, train_success_rate,
        train_avg_reward, checkpoint_evals, eval_success_rate, eval_avg_reward,
        eval_success_std, eval_reward_std, episode_log.
    """
    device = _resolve_device(device)
    set_all_seeds(seed)

    # Create environment
    if use_dummy_env:
        env = make_dummy_env(
            max_steps=cfg.training.max_steps_per_episode,
            seed=seed,
        )
    else:
        task_cfg = cfg.task.craftax
        env_variant = os.environ.get("CRAFTAX_VARIANT")
        variant = env_variant if env_variant else task_cfg.variant
        image_size = tuple(task_cfg.image_size) if task_cfg.get("image_size") is not None else None
        env = make_craftax_env(
            variant=variant,
            image_size=image_size,
            max_episode_steps=cfg.training.max_steps_per_episode,
            seed=seed,
        )

    # Wrap with developmental observation wrapper
    wrapper = DevelopmentalObservationWrapper(env, schedule)

    # Get environment info
    obs_shape = wrapper.observation_space.shape
    num_actions = wrapper.action_space.n

    # Create DQN agent
    agent_cfg = cfg.agent
    dqn_config = DQNConfig(
        input_channels=obs_shape[2] if len(obs_shape) == 3 else obs_shape[0],
        input_height=obs_shape[0] if len(obs_shape) == 3 else obs_shape[1],
        input_width=obs_shape[1] if len(obs_shape) == 3 else obs_shape[2],
        num_actions=num_actions,
        encoder_feature_dim=agent_cfg.network.encoder.feature_dim,
        hidden_dims=tuple(agent_cfg.network.q_network.hidden_dims),
        dueling=agent_cfg.network.q_network.dueling,
        noisy=agent_cfg.network.q_network.noisy,
        learning_rate=agent_cfg.learning.learning_rate,
        gamma=agent_cfg.learning.gamma,
        batch_size=agent_cfg.learning.batch_size,
        buffer_size=agent_cfg.learning.buffer_size,
        learning_starts=agent_cfg.learning.learning_starts,
        train_frequency=agent_cfg.learning.train_frequency,
        target_update_frequency=agent_cfg.target.update_frequency,
        tau=agent_cfg.target.tau,
        epsilon_start=agent_cfg.exploration.epsilon_start,
        epsilon_end=agent_cfg.exploration.epsilon_end,
        epsilon_decay_steps=agent_cfg.exploration.epsilon_decay_steps,
        double_dqn=agent_cfg.double_dqn,
        device=device,
    )

    agent = DQNAgent(dqn_config)

    # Fixed at exp-0 FIXED_CONFIGS["hand_tuned"], matching its RewardWeights defaults.
    reward_cfg = OmegaConf.to_container(cfg.reward, resolve=True)
    reward_factory = CompositeRewardFactory(
        obs_shape=obs_shape,
        num_actions=num_actions,
        intrinsic_config=reward_cfg,
        device=device,
    )

    weights = RewardWeights(
        curiosity_weight=1.0,
        exploration_bonus=0.5,
        skill_completion_bonus=2.0,
        death_penalty_scale=5.0,
        action_entropy_weight=0.05,
    )

    norm_cfg = reward_cfg.get("normalization", {})
    composite_reward = reward_factory.create(
        weights=weights,
        normalize_total=norm_cfg.get("enabled", False),
        clip_range=(tuple(norm_cfg["clip_range"]) if norm_cfg.get("clip_range") else None),
    )

    # Training loop
    total_timesteps = cfg.training.total_timesteps
    max_steps_per_episode = cfg.training.max_steps_per_episode

    metrics = MetricTracker(window_size=100)
    global_step = 0
    episode = 0
    episode_log = []
    checkpoint_evals = []
    next_checkpoint = checkpoint_interval
    buffer_cleared = False
    epsilon_reset = False
    rewards_reset = False

    pbar = tqdm(
        total=total_timesteps, desc=f"  seed={seed}", leave=False, disable=not show_progress
    )

    while global_step < total_timesteps:
        # Set progress based on mode
        if progress_mode == "fixed_1.0":
            wrapper.set_progress(1.0)
        elif progress_mode == "fixed_0.0":
            wrapper.set_progress(0.0)
        elif progress_mode == "inverse":
            wrapper.set_progress(1.0 - global_step / max(1, total_timesteps - 1))
        else:  # "linear"
            wrapper.set_progress(global_step / max(1, total_timesteps - 1))

        obs, info = wrapper.reset()
        composite_reward.reset()

        episode_reward = 0.0
        episode_extrinsic = 0.0
        episode_steps = 0
        episode_success = False

        for step in range(max_steps_per_episode):
            action = agent.select_action(obs)
            next_obs, extrinsic_reward, terminated, truncated, info = wrapper.step(action)
            done = terminated or truncated

            reward_info = composite_reward.compute(obs, action, next_obs, extrinsic_reward, info)
            composite_reward.update(obs, action, next_obs, info)

            agent.store_transition(obs, action, reward_info.total, next_obs, done)
            agent.train_step()

            episode_reward += reward_info.total
            episode_extrinsic += extrinsic_reward
            episode_steps += 1
            global_step += 1
            pbar.update(1)

            # Clear replay buffer at sensory transition
            if clear_buffer_at_step and global_step >= clear_buffer_at_step and not buffer_cleared:
                agent.replay_buffer.clear()
                buffer_cleared = True
                if show_progress:
                    tqdm.write(f"  Buffer cleared at step {global_step}")

            # Reset epsilon for re-exploration after sensory transition
            if reset_epsilon_at_step and global_step >= reset_epsilon_at_step and not epsilon_reset:
                agent.epsilon = reset_epsilon_to
                epsilon_reset = True
                if show_progress:
                    tqdm.write(f"  Epsilon reset to {reset_epsilon_to} at step {global_step}")

            # Reset all intrinsic reward modules at sensory transition
            if reset_rewards_at_step and global_step >= reset_rewards_at_step and not rewards_reset:
                composite_reward.reset_full()
                rewards_reset = True
                if show_progress:
                    tqdm.write(f"  Rewards reset at step {global_step}")

            obs = next_obs

            # Update progress mid-episode for curriculum conditions
            if progress_mode == "linear":
                wrapper.set_progress(global_step / max(1, total_timesteps - 1))
            elif progress_mode == "inverse":
                wrapper.set_progress(1.0 - global_step / max(1, total_timesteps - 1))

            # Checkpoint evaluation
            if global_step >= next_checkpoint:
                ckpt_result = _evaluate(
                    wrapper,
                    agent,
                    composite_reward,
                    max_steps_per_episode,
                    checkpoint_eval_episodes,
                )
                ckpt_result["timestep"] = global_step
                checkpoint_evals.append(ckpt_result)
                next_checkpoint += checkpoint_interval

                if wandb_run:
                    wandb_run.log(
                        {
                            "eval/success_rate": ckpt_result["success_rate"],
                            "eval/avg_reward": ckpt_result["avg_reward"],
                        },
                        step=global_step,
                    )

            if done:
                episode_success = info.get("success", False)
                break

        episode += 1
        metrics.update("episode_reward", episode_reward)
        metrics.update("success", float(episode_success))

        pbar.set_postfix(ep=episode, suc=f"{metrics.get_average('success'):.0%}")

        episode_log.append(
            {
                "episode": episode,
                "timestep": global_step,
                "reward": float(episode_reward),
                "extrinsic": float(episode_extrinsic),
                "success": bool(episode_success),
                "length": episode_steps,
            }
        )

        if wandb_run:
            wandb_run.log(
                {
                    "episode/reward": episode_reward,
                    "episode/extrinsic": episode_extrinsic,
                    "episode/length": episode_steps,
                    "episode/success": float(episode_success),
                    "episode/avg_reward_100": metrics.get_average("episode_reward"),
                    "episode/avg_success_100": metrics.get_average("success"),
                    "episode/progress": wrapper._progress,
                    "episode/epsilon": getattr(agent, "epsilon", 0.0),
                },
                step=global_step,
            )

    pbar.close()

    # Final evaluation at full fidelity
    final_result = _evaluate(
        wrapper, agent, composite_reward, max_steps_per_episode, final_eval_episodes
    )

    if wandb_run:
        wandb_run.summary.update(
            {
                "final/eval_success_rate": final_result["success_rate"],
                "final/eval_avg_reward": final_result["avg_reward"],
                "final/total_episodes": episode,
                "final/total_steps": global_step,
                "final/train_success_rate": metrics.get_total_average("success"),
            }
        )

    env.close()

    return {
        "seed": seed,
        "total_episodes": episode,
        "total_steps": global_step,
        "train_success_rate": metrics.get_total_average("success"),
        "train_avg_reward": metrics.get_total_average("episode_reward"),
        "checkpoint_evals": checkpoint_evals,
        "eval_success_rate": final_result["success_rate"],
        "eval_avg_reward": final_result["avg_reward"],
        "eval_success_std": final_result["success_std"],
        "eval_reward_std": final_result["reward_std"],
        "eval_successes": final_result["successes"],
        "eval_rewards": final_result["rewards"],
        "episode_log": episode_log,
    }


def _evaluate(
    wrapper: DevelopmentalObservationWrapper,
    agent: DQNAgent,
    composite_reward,
    max_steps: int,
    num_episodes: int,
) -> Dict:
    """Evaluate agent at full fidelity with deterministic policy."""
    wrapper.set_progress(1.0)

    eval_rewards = []
    eval_successes = []

    for _ in range(num_episodes):
        obs, info = wrapper.reset()
        composite_reward.reset()
        ep_reward = 0.0

        for step in range(max_steps):
            action = agent.select_action(obs, deterministic=True)
            next_obs, extrinsic_reward, terminated, truncated, info = wrapper.step(action)
            done = terminated or truncated

            reward_info = composite_reward.compute(obs, action, next_obs, extrinsic_reward, info)
            ep_reward += reward_info.total
            obs = next_obs

            if done:
                break

        eval_rewards.append(float(ep_reward))
        eval_successes.append(float(info.get("success", False)))

    return {
        "success_rate": float(np.mean(eval_successes)),
        "avg_reward": float(np.mean(eval_rewards)),
        "success_std": float(np.std(eval_successes)),
        "reward_std": float(np.std(eval_rewards)),
        "successes": eval_successes,
        "rewards": eval_rewards,
    }

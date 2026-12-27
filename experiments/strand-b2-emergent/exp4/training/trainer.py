"""
Single-run training loop for exp-4 (emergent-foveation soft-mask attention).

Critical ordering at each step:
    (action, mask) = agent.select_action(obs)
    wrapper.set_mask(mask)            # BEFORE env.step, so next_obs reflects mask
    next_obs, reward, ... = wrapper.step(action)
    agent.store_transition(obs, action, reward, next_obs, done)

`mask` is a continuous length-81 softmax vector (or None for the pixel baseline).
The replay buffer stores **raw** (unblurred) observations; the mask + blur are
re-applied inside the training loop via `apply_mask_torch`, making the TD
gradient differentiable in the mask.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
from atlas_commons import MetricTracker
from atlas_commons import seed_everything as set_all_seeds
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from exp4.agents.dqn_agent import DQNAgent, DQNConfig
from exp4.environments.craftax_wrapper import make_craftax_env
from exp4.environments.dummy_env import make_dummy_env
from exp4.rewards.composite import CompositeRewardFactory, RewardWeights
from exp4.sensory import NUM_TILES, AttentionHP, LearnedAttentionWrapper


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _mask_stats(mask: Optional[np.ndarray]) -> Dict[str, float]:
    """Compute top1 mass, entropy, and radial Pearson r for logging."""
    if mask is None:
        return {"top1_mass": 0.0, "entropy": 0.0, "radial_r": 0.0}
    m = np.asarray(mask, dtype=np.float64)
    m = m / max(m.sum(), 1e-12)
    ent = float(-(m * np.log(np.clip(m, 1e-12, 1.0))).sum())
    top1 = int(np.argmax(m))
    top1_mass = float(m[top1])
    # Chebyshev distance of every tile to top1.
    side = int(np.sqrt(NUM_TILES))
    rs, cs = np.divmod(np.arange(NUM_TILES), side)
    r0, c0 = divmod(top1, side)
    dist = np.maximum(np.abs(rs - r0), np.abs(cs - c0)).astype(np.float64)
    if np.std(m) < 1e-12 or np.std(dist) < 1e-12:
        radial_r = 0.0
    else:
        radial_r = float(np.corrcoef(m, dist)[0, 1])
    return {"top1_mass": top1_mass, "entropy": ent, "radial_r": radial_r}


def train_single_run(
    cfg: DictConfig,
    seed: int,
    mask_policy: str = "learned",
    mask_beta: Optional[float] = None,
    mask_sigma_max: Optional[float] = None,
    mask_pyramid_levels: Optional[int] = None,
    device: str = "auto",
    use_dummy_env: bool = False,
    checkpoint_interval: int = 10000,
    checkpoint_eval_episodes: int = 30,
    final_eval_episodes: int = 100,
    show_progress: bool = True,
    wandb_run=None,
    total_timesteps: Optional[int] = None,
) -> Dict:
    """Train a single DQN agent with the learned-attention (soft-mask) wrapper.

    Args:
        cfg: Hydra config.
        seed: RNG seed.
        mask_policy: one of "learned" | "uniform" | "onehot_center" | "none".
        mask_beta: entropy penalty coefficient for the learned policy.
        mask_sigma_max: peripheral blur ceiling at mask=0.
        mask_pyramid_levels: number of discrete blur levels in the pyramid.
        device: "auto" | "cuda" | "cpu" | "mps".
        use_dummy_env: use the lightweight dummy env (no JAX).
        total_timesteps: override cfg.training.total_timesteps.
    """
    device = _resolve_device(device)
    set_all_seeds(seed)
    total_timesteps = int(total_timesteps or cfg.training.total_timesteps)

    # Env
    if use_dummy_env:
        env = make_dummy_env(max_steps=cfg.training.max_steps_per_episode, seed=seed)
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

    # Wrapper (learned attention)
    mask_cfg = cfg.agent.get("mask", {}) if hasattr(cfg.agent, "get") else {}
    sigma_max = float(
        mask_sigma_max if mask_sigma_max is not None else mask_cfg.get("sigma_max", 4.0)
    )
    pyramid_levels = int(
        mask_pyramid_levels
        if mask_pyramid_levels is not None
        else mask_cfg.get("pyramid_levels", 5)
    )
    beta = float(mask_beta if mask_beta is not None else mask_cfg.get("beta", 1e-3))

    hp = AttentionHP(sigma_max=sigma_max, pyramid_levels=pyramid_levels)
    wrapper = LearnedAttentionWrapper(env, hp=hp)
    obs_shape = wrapper.observation_space.shape
    num_actions = wrapper.action_space.n

    # Agent
    agent_cfg = cfg.agent
    mask_head_hidden = int(mask_cfg.get("head_hidden", 256))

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
        mask_policy=mask_policy,
        mask_beta=beta,
        mask_sigma_max=sigma_max,
        mask_pyramid_levels=pyramid_levels,
        mask_head_hidden=mask_head_hidden,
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

    # Training
    max_steps_per_episode = cfg.training.max_steps_per_episode
    metrics = MetricTracker(window_size=100)
    global_step = 0
    episode = 0
    episode_log: List[Dict] = []
    checkpoint_evals: List[Dict] = []
    next_checkpoint = checkpoint_interval
    top1_tile_visits = np.zeros(NUM_TILES, dtype=np.int64)

    pbar = tqdm(
        total=total_timesteps,
        desc=f"  seed={seed} {mask_policy} b={beta:.0e}",
        leave=False,
        disable=not show_progress,
    )

    train_metrics = None
    while global_step < total_timesteps:
        obs, info = wrapper.reset()
        composite_reward.reset()
        episode_reward = 0.0
        episode_extrinsic = 0.0
        episode_steps = 0
        episode_success = False

        for step in range(max_steps_per_episode):
            action, mask = agent.select_action(obs)
            wrapper.set_mask(mask)
            if mask is not None:
                top1_tile_visits[int(np.argmax(mask))] += 1

            next_obs, extrinsic_reward, terminated, truncated, info = wrapper.step(action)
            done = terminated or truncated

            reward_info = composite_reward.compute(obs, action, next_obs, extrinsic_reward, info)
            composite_reward.update(obs, action, next_obs, info)

            agent.store_transition(obs, action, reward_info.total, next_obs, done)
            train_metrics = agent.train_step()

            episode_reward += reward_info.total
            episode_extrinsic += extrinsic_reward
            episode_steps += 1
            global_step += 1
            pbar.update(1)
            obs = next_obs

            if global_step >= next_checkpoint:
                ckpt = _evaluate(
                    wrapper,
                    agent,
                    composite_reward,
                    max_steps_per_episode,
                    checkpoint_eval_episodes,
                )
                ckpt["timestep"] = global_step
                checkpoint_evals.append(ckpt)
                next_checkpoint += checkpoint_interval
                if wandb_run:
                    stats = _mask_stats(agent.last_mask)
                    wandb_run.log(
                        {
                            "eval/success_rate": ckpt["success_rate"],
                            "eval/avg_reward": ckpt["avg_reward"],
                            "mask/entropy": stats["entropy"],
                            "mask/top1_mass": stats["top1_mass"],
                            "mask/radial_r": stats["radial_r"],
                            "mask/unique_top1_tiles": int((top1_tile_visits > 0).sum()),
                        },
                        step=global_step,
                    )

            if done:
                episode_success = info.get("success", False)
                break

        episode += 1
        metrics.update("episode_reward", episode_reward)
        metrics.update("success", float(episode_success))
        stats = _mask_stats(agent.last_mask)
        pbar.set_postfix(
            ep=episode,
            suc=f"{metrics.get_average('success'):.0%}",
            mask_ent=f"{stats['entropy']:.2f}",
            mask_top1=f"{stats['top1_mass']:.2f}",
        )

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
            log_data = {
                "episode/reward": episode_reward,
                "episode/extrinsic": episode_extrinsic,
                "episode/length": episode_steps,
                "episode/success": float(episode_success),
                "episode/avg_reward_100": metrics.get_average("episode_reward"),
                "episode/avg_success_100": metrics.get_average("success"),
                "episode/epsilon": agent.epsilon,
                "mask/entropy": stats["entropy"],
                "mask/top1_mass": stats["top1_mass"],
                "mask/radial_r": stats["radial_r"],
                "mask/unique_top1_tiles": int((top1_tile_visits > 0).sum()),
            }
            if train_metrics is not None:
                log_data["train/loss"] = train_metrics["loss"]
                log_data["train/td_error"] = train_metrics["td_error"]
                log_data["train/mask_loss"] = train_metrics["mask_loss"]
                log_data["train/mask_entropy"] = train_metrics["mask_entropy"]
            wandb_run.log(log_data, step=global_step)

    pbar.close()

    # Final evaluation
    final_result = _evaluate(
        wrapper, agent, composite_reward, max_steps_per_episode, final_eval_episodes
    )

    if wandb_run:
        stats = _mask_stats(agent.last_mask)
        wandb_run.summary.update(
            {
                "final/eval_success_rate": final_result["success_rate"],
                "final/eval_avg_reward": final_result["avg_reward"],
                "final/total_episodes": episode,
                "final/total_steps": global_step,
                "final/mask_entropy": stats["entropy"],
                "final/mask_top1_mass": stats["top1_mass"],
                "final/mask_radial_r": stats["radial_r"],
            }
        )

    env.close()

    return {
        "seed": seed,
        "mask_policy": mask_policy,
        "mask_beta": beta,
        "mask_sigma_max": sigma_max,
        "mask_pyramid_levels": pyramid_levels,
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
        "top1_tile_visits": top1_tile_visits.tolist(),
        "final_mask": (agent.last_mask.tolist() if agent.last_mask is not None else None),
        "final_mask_stats": _mask_stats(agent.last_mask),
        "episode_log": episode_log,
    }


def _evaluate(
    wrapper: LearnedAttentionWrapper,
    agent: DQNAgent,
    composite_reward,
    max_steps: int,
    num_episodes: int,
) -> Dict:
    """Deterministic evaluation."""
    eval_rewards: List[float] = []
    eval_successes: List[float] = []

    for _ in range(num_episodes):
        obs, info = wrapper.reset()
        composite_reward.reset()
        ep_reward = 0.0

        for _step in range(max_steps):
            action, mask = agent.select_action(obs, deterministic=True)
            wrapper.set_mask(mask)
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

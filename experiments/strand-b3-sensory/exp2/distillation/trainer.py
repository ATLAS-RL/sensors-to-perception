"""
Training functions for distillation experiments.

Provides:
- train_teacher: trains a symbolic-obs DQN teacher and saves checkpoint
- train_distillation_run: trains a student with mode-specific distillation
"""

import os
from typing import Any, Dict, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

# Workaround for cudnn kernel-selection deadlock when training aux_weight > 0
# conditions on CUDA with real Craftax past learning_starts. Disabling cudnn's
# dynamic kernel benchmarking avoids the hang; the fallback kernels are slower
# but correct. Harmless when device=cpu. The deeper perf issue (JAX-CPU env
# + dual-obs numpy-to-tensor in the training loop) is orthogonal and tracked
# separately.
torch.backends.cudnn.benchmark = False

from atlas_commons import (
    MetricTracker,
    finalize_seed,
    finish_wandb_run,
    init_wandb_run,
    log_to_seed_dir,
)
from atlas_commons import seed_everything as set_all_seeds

from exp2.agents.dqn_agent import DQNAgent, DQNConfig
from exp2.distillation.agent import DistillationConfig, DistillationDQNAgent
from exp2.environments.dual_obs_craftax_wrapper import SYMBOLIC_OBS_DIM
from exp2.rewards.composite import CompositeRewardFactory, RewardWeights


def _wandb_log(wandb_run: Optional[Any], data: Dict, step: Optional[int] = None) -> None:
    """Log metrics to WandB if a run is active."""
    if wandb_run is not None:
        import wandb

        wandb.log(data, step=step)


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


def _make_env(cfg: DictConfig, seed: int, use_dummy_env: bool, mode: str = "pixel"):
    """Create environment with the given observation mode."""
    if use_dummy_env:
        from exp2.environments.dummy_env import make_dual_dummy_env

        return make_dual_dummy_env(
            mode=mode,
            max_steps=cfg.training.max_steps_per_episode,
            seed=seed,
        )
    else:
        from exp2.environments.dual_obs_craftax_wrapper import make_dual_craftax_env

        task_cfg = cfg.task.craftax
        env_variant = os.environ.get("CRAFTAX_VARIANT")
        variant = env_variant if env_variant else task_cfg.variant
        image_size = tuple(task_cfg.image_size) if task_cfg.get("image_size") is not None else None
        return make_dual_craftax_env(
            mode=mode,
            variant=variant,
            image_size=image_size,
            max_episode_steps=cfg.training.max_steps_per_episode,
            seed=seed,
        )


def _create_composite_reward(cfg: DictConfig, obs_shape, num_actions: int, device: str):
    """Create standard composite reward with fixed weights."""
    # Teacher and student both use exp-0 FIXED_CONFIGS["hand_tuned"].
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
    return reward_factory.create(
        weights=weights,
        normalize_total=norm_cfg.get("enabled", False),
        clip_range=(tuple(norm_cfg["clip_range"]) if norm_cfg.get("clip_range") else None),
    )


def _evaluate_agent(env, agent, composite_reward, max_steps: int, num_episodes: int) -> Dict:
    """Evaluate agent with deterministic policy."""
    rewards_list = []
    successes = []

    for _ in range(num_episodes):
        obs, info = env.reset()
        composite_reward.reset()
        ep_reward = 0.0

        for _ in range(max_steps):
            action = agent.select_action(obs, deterministic=True)
            next_obs, extrinsic_reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            reward_info = composite_reward.compute(obs, action, next_obs, extrinsic_reward, info)
            ep_reward += reward_info.total
            obs = next_obs

            if done:
                break

        rewards_list.append(float(ep_reward))
        successes.append(float(info.get("success", False)))

    return {
        "success_rate": float(np.mean(successes)),
        "avg_reward": float(np.mean(rewards_list)),
        "success_std": float(np.std(successes)),
        "reward_std": float(np.std(rewards_list)),
        "successes": successes,
        "rewards": rewards_list,
    }


def train_teacher(
    cfg: DictConfig,
    seed: int,
    device: str = "auto",
    save_path: str = "teacher.pt",
    use_dummy_env: bool = False,
    show_progress: bool = True,
    checkpoint_interval: int = 10000,
    checkpoint_eval_episodes: int = 30,
    final_eval_episodes: int = 100,
    wandb_cfg: Optional[Dict] = None,
) -> Dict:
    """
    Train a symbolic-obs DQN teacher and save checkpoint.

    Returns results dict (same shape as train_single_run).

    Args:
        wandb_cfg: Dict with keys {project, experiment_name, enabled} for WandB logging.
                   If None or enabled=False, WandB is not used.
    """
    device = _resolve_device(device)
    set_all_seeds(seed)

    # WandB init
    wandb_cfg = wandb_cfg or {}
    wandb_run = init_wandb_run(
        project=wandb_cfg.get("project", "progressive-sensory-dev-exp"),
        experiment_name=wandb_cfg.get("experiment_name", "distill"),
        method_or_condition="teacher",
        seed=seed,
        config={
            "mode": "teacher",
            "seed": seed,
            "device": device,
            "total_timesteps": cfg.training.total_timesteps,
            "checkpoint_interval": checkpoint_interval,
        },
        enabled=wandb_cfg.get("enabled", False),
    )

    env = _make_env(cfg, seed, use_dummy_env, mode="symbolic")

    obs_shape = env.observation_space.shape
    num_actions = env.action_space.n

    agent_cfg = cfg.agent
    dqn_config = DQNConfig(
        input_channels=obs_shape[0],
        input_height=1,
        input_width=1,
        num_actions=num_actions,
        encoder_feature_dim=agent_cfg.network.encoder.feature_dim,
        hidden_dims=tuple(agent_cfg.network.q_network.hidden_dims),
        dueling=agent_cfg.network.q_network.dueling,
        noisy=agent_cfg.network.q_network.noisy,
        encoder_type="mlp",
        input_dim=SYMBOLIC_OBS_DIM,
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

    composite_reward = _create_composite_reward(cfg, obs_shape, num_actions, device)

    total_timesteps = cfg.training.total_timesteps
    max_steps_per_episode = cfg.training.max_steps_per_episode

    metrics = MetricTracker(window_size=100)
    global_step = 0
    episode = 0
    episode_log = []
    checkpoint_evals = []
    next_checkpoint = checkpoint_interval

    pbar = tqdm(
        total=total_timesteps,
        desc=f"  teacher seed={seed}",
        leave=False,
        disable=not show_progress,
    )

    while global_step < total_timesteps:
        obs, info = env.reset()
        composite_reward.reset()

        episode_reward = 0.0
        episode_extrinsic = 0.0
        episode_steps = 0
        episode_success = False

        for _ in range(max_steps_per_episode):
            action = agent.select_action(obs)
            next_obs, extrinsic_reward, terminated, truncated, info = env.step(action)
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

            obs = next_obs

            if global_step >= next_checkpoint:
                ckpt = _evaluate_agent(
                    env, agent, composite_reward, max_steps_per_episode, checkpoint_eval_episodes
                )
                ckpt["timestep"] = global_step
                checkpoint_evals.append(ckpt)
                _wandb_log(
                    wandb_run,
                    {
                        "eval/success_rate": ckpt["success_rate"],
                        "eval/avg_reward": ckpt["avg_reward"],
                    },
                    step=global_step,
                )
                next_checkpoint += checkpoint_interval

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

        # WandB per-episode logging
        _wandb_log(
            wandb_run,
            {
                "train/episode_reward": float(episode_reward),
                "train/extrinsic_reward": float(episode_extrinsic),
                "train/success": float(episode_success),
                "train/episode_length": episode_steps,
                "train/epsilon": agent.epsilon,
                "train/episode": episode,
            },
            step=global_step,
        )

    pbar.close()

    # Final evaluation
    final_result = _evaluate_agent(
        env, agent, composite_reward, max_steps_per_episode, final_eval_episodes
    )

    # Log final eval to WandB
    _wandb_log(
        wandb_run,
        {
            "final_eval/success_rate": final_result["success_rate"],
            "final_eval/avg_reward": final_result["avg_reward"],
        },
        step=global_step,
    )

    # Save teacher checkpoint
    agent.save(save_path)

    env.close()
    finish_wandb_run(wandb_run)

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
        "teacher_path": save_path,
    }


def train_distillation_run(
    cfg: DictConfig,
    mode: str,
    seed: int,
    device: str = "auto",
    use_dummy_env: bool = False,
    teacher_path: Optional[str] = None,
    distill_cfg: Optional[Dict] = None,
    checkpoint_interval: int = 10000,
    checkpoint_eval_episodes: int = 30,
    final_eval_episodes: int = 100,
    show_progress: bool = True,
    wandb_cfg: Optional[Dict] = None,
    seed_dir: Optional[Any] = None,
    condition_name: Optional[str] = None,
) -> Dict:
    """
    Train a student agent with distillation.

    For baselines (pixel_baseline, symbolic_baseline), creates standard DQNAgent.
    For distillation modes, creates DistillationDQNAgent.

    Args:
        mode: One of "pixel_baseline", "symbolic_baseline",
              "distill_q_values", "auxiliary_prediction", "progressive_withdrawal"
        distill_cfg: Optional dict with distillation params (temperature, distill_weight,
              aux_weight, etc.). Overrides defaults in DistillationConfig.
        wandb_cfg: Dict with keys {project, experiment_name, enabled} for WandB logging.
                   If None or enabled=False, WandB is not used.
    """
    from contextlib import nullcontext

    log_ctx = log_to_seed_dir(seed_dir) if seed_dir is not None else nullcontext()
    with log_ctx:
        return _train_distillation_run_body(
            cfg=cfg,
            mode=mode,
            seed=seed,
            device=device,
            use_dummy_env=use_dummy_env,
            teacher_path=teacher_path,
            distill_cfg=distill_cfg,
            checkpoint_interval=checkpoint_interval,
            checkpoint_eval_episodes=checkpoint_eval_episodes,
            final_eval_episodes=final_eval_episodes,
            show_progress=show_progress,
            wandb_cfg=wandb_cfg,
            seed_dir=seed_dir,
            condition_name=condition_name,
        )


def _train_distillation_run_body(
    cfg: DictConfig,
    mode: str,
    seed: int,
    device: str,
    use_dummy_env: bool,
    teacher_path: Optional[str],
    distill_cfg: Optional[Dict],
    checkpoint_interval: int,
    checkpoint_eval_episodes: int,
    final_eval_episodes: int,
    show_progress: bool,
    wandb_cfg: Optional[Dict],
    seed_dir: Optional[Any],
    condition_name: Optional[str],
) -> Dict:
    device = _resolve_device(device)
    set_all_seeds(seed)
    distill_cfg = distill_cfg or {}

    # WandB init — use condition_name for group if provided (e.g., "aux_w0.5"),
    # else fall back to the bare mode (e.g., "auxiliary_prediction").
    wandb_cfg = wandb_cfg or {}
    wandb_condition = condition_name or mode
    wandb_run = init_wandb_run(
        project=wandb_cfg.get("project", "progressive-sensory-dev-exp"),
        experiment_name=wandb_cfg.get("experiment_name", "distill"),
        method_or_condition=wandb_condition,
        seed=seed,
        config={
            "mode": mode,
            "condition": wandb_condition,
            "seed": seed,
            "device": device,
            "total_timesteps": cfg.training.total_timesteps,
            "checkpoint_interval": checkpoint_interval,
            "distill_cfg": distill_cfg,
        },
        enabled=wandb_cfg.get("enabled", False),
        seed_dir=seed_dir,
    )

    is_baseline = mode in ("pixel_baseline", "symbolic_baseline", "pixel_resolution_curriculum")

    # Environment mode + construction. `pixel_resolution_curriculum` is a
    # pixel-only run (standard DQNAgent) but wraps the env with a
    # step-scheduled resolution degradation — it's not a "dual obs" mode.
    if mode == "pixel_resolution_curriculum":
        from exp2.environments.resolution_curriculum_wrapper import (
            make_resolution_curriculum_env,
        )

        task_cfg = cfg.task.craftax
        env_variant = os.environ.get("CRAFTAX_VARIANT")
        variant = env_variant if env_variant else task_cfg.variant
        env = make_resolution_curriculum_env(
            variant=variant,
            start_px=int(distill_cfg.get("resolution_start_px", 16)),
            end_px=int(distill_cfg.get("resolution_end_px", 63)),
            horizon_steps=int(distill_cfg.get("resolution_horizon_steps", 10_000)),
            schedule=distill_cfg.get("resolution_schedule", "linear"),
            max_episode_steps=cfg.training.max_steps_per_episode,
            seed=seed,
        )
    else:
        if mode == "pixel_baseline":
            env_mode = "pixel"
        elif mode == "symbolic_baseline":
            env_mode = "symbolic"
        else:
            env_mode = "dual"
        env = _make_env(cfg, seed, use_dummy_env, mode=env_mode)

    obs_shape = env.observation_space.shape
    num_actions = env.action_space.n
    agent_cfg = cfg.agent
    total_timesteps = cfg.training.total_timesteps
    max_steps_per_episode = cfg.training.max_steps_per_episode

    if is_baseline:
        # Standard DQN agent for baselines
        if mode == "symbolic_baseline":
            dqn_config = DQNConfig(
                input_channels=obs_shape[0],
                input_height=1,
                input_width=1,
                num_actions=num_actions,
                encoder_feature_dim=agent_cfg.network.encoder.feature_dim,
                hidden_dims=tuple(agent_cfg.network.q_network.hidden_dims),
                dueling=agent_cfg.network.q_network.dueling,
                noisy=agent_cfg.network.q_network.noisy,
                encoder_type="mlp",
                input_dim=SYMBOLIC_OBS_DIM,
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
        else:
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
    else:
        # Distillation agent: separate DQN config + distillation config
        dqn_config = DQNConfig(
            input_channels=obs_shape[2] if len(obs_shape) == 3 else obs_shape[0],
            input_height=obs_shape[0] if len(obs_shape) == 3 else 1,
            input_width=obs_shape[1] if len(obs_shape) == 3 else 1,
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
        distill_kwargs = {
            "mode": mode,
            "symbolic_obs_dim": SYMBOLIC_OBS_DIM,
        }
        # Apply any overrides from distill_cfg
        for key in (
            "temperature",
            "distill_weight",
            "aux_weight",
            "withdrawal_schedule",
            "withdrawal_horizon_steps",
        ):
            if key in distill_cfg:
                distill_kwargs[key] = distill_cfg[key]
        distill_config = DistillationConfig(**distill_kwargs)
        agent = DistillationDQNAgent(dqn_config, distill_config)
        agent.total_timesteps = total_timesteps

        if teacher_path and mode == "distill_q_values":
            agent.load_teacher(teacher_path)

    # Create composite reward — use actual obs_shape so intrinsic reward dimensions match
    composite_reward = _create_composite_reward(cfg, obs_shape, num_actions, device)

    # Training loop
    metrics = MetricTracker(window_size=100)
    global_step = 0
    episode = 0
    episode_log = []
    checkpoint_evals = []
    next_checkpoint = checkpoint_interval

    pbar = tqdm(
        total=total_timesteps,
        desc=f"  {mode} seed={seed}",
        leave=False,
        disable=not show_progress,
    )

    while global_step < total_timesteps:
        obs, info = env.reset()
        composite_reward.reset()
        symbolic_obs = info.get("symbolic_obs") if not is_baseline else None

        episode_reward = 0.0
        episode_extrinsic = 0.0
        episode_steps = 0
        episode_success = False
        episode_aux_losses = []
        episode_distill_losses = []

        for _ in range(max_steps_per_episode):
            action = agent.select_action(obs)
            next_obs, extrinsic_reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            symbolic_next_obs = info.get("symbolic_obs") if not is_baseline else None

            reward_info = composite_reward.compute(obs, action, next_obs, extrinsic_reward, info)
            composite_reward.update(obs, action, next_obs, info)

            if is_baseline:
                agent.store_transition(obs, action, reward_info.total, next_obs, done)
            else:
                agent.store_transition(
                    obs,
                    action,
                    reward_info.total,
                    next_obs,
                    done,
                    symbolic_obs=symbolic_obs,
                    symbolic_next_obs=symbolic_next_obs,
                )

            step_result = agent.train_step()
            # DistillationDQNAgent returns a dict with "aux_loss" / "distill_loss"
            # when mode matches; DQNAgent returns a dict or None. Baselines won't
            # have these keys, so the conditional handles all shapes.
            if isinstance(step_result, dict):
                if "aux_loss" in step_result:
                    episode_aux_losses.append(step_result["aux_loss"])
                if "distill_loss" in step_result:
                    episode_distill_losses.append(step_result["distill_loss"])

            episode_reward += reward_info.total
            episode_extrinsic += extrinsic_reward
            episode_steps += 1
            global_step += 1
            pbar.update(1)

            # Resolution-curriculum wrapper needs the global step to pick the
            # right downsampling level for the *next* obs. No-op for other envs.
            if hasattr(env, "set_step"):
                env.set_step(global_step)

            obs = next_obs
            symbolic_obs = symbolic_next_obs

            if global_step >= next_checkpoint:
                ckpt = _evaluate_agent(
                    env, agent, composite_reward, max_steps_per_episode, checkpoint_eval_episodes
                )
                ckpt["timestep"] = global_step
                checkpoint_evals.append(ckpt)
                _wandb_log(
                    wandb_run,
                    {
                        "eval/success_rate": ckpt["success_rate"],
                        "eval/avg_reward": ckpt["avg_reward"],
                    },
                    step=global_step,
                )
                next_checkpoint += checkpoint_interval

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

        # WandB per-episode logging
        ep_log_data = {
            "train/episode_reward": float(episode_reward),
            "train/extrinsic_reward": float(episode_extrinsic),
            "train/success": float(episode_success),
            "train/episode_length": episode_steps,
            "train/epsilon": agent.epsilon,
            "train/episode": episode,
        }
        if episode_aux_losses:
            ep_log_data["train/aux_loss"] = float(np.mean(episode_aux_losses))
            ep_log_data["train/aux_loss_min"] = float(np.min(episode_aux_losses))
        if episode_distill_losses:
            ep_log_data["train/distill_loss"] = float(np.mean(episode_distill_losses))
        # Mode-specific metrics from the agent's last train_step
        if mode == "progressive_withdrawal":
            ep_log_data["curriculum/withdrawal_weight"] = agent._get_withdrawal_weight()
        if mode == "pixel_resolution_curriculum" and hasattr(env, "get_current_px"):
            ep_log_data["curriculum/current_px"] = int(env.get_current_px(global_step))
        _wandb_log(wandb_run, ep_log_data, step=global_step)

    pbar.close()

    # Final evaluation
    final_result = _evaluate_agent(
        env, agent, composite_reward, max_steps_per_episode, final_eval_episodes
    )

    # Log final eval to WandB
    _wandb_log(
        wandb_run,
        {
            "final_eval/success_rate": final_result["success_rate"],
            "final_eval/avg_reward": final_result["avg_reward"],
        },
        step=global_step,
    )

    env.close()

    final_metrics = {
        "eval_success_rate": float(final_result["success_rate"]),
        "eval_avg_reward": float(final_result["avg_reward"]),
        "total_episodes": episode,
        "total_steps": global_step,
    }
    if seed_dir is not None:
        finalize_seed(
            seed_dir,
            condition=wandb_condition,
            seed=seed,
            wandb_run=wandb_run,
            status="completed",
            final_metrics=final_metrics,
        )
    else:
        finish_wandb_run(wandb_run)

    return {
        "seed": seed,
        "mode": mode,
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

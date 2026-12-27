"""
Single-run fovea-aware training loop for exp-3.

The critical ordering at each step:
    (action, gaze_idx) = agent.select_action(obs)
    wrapper.set_gaze(gaze_idx)            # BEFORE env.step
    next_obs, reward, ... = wrapper.step(action)
    agent.store_transition(..., gaze_idx=gaze_idx)

This ensures next_obs reflects the gaze the agent chose. If set_gaze is
called AFTER the step, the observation the Q-net trained on will not match
the gaze stored in the buffer, silently corrupting the REINFORCE signal.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from atlas_commons import MetricTracker
from atlas_commons import seed_everything as set_all_seeds
from atlas_commons.runtime import ProgressWriter
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from exp3.agents.dqn_agent import DQNAgent, DQNConfig
from exp3.environments.crafter_foveated_env import CrafterFoveatedEnv, make_crafter_foveated_env
from exp3.rewards.composite import CompositeRewardFactory, RewardWeights

# Use the Crafter-geometry FoveaHP (native_size / grid_size aware) — the same
# dataclass the adapter + inner FoveatedCrafterEnv consume. Do NOT use
# src.sensory.FoveaHP (exp-3's Craftax-geometry variant, no native_size).
from exp3.sensory.crafter_fovea import FoveaHP


def _resolve_device(device: str) -> str:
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
    seed: int,
    gaze_policy: str = "learned",
    fovea_hp: Optional[FoveaHP] = None,
    device: str = "auto",
    use_dummy_env: bool = False,
    checkpoint_interval: int = 10000,
    checkpoint_eval_episodes: int = 30,
    final_eval_episodes: int = 100,
    show_progress: bool = True,
    wandb_run=None,
    total_timesteps: Optional[int] = None,
    progress_writer: Optional[ProgressWriter] = None,
    output_dir: Optional[str] = None,
) -> Dict:
    """Train a single DQN agent on the foveated Crafter env.

    Args:
        cfg: Hydra config (agent, reward, task sections).
        seed: Random seed.
        gaze_policy: "fixed_center", "random", or "learned".
        fovea_hp: Foveation hyperparameters. If None, falls back to cfg.fovea.
        device: "auto" | "cuda" | "cpu" | "mps".
        use_dummy_env: Force the lightweight ``DummyCrafterEnv`` even when real
            ``crafter`` is importable (deterministic CPU smoke / tests). When
            False, the adapter uses real crafter and falls back to the dummy only
            if crafter is unavailable.
        total_timesteps: Override cfg.training.total_timesteps.
        progress_writer: Optional odysseus progress sidecar. If None and
            ``output_dir`` is given, one is constructed from ``output_dir``.
        output_dir: Per-seed output dir; used to build a ProgressWriter when one
            is not supplied.

    Returns:
        Dict with training metrics + per-episode log + final eval results.
    """
    device = _resolve_device(device)
    set_all_seeds(seed)
    total_timesteps = int(total_timesteps or cfg.training.total_timesteps)

    # Progress sidecar for the odysseus dashboard. Build one from output_dir if
    # the caller didn't pass one (no-op writer if output_dir is also None).
    if progress_writer is None and output_dir is not None:
        progress_writer = ProgressWriter(output_dir=output_dir, total=total_timesteps)

    # Foveation hyperparameters (default to Crafter's 64x64 / 8x8 geometry).
    if fovea_hp is None:
        fovea_cfg = cfg.get("fovea", {})
        fovea_hp = FoveaHP(
            fovea_radius=float(fovea_cfg.get("fovea_radius", 8.0)),
            base_blur=float(fovea_cfg.get("base_blur", 0.5)),
            peripheral_blur=float(fovea_cfg.get("peripheral_blur", 4.0)),
            blur_falloff=float(fovea_cfg.get("blur_falloff", 0.3)),
            num_blur_levels=int(fovea_cfg.get("num_blur_levels", 5)),
            native_size=int(fovea_cfg.get("native_size", 64)),
            grid_size=int(fovea_cfg.get("grid_size", 8)),
        )

    # Crafter foveation adapter. It OWNS the foveation and exposes set_gaze /
    # NUM_TILES, so it is a drop-in stand-in for FoveatedObservationWrapper and
    # must NOT be wrapped again. The inner FoveatedCrafterEnv accepts gaze
    # policies {identity, fixed_center, learned}; the trainer always calls
    # set_gaze explicitly per step, so for the unsupported "random" policy we
    # build the env in "learned" mode and let per-step set_gaze govern.
    inner_gaze_policy = gaze_policy if gaze_policy in ("fixed_center", "learned") else "learned"
    wrapper = make_crafter_foveated_env(
        gaze_policy=inner_gaze_policy,
        fovea_hp=fovea_hp,
        max_episode_steps=cfg.training.max_steps_per_episode,
        seed=seed,
        force_dummy=use_dummy_env,
    )

    obs_shape = wrapper.observation_space.shape
    num_actions = wrapper.action_space.n

    # Agent
    agent_cfg = cfg.agent
    # Gaze hyperparameters override: from cfg or fovea design space.
    # gaze_num_tiles defaults to the wrapper's NUM_TILES so a grid_size sweep
    # propagates through to the Q network gaze head without a second config edit.
    gaze_cfg = agent_cfg.get("gaze", {})
    gaze_num_tiles = int(gaze_cfg.get("num_tiles", wrapper.NUM_TILES))
    gaze_loss_weight = float(gaze_cfg.get("gaze_loss_weight", 1e-3))
    gaze_entropy_beta = float(gaze_cfg.get("gaze_entropy_beta", 0.0))
    gaze_head_hidden = int(gaze_cfg.get("gaze_head_hidden", 256))
    gaze_fixed_tile_idx = int(cfg.get("gaze", {}).get("fixed_tile_idx", 36))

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
        gaze_num_tiles=gaze_num_tiles,
        gaze_loss_weight=gaze_loss_weight,
        gaze_policy=gaze_policy,
        gaze_entropy_beta=gaze_entropy_beta,
        gaze_head_hidden=gaze_head_hidden,
        gaze_fixed_tile_idx=gaze_fixed_tile_idx,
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
    max_steps_per_episode = cfg.training.max_steps_per_episode
    metrics = MetricTracker(window_size=100)
    global_step = 0
    episode = 0
    episode_log: List[Dict] = []
    checkpoint_evals: List[Dict] = []
    next_checkpoint = checkpoint_interval
    gaze_tile_visits = np.zeros(max(gaze_num_tiles, 1), dtype=np.int64)

    pbar = tqdm(
        total=total_timesteps,
        desc=f"  seed={seed} {gaze_policy}",
        leave=False,
        disable=not show_progress,
    )

    while global_step < total_timesteps:
        obs, info = wrapper.reset()
        composite_reward.reset()
        episode_reward = 0.0
        episode_extrinsic = 0.0
        episode_steps = 0
        episode_success = False

        for step in range(max_steps_per_episode):
            action, gaze_idx = agent.select_action(obs)

            # CRITICAL: set gaze BEFORE env.step so next_obs reflects this gaze choice.
            if gaze_idx >= 0:
                wrapper.set_gaze(gaze_idx)
                gaze_tile_visits[gaze_idx] += 1
            else:
                wrapper.set_gaze(-1)

            next_obs, extrinsic_reward, terminated, truncated, info = wrapper.step(action)
            done = terminated or truncated

            reward_info = composite_reward.compute(obs, action, next_obs, extrinsic_reward, info)
            composite_reward.update(obs, action, next_obs, info)

            agent.store_transition(
                obs, action, reward_info.total, next_obs, done, gaze_idx=gaze_idx
            )
            train_metrics = agent.train_step()

            episode_reward += reward_info.total
            episode_extrinsic += extrinsic_reward
            episode_steps += 1
            global_step += 1
            pbar.update(1)
            if progress_writer is not None:
                progress_writer.update(global_step)

            obs = next_obs

            # Checkpoint evaluation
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
                    wandb_run.log(
                        {
                            "eval/success_rate": ckpt["success_rate"],
                            "eval/avg_reward": ckpt["avg_reward"],
                            "gaze/entropy": agent.last_gaze_entropy,
                            "gaze/unique_tiles_visited": int((gaze_tile_visits > 0).sum()),
                        },
                        step=global_step,
                    )

            if done:
                episode_success = info.get("success", False)
                break

        episode += 1
        metrics.update("episode_reward", episode_reward)
        metrics.update("success", float(episode_success))
        pbar.set_postfix(
            ep=episode,
            suc=f"{metrics.get_average('success'):.0%}",
            gaze_ent=f"{agent.last_gaze_entropy:.2f}",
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
                "gaze/entropy": agent.last_gaze_entropy,
                "gaze/last_tile_idx": agent.last_gaze_idx,
                "gaze/unique_tiles_visited": int((gaze_tile_visits > 0).sum()),
            }
            if train_metrics is not None:
                log_data["train/loss"] = train_metrics["loss"]
                log_data["train/td_error"] = train_metrics["td_error"]
                log_data["train/gaze_loss"] = train_metrics["gaze_loss"]
            wandb_run.log(log_data, step=global_step)

    pbar.close()
    if progress_writer is not None:
        progress_writer.update(total_timesteps, force=True)

    # Final evaluation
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
                "final/gaze_entropy": agent.last_gaze_entropy,
                "final/gaze_unique_tiles": int((gaze_tile_visits > 0).sum()),
            }
        )

    wrapper.close()

    return {
        "seed": seed,
        "gaze_policy": gaze_policy,
        "fovea_hp": fovea_hp.__dict__,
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
        "gaze_tile_visits": gaze_tile_visits.tolist(),
        "final_gaze_entropy": float(agent.last_gaze_entropy),
        "episode_log": episode_log,
    }


def _evaluate(
    wrapper: CrafterFoveatedEnv,
    agent: DQNAgent,
    composite_reward,
    max_steps: int,
    num_episodes: int,
) -> Dict:
    """Deterministic evaluation — gaze policy stays the same, but actions are argmax."""
    eval_rewards: List[float] = []
    eval_successes: List[float] = []

    for _ in range(num_episodes):
        obs, info = wrapper.reset()
        composite_reward.reset()
        ep_reward = 0.0

        for _step in range(max_steps):
            action, gaze_idx = agent.select_action(obs, deterministic=True)
            if gaze_idx >= 0:
                wrapper.set_gaze(gaze_idx)
            else:
                wrapper.set_gaze(-1)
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

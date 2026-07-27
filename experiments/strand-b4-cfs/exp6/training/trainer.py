"""
CFS trainer: runs a single (condition, seed) Double DQN on Craftax-Classic
with schedule-driven input-side and network-side curricula.

Writes metadata.json and results.json to the output directory.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from atlas_commons.runtime import finish_wandb_run, init_wandb_run, write_seed_metadata

from ..agents.ddqn import DDQNAgent
from ..agents.replay import Transition
from ..environments.craftax_wrapper import CraftaxWrapper
from ..sensory.schedule import CFSSchedule, schedule_for_condition
from ..sensory.wrapper import DevelopmentalObservationWrapper

MAX_REWARD_NORMALISER = 22.0  # rough Craftax-Classic achievement ceiling


@dataclass
class TrainingConfig:
    total_timesteps: int = 25000
    learning_starts: int = 1000
    checkpoint_interval: int = 5000
    final_eval_episodes: int = 30
    max_episode_steps: int = 500

    gamma: float = 0.99
    lr: float = 5.0e-4
    batch_size: int = 32
    target_update_freq: int = 1000
    replay_capacity: int = 50000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10000

    device: str = "cuda"
    wandb_enabled: bool = True
    wandb_project: str = "exp-6-cortical-frequency-scaffolding"
    wandb_entity: Optional[str] = None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _epsilon_at(step: int, cfg: TrainingConfig) -> float:
    frac = min(1.0, step / max(1, cfg.epsilon_decay_steps))
    return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)


def _make_env(seed: int, max_steps: int, schedule: CFSSchedule) -> DevelopmentalObservationWrapper:
    base = CraftaxWrapper(seed=seed, max_episode_steps=max_steps)
    return DevelopmentalObservationWrapper(base, schedule)


def _fitness_components(
    rewards: List[float], lengths: List[int], max_steps: int
) -> Dict[str, float]:
    rewards = np.asarray(rewards, dtype=np.float64)
    lengths = np.asarray(lengths, dtype=np.float64)
    if rewards.size == 0:
        return {"success_rate": 0.0, "efficiency": 0.0, "normalized_reward": 0.0, "fitness": 0.0}
    successes = (rewards > 0.0).astype(np.float64)
    success_rate = float(successes.mean())
    if successes.sum() > 0:
        succ_lengths = lengths[successes > 0]
        efficiency = float(1.0 - (succ_lengths.mean() / max_steps))
    else:
        efficiency = 0.0
    normalized_reward = float(np.clip(rewards.mean() / MAX_REWARD_NORMALISER, 0.0, 1.0))
    fitness = 0.4 * success_rate + 0.3 * efficiency + 0.3 * normalized_reward
    return {
        "success_rate": success_rate,
        "efficiency": efficiency,
        "normalized_reward": normalized_reward,
        "fitness": fitness,
    }


def _evaluate(
    agent: DDQNAgent,
    schedule: CFSSchedule,
    num_episodes: int,
    max_steps: int,
    seed: int,
) -> Dict[str, float]:
    """Deterministic pixel-only eval: schedule.progress forced to 1.0, epsilon=0."""
    # Freeze the schedule at fully developed.
    eval_env = _make_env(seed=seed * 7919 + 1, max_steps=max_steps, schedule=schedule)
    eval_env.set_progress(1.0)
    # For eval, always use fully matured network (freeze RF expansion).
    agent.set_rf_progress(1.0, schedule)

    rewards: List[float] = []
    lengths: List[int] = []
    for ep in range(num_episodes):
        obs, _ = eval_env.reset(seed=seed * 10007 + ep)
        ep_reward = 0.0
        steps = 0
        while True:
            action = agent.act(obs, epsilon=0.0)
            obs, r, done, trunc, _ = eval_env.step(action)
            ep_reward += r
            steps += 1
            if done or trunc:
                break
        rewards.append(float(ep_reward))
        lengths.append(int(steps))
    comps = _fitness_components(rewards, lengths, max_steps)
    comps["rewards"] = rewards
    comps["lengths"] = lengths
    return comps


def train_one(
    condition: str,
    seed: int,
    output_dir: str | Path,
    cfg: TrainingConfig,
    schedule_overrides: Optional[Dict[str, float]] = None,
) -> Dict:
    """Train one (condition, seed) and write results.json. Resumable: skips if already done."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_file = out / "results.json"
    if results_file.exists():
        with results_file.open() as f:
            return json.load(f)

    _seed_everything(seed)
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")

    schedule = schedule_for_condition(condition, **(schedule_overrides or {}))
    env = _make_env(seed=seed, max_steps=cfg.max_episode_steps, schedule=schedule)

    agent = DDQNAgent(
        num_actions=env.action_space.n,
        device=device,
        gamma=cfg.gamma,
        lr=cfg.lr,
        batch_size=cfg.batch_size,
        target_update_freq=cfg.target_update_freq,
        replay_capacity=cfg.replay_capacity,
        obs_shape=(63, 63, 3),
        use_kernel_mask=(schedule.network_mode == "kernel_mask"),
        use_cbs=(schedule.network_mode == "cbs"),
    )

    wandb_run = init_wandb_run(
        project=cfg.wandb_project,
        experiment_name="exp-6",
        method_or_condition=condition,
        seed=seed,
        config={
            "condition": condition,
            "seed": seed,
            "total_timesteps": cfg.total_timesteps,
            "schedule": schedule.to_dict(),
        },
        enabled=cfg.wandb_enabled,
    )

    write_seed_metadata(
        out,
        condition=condition,
        seed=seed,
        wandb_run=wandb_run,
        status="running",
        extras={
            "device": str(device),
            "schedule": schedule.to_dict(),
            "training_cfg": cfg.__dict__,
        },
    )

    obs, _ = env.reset(seed=seed)
    ep_reward = 0.0
    ep_length = 0
    train_episode_rewards: List[float] = []
    checkpoint_evals: List[Dict] = []

    try:
        for step in range(cfg.total_timesteps):
            progress = step / max(1, cfg.total_timesteps)
            env.set_progress(progress)
            agent.set_rf_progress(progress, schedule)

            eps = _epsilon_at(step, cfg)
            action = agent.act(obs, epsilon=eps)
            next_obs, reward, done, trunc, _ = env.step(action)
            agent.observe(
                Transition(
                    obs=obs,
                    action=action,
                    reward=reward,
                    next_obs=next_obs,
                    done=done or trunc,
                )
            )
            obs = next_obs
            ep_reward += reward
            ep_length += 1

            if done or trunc:
                train_episode_rewards.append(float(ep_reward))
                if wandb_run is not None:
                    wandb_run.log(
                        {"train/ep_reward": ep_reward, "train/ep_len": ep_length}, step=step
                    )
                ep_reward = 0.0
                ep_length = 0
                obs, _ = env.reset(seed=seed + step)

            if step >= cfg.learning_starts:
                info = agent.update()
                if step % 100 == 0 and wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/loss": info["loss"],
                            "train/epsilon": eps,
                            "cfs/freq_cutoff": schedule.get_freq_cutoff(progress),
                            "cfs/kernel_radius": schedule.get_kernel_radius(progress),
                            "cfs/cbs_sigma": schedule.get_cbs_sigma(progress),
                        },
                        step=step,
                    )

            if (step + 1) % cfg.checkpoint_interval == 0:
                evs = _evaluate(
                    agent=agent,
                    schedule=schedule,
                    num_episodes=max(5, cfg.final_eval_episodes // 3),
                    max_steps=cfg.max_episode_steps,
                    seed=seed + 9000 + step,
                )
                evs["step"] = step + 1
                checkpoint_evals.append(evs)
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "eval/success_rate": evs["success_rate"],
                            "eval/fitness": evs["fitness"],
                            "eval/avg_reward": (
                                float(np.mean(evs["rewards"])) if evs["rewards"] else 0.0
                            ),
                        },
                        step=step,
                    )

        final = _evaluate(
            agent=agent,
            schedule=schedule,
            num_episodes=cfg.final_eval_episodes,
            max_steps=cfg.max_episode_steps,
            seed=seed + 99999,
        )
    finally:
        finish_wandb_run(wandb_run)

    results = {
        "condition": condition,
        "seed": seed,
        "total_steps": cfg.total_timesteps,
        "train_episode_rewards": train_episode_rewards,
        "checkpoint_evals": checkpoint_evals,
        "eval_success_rate": final["success_rate"],
        "eval_efficiency": final["efficiency"],
        "eval_normalized_reward": final["normalized_reward"],
        "eval_fitness": final["fitness"],
        "eval_rewards": final["rewards"],
        "eval_lengths": final["lengths"],
        "ended_at": time.time(),
    }
    with results_file.open("w") as f:
        json.dump(results, f, indent=2)

    write_seed_metadata(
        out,
        condition=condition,
        seed=seed,
        wandb_run=wandb_run,
        status="completed",
        extras={
            "final_metrics": {
                "eval_success_rate": final["success_rate"],
                "eval_fitness": final["fitness"],
            }
        },
    )
    return results

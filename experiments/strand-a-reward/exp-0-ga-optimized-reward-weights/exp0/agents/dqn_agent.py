"""
Double DQN Agent with intrinsic reward support.

Implements Double DQN with:
- Epsilon-greedy exploration with decay
- Target network soft/hard updates
- Integration with composite rewards
- Save/load functionality
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .networks.q_network import create_q_network
from .replay_buffer import PrioritizedReplayBuffer, ReplayBuffer


@dataclass
class DQNConfig:
    """Configuration for DQN agent."""

    input_channels: int = 3
    input_height: int = 64
    input_width: int = 64
    num_actions: int = 12
    encoder_feature_dim: int = 512
    hidden_dims: Tuple[int, ...] = (512, 256)
    dueling: bool = True
    noisy: bool = False
    encoder_type: str = "cnn"
    conv_channels: Tuple[int, ...] = (32, 64, 64)
    kernel_sizes: Tuple[int, ...] = (8, 4, 3)
    strides: Tuple[int, ...] = (4, 2, 1)
    learning_rate: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 32
    buffer_size: int = 100000
    learning_starts: int = 1000
    train_frequency: int = 4
    gradient_steps: int = 1
    target_update_frequency: int = 1000
    tau: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50000
    double_dqn: bool = True
    use_per: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    device: str = "auto"


class DQNAgent:
    """Double DQN Agent for Craftax environments."""

    def __init__(self, config: DQNConfig):
        self.config = config

        if config.device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(config.device)

        network_kwargs = {
            "input_channels": config.input_channels,
            "input_height": config.input_height,
            "input_width": config.input_width,
            "num_actions": config.num_actions,
            "encoder_feature_dim": config.encoder_feature_dim,
            "hidden_dims": list(config.hidden_dims),
            "dueling": config.dueling,
            "noisy": config.noisy,
            "encoder_type": config.encoder_type,
            "conv_channels": list(config.conv_channels),
            "kernel_sizes": list(config.kernel_sizes),
            "strides": list(config.strides),
        }

        self.q_network = create_q_network(**network_kwargs).to(self.device)
        self.target_network = create_q_network(**network_kwargs).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.learning_rate)

        # Seed the replay buffer's sampler from the (seeded) global RNG so minibatch
        # sampling is reproducible. The buffer otherwise builds np.random.default_rng(None),
        # which draws from OS entropy independently of np.random.seed(), making training
        # non-reproducible at a fixed seed. When the caller has seeded np.random (the
        # winner's-curse reeval path does, via enable_determinism) this is deterministic;
        # otherwise it stays random, preserving prior behaviour for other consumers.
        buffer_seed = int(np.random.randint(0, 2**31 - 1))
        if config.use_per:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=config.buffer_size,
                alpha=config.per_alpha,
                beta_start=config.per_beta_start,
                beta_end=config.per_beta_end,
                seed=buffer_seed,
            )
        else:
            self.replay_buffer = ReplayBuffer(capacity=config.buffer_size, seed=buffer_seed)

        self.epsilon = config.epsilon_start
        self._epsilon_decay_rate = (
            config.epsilon_start - config.epsilon_end
        ) / config.epsilon_decay_steps

        self.total_steps = 0
        self.training_steps = 0

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> int:
        if not deterministic and not self.config.noisy:
            if np.random.random() < self.epsilon:
                return np.random.randint(self.config.num_actions)

        with torch.no_grad():
            obs_tensor = self._preprocess_obs(obs)
            if self.config.noisy:
                self.q_network.reset_noise()
            q_values = self.q_network(obs_tensor)
            action = q_values.argmax(dim=1).item()

        return int(action)

    def _preprocess_obs(self, obs: np.ndarray) -> torch.Tensor:
        if obs.ndim == 3:
            obs = np.expand_dims(obs, 0)
        return torch.FloatTensor(obs).to(self.device)

    def store_transition(
        self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool
    ) -> None:
        self.replay_buffer.push(obs, action, reward, next_obs, done)
        self.total_steps += 1

        if self.epsilon > self.config.epsilon_end:
            self.epsilon = max(self.config.epsilon_end, self.epsilon - self._epsilon_decay_rate)

    def train_step(self) -> Optional[Dict[str, float]]:
        if self.total_steps < self.config.learning_starts:
            return None
        if self.total_steps % self.config.train_frequency != 0:
            return None
        if not self.replay_buffer.is_ready(self.config.batch_size):
            return None

        total_loss = 0.0
        total_td_error = 0.0

        for _ in range(self.config.gradient_steps):
            loss, td_error = self._update_network()
            total_loss += loss
            total_td_error += td_error

        self.training_steps += 1

        if self.training_steps % self.config.target_update_frequency == 0:
            self._update_target_network()

        return {
            "loss": total_loss / self.config.gradient_steps,
            "td_error": total_td_error / self.config.gradient_steps,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
        }

    def _update_network(self) -> Tuple[float, float]:
        if self.config.use_per:
            obs, actions, rewards, next_obs, dones, weights, indices = (
                self.replay_buffer.sample_torch(self.config.batch_size, self.device)
            )
        else:
            obs, actions, rewards, next_obs, dones = self.replay_buffer.sample_torch(
                self.config.batch_size, self.device
            )
            weights = torch.ones(self.config.batch_size, device=self.device)

        if self.config.noisy:
            self.q_network.reset_noise()
            self.target_network.reset_noise()

        q_values = self.q_network(obs)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.config.double_dqn:
                next_q_values = self.q_network(next_obs)
                next_actions = next_q_values.argmax(dim=1, keepdim=True)
                target_next_q = self.target_network(next_obs)
                next_q = target_next_q.gather(1, next_actions).squeeze(1)
            else:
                target_next_q = self.target_network(next_obs)
                next_q = target_next_q.max(dim=1)[0]

            target_q = rewards + self.config.gamma * next_q * (1 - dones)

        td_error = torch.abs(current_q - target_q).detach()
        loss = (weights * F.mse_loss(current_q, target_q, reduction="none")).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.optimizer.step()

        if self.config.use_per:
            self.replay_buffer.update_priorities(indices, td_error.cpu().numpy())

        return loss.item(), td_error.mean().item()

    def _update_target_network(self) -> None:
        if self.config.tau >= 1.0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        else:
            for target_param, param in zip(
                self.target_network.parameters(), self.q_network.parameters()
            ):
                target_param.data.copy_(
                    self.config.tau * param.data + (1 - self.config.tau) * target_param.data
                )

    def save(self, path: str) -> None:
        state = {
            "config": self.config,
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "total_steps": self.total_steps,
            "training_steps": self.training_steps,
        }
        torch.save(state, path)

    def load(self, path: str) -> None:
        state = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(state["q_network"])
        self.target_network.load_state_dict(state["target_network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.epsilon = state["epsilon"]
        self.total_steps = state["total_steps"]
        self.training_steps = state["training_steps"]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "training_steps": self.training_steps,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
        }


def create_dqn_agent(config: Optional[Dict[str, Any]] = None, **kwargs) -> DQNAgent:
    if config is None:
        config = {}
    merged_config = {**config, **kwargs}
    dqn_config = DQNConfig(**{k: v for k, v in merged_config.items() if hasattr(DQNConfig, k)})
    return DQNAgent(dqn_config)

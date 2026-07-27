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

    # Network
    input_channels: int = 3
    input_height: int = 64
    input_width: int = 64
    num_actions: int = 12
    encoder_feature_dim: int = 512
    hidden_dims: Tuple[int, ...] = (512, 256)
    dueling: bool = True
    noisy: bool = False
    encoder_type: str = "cnn"
    input_dim: Optional[int] = None

    # Learning
    learning_rate: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 32
    buffer_size: int = 100000
    learning_starts: int = 1000
    train_frequency: int = 4
    gradient_steps: int = 1

    # Target network
    target_update_frequency: int = 1000
    tau: float = 1.0  # 1.0 = hard update, <1.0 = soft update

    # Exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50000

    # Double DQN
    double_dqn: bool = True

    # Prioritized replay
    use_per: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0

    # Device
    device: str = "auto"


class DQNAgent:
    """
    Double DQN Agent for Craftax environments.

    Supports both standard and prioritized experience replay,
    dueling architecture, and noisy networks.
    """

    def __init__(self, config: DQNConfig):
        """
        Initialize DQN agent.

        Args:
            config: Agent configuration
        """
        self.config = config

        # Set device
        if config.device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(config.device)

        # Create Q-networks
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
        }

        if config.input_dim is not None:
            network_kwargs["input_dim"] = config.input_dim

        self.q_network = create_q_network(**network_kwargs).to(self.device)
        self.target_network = create_q_network(**network_kwargs).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.learning_rate)

        # Replay buffer
        if config.use_per:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=config.buffer_size,
                alpha=config.per_alpha,
                beta_start=config.per_beta_start,
                beta_end=config.per_beta_end,
            )
        else:
            self.replay_buffer = ReplayBuffer(capacity=config.buffer_size)

        # Exploration
        self.epsilon = config.epsilon_start
        self._epsilon_decay_rate = (
            config.epsilon_start - config.epsilon_end
        ) / config.epsilon_decay_steps

        # Training state
        self.total_steps = 0
        self.training_steps = 0

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            obs: Current observation
            deterministic: If True, always select best action

        Returns:
            Selected action index
        """
        # Epsilon-greedy (or always greedy if noisy networks)
        if not deterministic and not self.config.noisy:
            if np.random.random() < self.epsilon:
                return np.random.randint(self.config.num_actions)

        # Get Q-values
        with torch.no_grad():
            obs_tensor = self._preprocess_obs(obs)
            if self.config.noisy:
                self.q_network.reset_noise()
            q_values = self.q_network(obs_tensor)
            action = q_values.argmax(dim=1).item()

        return int(action)

    def _preprocess_obs(self, obs: np.ndarray) -> torch.Tensor:
        """Preprocess observation for network input."""
        if obs.ndim == 3:
            obs = np.expand_dims(obs, 0)
        return torch.FloatTensor(obs).to(self.device)

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Store transition in replay buffer."""
        self.replay_buffer.push(obs, action, reward, next_obs, done)
        self.total_steps += 1

        # Update epsilon
        if self.epsilon > self.config.epsilon_end:
            self.epsilon = max(self.config.epsilon_end, self.epsilon - self._epsilon_decay_rate)

    def train_step(self) -> Optional[Dict[str, float]]:
        """
        Perform one training step.

        Returns:
            Dictionary of training metrics, or None if not ready to train
        """
        # Check if ready to train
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

        # Update target network
        if self.training_steps % self.config.target_update_frequency == 0:
            self._update_target_network()

        return {
            "loss": total_loss / self.config.gradient_steps,
            "td_error": total_td_error / self.config.gradient_steps,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
        }

    def _update_network(self) -> Tuple[float, float]:
        """Perform one gradient update."""
        if self.config.use_per:
            obs, actions, rewards, next_obs, dones, weights, indices = (
                self.replay_buffer.sample_torch(self.config.batch_size, self.device)
            )
        else:
            obs, actions, rewards, next_obs, dones = self.replay_buffer.sample_torch(
                self.config.batch_size, self.device
            )
            weights = torch.ones(self.config.batch_size, device=self.device)

        # Reset noise for noisy networks
        if self.config.noisy:
            self.q_network.reset_noise()
            self.target_network.reset_noise()

        # Current Q-values
        q_values = self.q_network(obs)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q-values
        with torch.no_grad():
            if self.config.double_dqn:
                # Double DQN: use online network to select actions
                next_q_values = self.q_network(next_obs)
                next_actions = next_q_values.argmax(dim=1, keepdim=True)
                # Use target network to evaluate
                target_next_q = self.target_network(next_obs)
                next_q = target_next_q.gather(1, next_actions).squeeze(1)
            else:
                # Standard DQN
                target_next_q = self.target_network(next_obs)
                next_q = target_next_q.max(dim=1)[0]

            target_q = rewards + self.config.gamma * next_q * (1 - dones)

        # TD error
        td_error = torch.abs(current_q - target_q).detach()

        # Loss
        loss = (weights * F.mse_loss(current_q, target_q, reduction="none")).mean()

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.optimizer.step()

        # Update priorities for PER
        if self.config.use_per:
            self.replay_buffer.update_priorities(indices, td_error.cpu().numpy())

        return loss.item(), td_error.mean().item()

    def _update_target_network(self) -> None:
        """Update target network (hard or soft update)."""
        if self.config.tau >= 1.0:
            # Hard update
            self.target_network.load_state_dict(self.q_network.state_dict())
        else:
            # Soft update
            for target_param, param in zip(
                self.target_network.parameters(), self.q_network.parameters()
            ):
                target_param.data.copy_(
                    self.config.tau * param.data + (1 - self.config.tau) * target_param.data
                )

    def save(self, path: str) -> None:
        """Save agent state to file."""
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
        """Load agent state from file."""
        state = torch.load(path, map_location=self.device)

        self.q_network.load_state_dict(state["q_network"])
        self.target_network.load_state_dict(state["target_network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.epsilon = state["epsilon"]
        self.total_steps = state["total_steps"]
        self.training_steps = state["training_steps"]

    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics."""
        return {
            "total_steps": self.total_steps,
            "training_steps": self.training_steps,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
        }


def create_dqn_agent(
    config: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> DQNAgent:
    """
    Factory function to create DQN agent.

    Args:
        config: Configuration dictionary
        **kwargs: Override config values

    Returns:
        Configured DQN agent
    """
    if config is None:
        config = {}

    # Merge config dict with kwargs
    merged_config = {**config, **kwargs}

    # Create config object
    dqn_config = DQNConfig(**{k: v for k, v in merged_config.items() if hasattr(DQNConfig, k)})

    return DQNAgent(dqn_config)

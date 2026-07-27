"""
Double DQN Agent with a foveated gaze head (exp-3).

Extensions vs. exp-2:
- `DQNConfig` carries gaze hyperparameters (`gaze_num_tiles`, `gaze_loss_weight`,
  `gaze_policy`, `gaze_entropy_beta`).
- `select_action()` returns `(action, gaze_idx)`. The gaze tile is either
  fixed-center, uniform-random, or sampled from the learned gaze head,
  controlled by `gaze_policy`.
- `_update_network()` adds a REINFORCE-style gaze loss:
      L_gaze = -E[log pi(gaze_idx | s) * |td_error|.detach()] * gaze_loss_weight
  plus an optional entropy bonus: + beta * H(pi_gaze).

The `gaze_idx` for learning comes from the replay buffer's stored value --
this ensures the gaze loss is attached to the exact tile the agent attended
at env-step time, not a re-sampled one.
"""

from __future__ import annotations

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
    """Configuration for the DQN agent (exp-3: gaze-aware)."""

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
    tau: float = 1.0

    # Exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50000

    # Double DQN
    double_dqn: bool = True

    # Prioritized replay (disabled in exp-3 by default)
    use_per: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0

    # Gaze head (exp-3)
    gaze_num_tiles: int = 0
    gaze_loss_weight: float = 1e-3
    gaze_policy: str = "learned"  # "fixed_center", "random", "learned"
    gaze_entropy_beta: float = 0.0
    gaze_head_hidden: int = 256
    # True centre of this repo's 8x8 Crafter grid (r=4, c=4). Deviates from the vendored
    # exp-3 default of 40, which is the 9x9 Craftax centre and lands on (5, 0) here.
    gaze_fixed_tile_idx: int = 36

    # Device
    device: str = "auto"


class DQNAgent:
    """Double DQN agent with a foveated gaze head."""

    def __init__(self, config: DQNConfig):
        self.config = config

        # Device
        if config.device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(config.device)

        # Q-networks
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
            "gaze_num_tiles": config.gaze_num_tiles,
            "gaze_head_hidden": config.gaze_head_hidden,
        }
        if config.input_dim is not None:
            network_kwargs["input_dim"] = config.input_dim

        self.q_network = create_q_network(**network_kwargs).to(self.device)
        # Target network does NOT need the gaze head.
        target_kwargs = dict(network_kwargs)
        target_kwargs["gaze_num_tiles"] = 0
        self.target_network = create_q_network(**target_kwargs).to(self.device)
        self._copy_shared_params_to_target()
        self.target_network.train(False)  # inference mode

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
        self._epsilon_decay_rate = (config.epsilon_start - config.epsilon_end) / max(
            config.epsilon_decay_steps, 1
        )

        # Training state
        self.total_steps = 0
        self.training_steps = 0

        # Gaze cache (for logging)
        self.last_gaze_idx: int = config.gaze_fixed_tile_idx
        self.last_gaze_entropy: float = 0.0

        self._gaze_rng = np.random.default_rng()

    def _copy_shared_params_to_target(self) -> None:
        src = self.q_network.state_dict()
        dst = self.target_network.state_dict()
        for k in dst.keys():
            if k in src:
                dst[k] = src[k]
        self.target_network.load_state_dict(dst)

    # -- Action / gaze selection ------------------------------------------

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, int]:
        """Return (action, gaze_idx). gaze_idx=-1 means 'no active gaze'."""
        gaze_idx = self._pick_gaze(obs, deterministic=deterministic)

        if not deterministic and not self.config.noisy:
            if np.random.random() < self.epsilon:
                action = int(np.random.randint(self.config.num_actions))
                self.last_gaze_idx = gaze_idx
                return action, gaze_idx

        with torch.no_grad():
            obs_tensor = self._preprocess_obs(obs)
            if self.config.noisy:
                self.q_network.reset_noise()
            q_values = self.q_network(obs_tensor, return_gaze=False)
            action = int(q_values.argmax(dim=1).item())

        self.last_gaze_idx = gaze_idx
        return action, gaze_idx

    def _pick_gaze(self, obs: np.ndarray, deterministic: bool) -> int:
        policy = self.config.gaze_policy
        if self.config.gaze_num_tiles <= 0 or policy not in (
            "fixed_center",
            "random",
            "learned",
        ):
            return -1

        if policy == "fixed_center":
            return int(self.config.gaze_fixed_tile_idx)

        if policy == "random":
            return int(self._gaze_rng.integers(0, self.config.gaze_num_tiles))

        # learned
        with torch.no_grad():
            obs_tensor = self._preprocess_obs(obs)
            _, gaze_logits = self.q_network(obs_tensor, return_gaze=True)
            if deterministic:
                idx = int(gaze_logits.argmax(dim=1).item())
            else:
                probs = F.softmax(gaze_logits, dim=1)
                idx = int(torch.multinomial(probs[0], num_samples=1).item())
            probs = F.softmax(gaze_logits, dim=1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1).mean().item()
            self.last_gaze_entropy = float(ent)
        return idx

    def _preprocess_obs(self, obs: np.ndarray) -> torch.Tensor:
        if obs.ndim == 3:
            obs = np.expand_dims(obs, 0)
        return torch.FloatTensor(obs).to(self.device)

    # -- Transitions / training -------------------------------------------

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        gaze_idx: int = -1,
    ) -> None:
        self.replay_buffer.push(obs, action, reward, next_obs, done, gaze_idx=gaze_idx)
        self.total_steps += 1

        if self.epsilon > self.config.epsilon_end:
            self.epsilon = max(
                self.config.epsilon_end,
                self.epsilon - self._epsilon_decay_rate,
            )

    def train_step(self) -> Optional[Dict[str, float]]:
        if self.total_steps < self.config.learning_starts:
            return None
        if self.total_steps % self.config.train_frequency != 0:
            return None
        if not self.replay_buffer.is_ready(self.config.batch_size):
            return None

        total_loss = 0.0
        total_td = 0.0
        total_gaze_loss = 0.0
        total_gaze_entropy = 0.0

        for _ in range(self.config.gradient_steps):
            m = self._update_network()
            total_loss += m["loss"]
            total_td += m["td_error"]
            total_gaze_loss += m["gaze_loss"]
            total_gaze_entropy += m["gaze_entropy"]

        self.training_steps += 1
        if self.training_steps % self.config.target_update_frequency == 0:
            self._update_target_network()

        g = max(self.config.gradient_steps, 1)
        return {
            "loss": total_loss / g,
            "td_error": total_td / g,
            "gaze_loss": total_gaze_loss / g,
            "gaze_entropy": total_gaze_entropy / g,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
        }

    def _update_network(self) -> Dict[str, float]:
        if self.config.use_per:
            obs, actions, rewards, next_obs, dones, weights, indices, gaze_idxs = (
                self.replay_buffer.sample_torch(self.config.batch_size, self.device)
            )
        else:
            obs, actions, rewards, next_obs, dones, gaze_idxs = self.replay_buffer.sample_torch(
                self.config.batch_size, self.device
            )
            weights = torch.ones(self.config.batch_size, device=self.device)

        if self.config.noisy:
            self.q_network.reset_noise()
            self.target_network.reset_noise()

        use_gaze = self.config.gaze_num_tiles > 0 and self.config.gaze_policy == "learned"

        if use_gaze:
            q_values, gaze_logits = self.q_network(obs, return_gaze=True)
        else:
            q_values = self.q_network(obs, return_gaze=False)
            gaze_logits = None

        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.config.double_dqn:
                next_q_values = self.q_network(next_obs, return_gaze=False)
                next_actions = next_q_values.argmax(dim=1, keepdim=True)
                target_next_q = self.target_network(next_obs)
                next_q = target_next_q.gather(1, next_actions).squeeze(1)
            else:
                target_next_q = self.target_network(next_obs)
                next_q = target_next_q.max(dim=1)[0]
            target_q = rewards + self.config.gamma * next_q * (1 - dones)

        td_error = torch.abs(current_q - target_q).detach()
        td_loss = (weights * F.mse_loss(current_q, target_q, reduction="none")).mean()

        gaze_loss_t = torch.tensor(0.0, device=self.device)
        gaze_entropy_t = torch.tensor(0.0, device=self.device)
        if use_gaze and gaze_logits is not None:
            valid_mask = gaze_idxs >= 0
            if valid_mask.any():
                log_probs = F.log_softmax(gaze_logits, dim=1)
                chosen_log_prob = log_probs.gather(1, gaze_idxs.clamp_min(0).unsqueeze(1)).squeeze(
                    1
                )
                advantage = td_error
                reinforce = -(chosen_log_prob * advantage)
                reinforce = reinforce[valid_mask].mean()

                if self.config.gaze_entropy_beta > 0.0:
                    probs = F.softmax(gaze_logits, dim=1)
                    ent = -(probs * log_probs).sum(dim=1)
                    gaze_entropy_t = ent[valid_mask].mean()
                    gaze_loss_t = (
                        self.config.gaze_loss_weight * reinforce
                        - self.config.gaze_entropy_beta * gaze_entropy_t
                    )
                else:
                    gaze_loss_t = self.config.gaze_loss_weight * reinforce
                    with torch.no_grad():
                        probs = F.softmax(gaze_logits, dim=1)
                        gaze_entropy_t = -(probs * log_probs).sum(dim=1)[valid_mask].mean()

        loss = td_loss + gaze_loss_t

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.optimizer.step()

        if self.config.use_per:
            self.replay_buffer.update_priorities(indices, td_error.cpu().numpy())

        return {
            "loss": float(td_loss.item()),
            "td_error": float(td_error.mean().item()),
            "gaze_loss": (
                float(gaze_loss_t.item()) if isinstance(gaze_loss_t, torch.Tensor) else 0.0
            ),
            "gaze_entropy": (
                float(gaze_entropy_t.item()) if isinstance(gaze_entropy_t, torch.Tensor) else 0.0
            ),
        }

    def _update_target_network(self) -> None:
        if self.config.tau >= 1.0:
            self._copy_shared_params_to_target()
        else:
            src = self.q_network.state_dict()
            dst = self.target_network.state_dict()
            for k in dst.keys():
                if k in src:
                    dst[k] = self.config.tau * src[k] + (1 - self.config.tau) * dst[k]
            self.target_network.load_state_dict(dst)

    # -- Persistence -------------------------------------------------------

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
            "gaze_policy": self.config.gaze_policy,
            "last_gaze_idx": self.last_gaze_idx,
            "last_gaze_entropy": self.last_gaze_entropy,
        }


def create_dqn_agent(
    config: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> DQNAgent:
    if config is None:
        config = {}
    merged = {**config, **kwargs}
    dqn_cfg = DQNConfig(**{k: v for k, v in merged.items() if hasattr(DQNConfig, k)})
    return DQNAgent(dqn_cfg)

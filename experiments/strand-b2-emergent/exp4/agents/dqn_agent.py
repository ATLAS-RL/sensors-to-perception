"""
Double DQN Agent with a learned soft-attention mask head (exp-4).

Key differences vs. exp-3:
- `gaze_head` output of the DuelingQNetwork is reinterpreted as a continuous
  softmax mask over 81 tiles (not a discrete categorical over tile choices).
- `select_action()` returns `(action, mask)` where `mask` is a length-81 numpy
  array (softmax-normalized), not an integer tile index.
- No REINFORCE. `_update_network()` recomputes the mask from the raw obs with
  the online network, applies a differentiable per-tile blur via
  `apply_mask_torch`, runs Q on the blurred obs, and computes the TD loss.
  The TD gradient flows through the blur into the mask head directly.
- Loss adds `-mask_beta * H(mask).mean()` (entropy penalty). beta>0 pushes
  the mask toward peakedness; this is the only pressure driving "foveation
  emergence."

The replay buffer stores **raw (unblurred)** observations so that the mask +
blur can be recomputed at training time with the current network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from ..sensory import NUM_TILES, apply_mask_torch, onehot_mask, uniform_mask
from .networks.q_network import create_q_network
from .replay_buffer import PrioritizedReplayBuffer, ReplayBuffer


@dataclass
class DQNConfig:
    """Configuration for the DQN agent (exp-4: learned soft-mask)."""

    # Network
    input_channels: int = 3
    input_height: int = 63
    input_width: int = 63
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

    # Prioritized replay (disabled in exp-4 by default)
    use_per: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0

    # Mask head (exp-4).
    #   policy:
    #     - "learned": softmax of gaze_head output; entropy penalty with mask_beta.
    #     - "uniform": frozen uniform 1/81 mask (sanity floor).
    #     - "onehot_center": frozen one-hot at tile 40 (fixed-gaze baseline).
    #     - "none":    no mask applied; Q on raw obs (pixel baseline).
    #     - "external": wrapper owns the mask (e.g. the exp-3 prescribed fovea);
    #                    agent skips mask-head entirely.
    mask_num_tiles: int = NUM_TILES
    mask_policy: str = "learned"
    mask_beta: float = 1e-3
    mask_sigma_max: float = 4.0
    mask_pyramid_levels: int = 5
    mask_head_hidden: int = 256

    # Device
    device: str = "auto"


_ALLOWED_POLICIES = ("learned", "uniform", "onehot_center", "none", "external")


class DQNAgent:
    """Double DQN agent with a learned soft-attention mask head (exp-4)."""

    def __init__(self, config: DQNConfig):
        self.config = config
        if config.mask_policy not in _ALLOWED_POLICIES:
            raise ValueError(
                f"mask_policy must be one of {_ALLOWED_POLICIES}, got {config.mask_policy!r}"
            )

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

        # Q-networks — only the "learned" policy needs the mask head.
        attach_head = config.mask_policy == "learned"
        self._attach_head = attach_head
        self._apply_blur = config.mask_policy in ("learned", "uniform", "onehot_center")

        net_kwargs = dict(
            input_channels=config.input_channels,
            input_height=config.input_height,
            input_width=config.input_width,
            num_actions=config.num_actions,
            encoder_feature_dim=config.encoder_feature_dim,
            hidden_dims=list(config.hidden_dims),
            dueling=config.dueling,
            noisy=config.noisy,
            encoder_type=config.encoder_type,
            gaze_num_tiles=config.mask_num_tiles if attach_head else 0,
            gaze_head_hidden=config.mask_head_hidden,
        )
        if config.input_dim is not None:
            net_kwargs["input_dim"] = config.input_dim

        self.q_network = create_q_network(**net_kwargs).to(self.device)
        target_kwargs = dict(net_kwargs)
        target_kwargs["gaze_num_tiles"] = 0
        self.target_network = create_q_network(**target_kwargs).to(self.device)
        self._copy_shared_params_to_target()
        self.target_network.train(False)

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.learning_rate)

        # Replay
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

        # Precomputed baseline masks.
        self._uniform_mask_np = uniform_mask()  # (81,) float32
        self._onehot_center_np = onehot_mask(NUM_TILES // 2)

        # State
        self.total_steps = 0
        self.training_steps = 0
        self.last_mask: Optional[np.ndarray] = None
        self.last_mask_entropy: float = 0.0

    # -- Target sync ------------------------------------------------------

    def _copy_shared_params_to_target(self) -> None:
        src = self.q_network.state_dict()
        dst = self.target_network.state_dict()
        for k in dst.keys():
            if k in src:
                dst[k] = src[k]
        self.target_network.load_state_dict(dst)

    # -- Mask computation -------------------------------------------------

    def _compute_mask(self, obs: np.ndarray, deterministic: bool) -> Optional[np.ndarray]:
        """Return the 81-d softmax mask for the current step, or None if no mask."""
        policy = self.config.mask_policy
        if policy in ("none", "external"):
            return None
        if policy == "uniform":
            return self._uniform_mask_np.copy()
        if policy == "onehot_center":
            return self._onehot_center_np.copy()
        # learned
        with torch.no_grad():
            x = self._preprocess_obs(obs)
            _, mask_logits = self.q_network(x, return_gaze=True)
            probs = F.softmax(mask_logits, dim=1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1).mean().item()
            self.last_mask_entropy = float(ent)
            mask = probs[0].detach().cpu().numpy().astype(np.float32)
        return mask

    # -- Action selection -------------------------------------------------

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, Optional[np.ndarray]]:
        """Return (action, mask). mask is None when policy in {none, external}.

        Internally the agent applies the per-tile blur (via `apply_mask_torch`)
        before the Q-forward so the greedy action is based on what the agent
        would see through its attention window — matching the training-time
        forward exactly.
        """
        mask = self._compute_mask(obs, deterministic=deterministic)

        if not deterministic and not self.config.noisy:
            if np.random.random() < self.epsilon:
                action = int(np.random.randint(self.config.num_actions))
                self.last_mask = mask
                return action, mask

        with torch.no_grad():
            x = self._preprocess_obs(obs)
            if self._apply_blur and mask is not None:
                m = torch.as_tensor(mask, dtype=x.dtype, device=x.device).unsqueeze(0)
                x = apply_mask_torch(
                    x,
                    m,
                    sigma_max=self.config.mask_sigma_max,
                    pyramid_levels=self.config.mask_pyramid_levels,
                )
            if self.config.noisy:
                self.q_network.reset_noise()
            q_values = self.q_network(x, return_gaze=False)
            action = int(q_values.argmax(dim=1).item())

        self.last_mask = mask
        return action, mask

    def _preprocess_obs(self, obs: np.ndarray) -> torch.Tensor:
        if obs.ndim == 3:
            obs = np.expand_dims(obs, 0)
        # (B, H, W, C) -> (B, C, H, W) if needed.
        t = torch.as_tensor(obs, dtype=torch.float32)
        if t.dim() == 4 and t.shape[-1] in (1, 3):
            t = t.permute(0, 3, 1, 2).contiguous()
        # If obs is uint8 in [0, 255], rescale. Heuristic: max > 1.5 -> divide.
        if t.max() > 1.5:
            t = t / 255.0
        return t.to(self.device)

    # -- Transitions ------------------------------------------------------

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        gaze_idx: int = -1,  # back-compat with replay buffer signature; unused in exp-4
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

        totals = {"loss": 0.0, "td_error": 0.0, "mask_loss": 0.0, "mask_entropy": 0.0}
        for _ in range(self.config.gradient_steps):
            m = self._update_network()
            for k in totals:
                totals[k] += m.get(k, 0.0)

        self.training_steps += 1
        if self.training_steps % self.config.target_update_frequency == 0:
            self._update_target_network()

        g = max(self.config.gradient_steps, 1)
        return {
            "loss": totals["loss"] / g,
            "td_error": totals["td_error"] / g,
            "mask_loss": totals["mask_loss"] / g,
            "mask_entropy": totals["mask_entropy"] / g,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
        }

    # -- Training step (differentiable blur) ------------------------------

    def _update_network(self) -> Dict[str, float]:
        if self.config.use_per:
            obs, actions, rewards, next_obs, dones, weights, indices, _ = (
                self.replay_buffer.sample_torch(self.config.batch_size, self.device)
            )
        else:
            obs, actions, rewards, next_obs, dones, _ = self.replay_buffer.sample_torch(
                self.config.batch_size, self.device
            )
            weights = torch.ones(self.config.batch_size, device=self.device)

        if self.config.noisy:
            self.q_network.reset_noise()
            self.target_network.reset_noise()

        # If obs comes as NHWC from the buffer, convert to NCHW for the encoder.
        if obs.dim() == 4 and obs.shape[-1] in (1, 3):
            obs = obs.permute(0, 3, 1, 2).contiguous()
            next_obs = next_obs.permute(0, 3, 1, 2).contiguous()
        # uint8 rescale heuristic.
        if obs.dtype == torch.uint8 or obs.max() > 1.5:
            obs = obs.to(torch.float32) / 255.0
            next_obs = next_obs.to(torch.float32) / 255.0

        # Compute the online mask from raw obs.
        mask: Optional[torch.Tensor] = None
        mask_entropy_t = torch.tensor(0.0, device=self.device)
        mask_loss_t = torch.tensor(0.0, device=self.device)

        if self.config.mask_policy == "learned":
            # Forward obs through encoder+mask head (shared encoder with Q).
            _, mask_logits = self.q_network(obs, return_gaze=True)
            mask = F.softmax(mask_logits, dim=1)  # (B, 81)
            # Entropy per-sample, then mean.
            ent = -(mask * torch.log(mask.clamp_min(1e-12))).sum(dim=1)
            mask_entropy_t = ent.mean()
            # Entropy penalty: add +beta * H to the loss. Gradient descent
            # minimizes the loss, which reduces entropy when beta > 0,
            # pushing the mask toward peakedness. (Flipping the sign convention
            # from the earlier plan text: the correct sign is +beta*H, not -beta*H.)
            mask_loss_t = self.config.mask_beta * mask_entropy_t
        elif self.config.mask_policy == "uniform":
            mask = torch.full(
                (obs.shape[0], NUM_TILES),
                1.0 / NUM_TILES,
                dtype=obs.dtype,
                device=self.device,
            )
        elif self.config.mask_policy == "onehot_center":
            mask = torch.zeros(obs.shape[0], NUM_TILES, dtype=obs.dtype, device=self.device)
            mask[:, NUM_TILES // 2] = 1.0
        # else: "none" / "external" -> no mask applied here.

        # Apply blur if this policy uses one.
        if self._apply_blur and mask is not None:
            obs_blurred = apply_mask_torch(
                obs,
                mask,
                sigma_max=self.config.mask_sigma_max,
                pyramid_levels=self.config.mask_pyramid_levels,
            )
            with torch.no_grad():
                # For the target network we use the blurred next_obs under a
                # frozen mask (argmax of current mask for "learned"; same frozen
                # masks for the baselines).
                if self.config.mask_policy == "learned":
                    _, nmask_logits = self.q_network(next_obs, return_gaze=True)
                    n_probs = F.softmax(nmask_logits, dim=1)
                    # Detach to stop gradient through next-step mask (standard
                    # double-DQN target-only-forward discipline).
                    next_obs_blurred = apply_mask_torch(
                        next_obs,
                        n_probs.detach(),
                        sigma_max=self.config.mask_sigma_max,
                        pyramid_levels=self.config.mask_pyramid_levels,
                    )
                else:
                    next_obs_blurred = apply_mask_torch(
                        next_obs,
                        mask.detach(),
                        sigma_max=self.config.mask_sigma_max,
                        pyramid_levels=self.config.mask_pyramid_levels,
                    )
        else:
            obs_blurred = obs
            next_obs_blurred = next_obs

        q_values = self.q_network(obs_blurred, return_gaze=False)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.config.double_dqn:
                next_q_online = self.q_network(next_obs_blurred, return_gaze=False)
                next_actions = next_q_online.argmax(dim=1, keepdim=True)
                target_next_q = self.target_network(next_obs_blurred)
                next_q = target_next_q.gather(1, next_actions).squeeze(1)
            else:
                target_next_q = self.target_network(next_obs_blurred)
                next_q = target_next_q.max(dim=1)[0]
            target_q = rewards + self.config.gamma * next_q * (1 - dones)

        td_error = torch.abs(current_q - target_q).detach()
        td_loss = (weights * F.mse_loss(current_q, target_q, reduction="none")).mean()

        loss = td_loss + mask_loss_t

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.optimizer.step()

        if self.config.use_per:
            self.replay_buffer.update_priorities(indices, td_error.cpu().numpy())

        return {
            "loss": float(td_loss.item()),
            "td_error": float(td_error.mean().item()),
            "mask_loss": (
                float(mask_loss_t.item()) if isinstance(mask_loss_t, torch.Tensor) else 0.0
            ),
            "mask_entropy": (
                float(mask_entropy_t.item()) if isinstance(mask_entropy_t, torch.Tensor) else 0.0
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
            "mask_policy": self.config.mask_policy,
            "last_mask_entropy": self.last_mask_entropy,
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

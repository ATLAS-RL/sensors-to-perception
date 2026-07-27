"""
Distillation DQN Agent for privileged perception experiments.

Supports three knowledge transfer modes:
- distill_q_values: KL divergence from frozen symbolic teacher
- auxiliary_prediction: Auxiliary head predicting symbolic obs from CNN features
- progressive_withdrawal: Dual encoder with decaying symbolic weight
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from exp2.agents.dqn_agent import DQNConfig
from exp2.agents.dual_replay_buffer import DualReplayBuffer
from exp2.agents.networks.q_network import create_q_network


@dataclass
class DistillationConfig:
    """Configuration for distillation-specific parameters."""

    mode: str = "distill_q_values"  # distill_q_values, auxiliary_prediction, progressive_withdrawal
    temperature: float = 3.0
    distill_weight: float = 1.0
    aux_weight: float = 0.5
    symbolic_obs_dim: int = 1345
    withdrawal_schedule: str = "linear"  # linear decay from 1.0 to 0.0
    # Absolute-step horizon for symbolic withdrawal. If None, falls back to
    # total_timesteps (original relative-to-training-length behaviour). Set
    # explicitly (e.g. 10_000) to withdraw by a fixed step count regardless
    # of the total horizon — needed to isolate the curriculum effect from
    # the epsilon-decay / buffer-turnover timing (Plan 1's lesson).
    withdrawal_horizon_steps: Optional[int] = None


class AuxiliaryHead(nn.Module):
    """Predicts symbolic observations from CNN encoder features."""

    def __init__(self, feature_dim: int = 512, symbolic_dim: int = 1345):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, symbolic_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ProgressiveWithdrawalNetwork(nn.Module):
    """
    Dual-encoder network: CNN(pixel) || weight*MLP(symbolic) -> 1024-dim -> Q-values.

    Concatenates CNN features (512) with scaled MLP features (512) = 1024-dim,
    then passes through value/advantage streams.
    """

    def __init__(
        self,
        num_actions: int,
        pixel_encoder_kwargs: dict,
        symbolic_input_dim: int = 1345,
        encoder_feature_dim: int = 512,
        hidden_dims: list = [512, 256],
        noisy: bool = False,
    ):
        super().__init__()
        from exp2.agents.networks.cnn_encoder import create_encoder
        from exp2.agents.networks.mlp_encoder import MLPEncoder
        from exp2.agents.networks.q_network import NoisyLinear

        self.num_actions = num_actions
        self.noisy = noisy

        # Pixel encoder (CNN)
        self.pixel_encoder = create_encoder(
            encoder_type="cnn",
            feature_dim=encoder_feature_dim,
            **pixel_encoder_kwargs,
        )

        # Symbolic encoder (MLP)
        self.symbolic_encoder = MLPEncoder(
            input_dim=symbolic_input_dim,
            feature_dim=encoder_feature_dim,
        )

        # Combined feature dim = 2 * encoder_feature_dim
        combined_dim = 2 * encoder_feature_dim

        linear_cls = NoisyLinear if noisy else nn.Linear

        # Value stream (dueling)
        value_layers = []
        prev_dim = combined_dim
        for hd in hidden_dims:
            value_layers.append(linear_cls(prev_dim, hd))
            value_layers.append(nn.ReLU())
            prev_dim = hd
        value_layers.append(linear_cls(prev_dim, 1))
        self.value_stream = nn.Sequential(*value_layers)

        # Advantage stream (dueling)
        adv_layers = []
        prev_dim = combined_dim
        for hd in hidden_dims:
            adv_layers.append(linear_cls(prev_dim, hd))
            adv_layers.append(nn.ReLU())
            prev_dim = hd
        adv_layers.append(linear_cls(prev_dim, num_actions))
        self.advantage_stream = nn.Sequential(*adv_layers)

        self._init_weights()

    def _init_weights(self):
        for module in list(self.value_stream.modules()) + list(self.advantage_stream.modules()):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        pixel_obs: torch.Tensor,
        symbolic_obs: torch.Tensor,
        symbolic_weight: float = 1.0,
    ) -> torch.Tensor:
        pixel_features = self.pixel_encoder(pixel_obs)
        symbolic_features = self.symbolic_encoder(symbolic_obs)
        combined = torch.cat([pixel_features, symbolic_weight * symbolic_features], dim=1)
        value = self.value_stream(combined)
        advantage = self.advantage_stream(combined)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def forward_pixel_only(self, pixel_obs: torch.Tensor) -> torch.Tensor:
        """Forward with zero symbolic weight (for evaluation)."""
        batch_size = pixel_obs.shape[0]
        symbolic_zeros = torch.zeros(batch_size, 1345, device=pixel_obs.device)
        return self.forward(pixel_obs, symbolic_zeros, symbolic_weight=0.0)

    def reset_noise(self):
        if self.noisy:
            from exp2.agents.networks.q_network import NoisyLinear

            for module in self.modules():
                if isinstance(module, NoisyLinear):
                    module.reset_noise()


class DistillationDQNAgent:
    """
    DQN Agent with knowledge distillation support.

    Three modes:
    - distill_q_values: Standard pixel DQN + KL loss from frozen teacher
    - auxiliary_prediction: Standard pixel DQN + aux head predicting symbolic obs
    - progressive_withdrawal: Dual encoder with decaying symbolic input
    """

    def __init__(self, dqn_config: DQNConfig, distill_config: DistillationConfig):
        self.dqn_config = dqn_config
        self.distill_config = distill_config
        self.mode = distill_config.mode

        # Device setup
        if dqn_config.device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(dqn_config.device)

        # Build networks based on mode
        if self.mode == "progressive_withdrawal":
            self._init_progressive_withdrawal()
        else:
            self._init_standard_pixel_agent()

        # Teacher network (for distill_q_values mode)
        self.teacher_network = None

        # Auxiliary head (for auxiliary_prediction mode)
        self.aux_head = None
        if self.mode == "auxiliary_prediction":
            self.aux_head = AuxiliaryHead(
                feature_dim=dqn_config.encoder_feature_dim,
                symbolic_dim=distill_config.symbolic_obs_dim,
            ).to(self.device)

        # Replay buffer (dual)
        self.replay_buffer = DualReplayBuffer(capacity=dqn_config.buffer_size)

        # Optimizer — includes aux_head params if applicable
        params = list(self.q_network.parameters())
        if self.aux_head is not None:
            params += list(self.aux_head.parameters())
        self.optimizer = optim.Adam(params, lr=dqn_config.learning_rate)

        # Exploration
        self.epsilon = dqn_config.epsilon_start
        self._epsilon_decay_rate = (
            dqn_config.epsilon_start - dqn_config.epsilon_end
        ) / dqn_config.epsilon_decay_steps

        # Training state
        self.total_steps = 0
        self.training_steps = 0
        self.total_timesteps = None  # Set by trainer for withdrawal schedule

        # Withdrawal weight tracking
        self._current_withdrawal_weight = 1.0

    def _init_standard_pixel_agent(self):
        """Initialize standard pixel CNN Q-networks (for distill and auxiliary modes)."""
        network_kwargs = {
            "input_channels": self.dqn_config.input_channels,
            "input_height": self.dqn_config.input_height,
            "input_width": self.dqn_config.input_width,
            "num_actions": self.dqn_config.num_actions,
            "encoder_feature_dim": self.dqn_config.encoder_feature_dim,
            "hidden_dims": list(self.dqn_config.hidden_dims),
            "dueling": self.dqn_config.dueling,
            "noisy": self.dqn_config.noisy,
            "encoder_type": "cnn",
        }
        self.q_network = create_q_network(**network_kwargs).to(self.device)
        self.target_network = create_q_network(**network_kwargs).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

    def _init_progressive_withdrawal(self):
        """Initialize dual-encoder network for progressive withdrawal."""
        pixel_kwargs = {
            "input_channels": self.dqn_config.input_channels,
            "input_height": self.dqn_config.input_height,
            "input_width": self.dqn_config.input_width,
        }
        self.q_network = ProgressiveWithdrawalNetwork(
            num_actions=self.dqn_config.num_actions,
            pixel_encoder_kwargs=pixel_kwargs,
            symbolic_input_dim=self.distill_config.symbolic_obs_dim,
            encoder_feature_dim=self.dqn_config.encoder_feature_dim,
            hidden_dims=list(self.dqn_config.hidden_dims),
            noisy=self.dqn_config.noisy,
        ).to(self.device)

        self.target_network = ProgressiveWithdrawalNetwork(
            num_actions=self.dqn_config.num_actions,
            pixel_encoder_kwargs=pixel_kwargs,
            symbolic_input_dim=self.distill_config.symbolic_obs_dim,
            encoder_feature_dim=self.dqn_config.encoder_feature_dim,
            hidden_dims=list(self.dqn_config.hidden_dims),
            noisy=self.dqn_config.noisy,
        ).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

    def load_teacher(self, path: str) -> None:
        """Load a frozen teacher network from checkpoint."""
        state = torch.load(path, map_location=self.device)
        # Teacher is a symbolic DQN — create with MLP encoder
        teacher_kwargs = {
            "input_channels": 1,  # unused for MLP
            "input_height": 1,
            "input_width": 1,
            "num_actions": self.dqn_config.num_actions,
            "encoder_feature_dim": self.dqn_config.encoder_feature_dim,
            "hidden_dims": list(self.dqn_config.hidden_dims),
            "dueling": self.dqn_config.dueling,
            "noisy": self.dqn_config.noisy,
            "encoder_type": "mlp",
            "input_dim": self.distill_config.symbolic_obs_dim,
        }
        self.teacher_network = create_q_network(**teacher_kwargs).to(self.device)
        self.teacher_network.load_state_dict(state["q_network"])
        self.teacher_network.eval()
        for p in self.teacher_network.parameters():
            p.requires_grad = False

    def _get_withdrawal_weight(self) -> float:
        """Get current symbolic weight for progressive withdrawal.

        Uses `withdrawal_horizon_steps` if set (absolute schedule — weight
        reaches 0 at that step, stays 0 thereafter), else falls back to
        `total_timesteps` (relative schedule, original behaviour).
        """
        horizon = self.distill_config.withdrawal_horizon_steps
        if horizon is None:
            horizon = self.total_timesteps
        if horizon is None or horizon == 0:
            return 1.0
        progress = min(1.0, self.total_steps / horizon)
        return max(0.0, 1.0 - progress)

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
        symbolic_obs: Optional[np.ndarray] = None,
    ) -> int:
        """Select action using epsilon-greedy. Uses pixel obs for action selection."""
        if not deterministic and not self.dqn_config.noisy:
            if np.random.random() < self.epsilon:
                return np.random.randint(self.dqn_config.num_actions)

        with torch.no_grad():
            obs_tensor = torch.FloatTensor(np.expand_dims(obs, 0) if obs.ndim < 4 else obs).to(
                self.device
            )

            if self.mode == "progressive_withdrawal":
                if deterministic or symbolic_obs is None:
                    # Eval: pixel only
                    q_values = self.q_network.forward_pixel_only(obs_tensor)
                else:
                    sym_tensor = torch.FloatTensor(
                        np.expand_dims(symbolic_obs, 0) if symbolic_obs.ndim == 1 else symbolic_obs
                    ).to(self.device)
                    weight = self._get_withdrawal_weight()
                    q_values = self.q_network(obs_tensor, sym_tensor, symbolic_weight=weight)
            else:
                if self.dqn_config.noisy:
                    self.q_network.reset_noise()
                q_values = self.q_network(obs_tensor)

            return int(q_values.argmax(dim=1).item())

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        symbolic_obs: Optional[np.ndarray] = None,
        symbolic_next_obs: Optional[np.ndarray] = None,
    ) -> None:
        """Store transition in dual replay buffer."""
        self.replay_buffer.push(
            obs, action, reward, next_obs, done, symbolic_obs, symbolic_next_obs
        )
        self.total_steps += 1

        if self.epsilon > self.dqn_config.epsilon_end:
            self.epsilon = max(
                self.dqn_config.epsilon_end,
                self.epsilon - self._epsilon_decay_rate,
            )

    def train_step(self) -> Optional[Dict[str, float]]:
        """Perform one training step with mode-specific loss."""
        cfg = self.dqn_config
        if self.total_steps < cfg.learning_starts:
            return None
        if self.total_steps % cfg.train_frequency != 0:
            return None
        if not self.replay_buffer.is_ready(cfg.batch_size):
            return None

        total_loss = 0.0
        total_td_error = 0.0
        extra_metrics: Dict[str, float] = {}

        for _ in range(cfg.gradient_steps):
            loss, td_error, step_metrics = self._update_network()
            total_loss += loss
            total_td_error += td_error
            for k, v in step_metrics.items():
                extra_metrics[k] = extra_metrics.get(k, 0.0) + v

        self.training_steps += 1

        if self.training_steps % cfg.target_update_frequency == 0:
            self._update_target_network()

        n = cfg.gradient_steps
        metrics = {
            "loss": total_loss / n,
            "td_error": total_td_error / n,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
        }
        for k, v in extra_metrics.items():
            metrics[k] = v / n

        if self.mode == "progressive_withdrawal":
            metrics["withdrawal_weight"] = self._get_withdrawal_weight()

        return metrics

    def _update_network(self) -> Tuple[float, float, Dict[str, float]]:
        """Perform one gradient update with mode-specific loss."""
        cfg = self.dqn_config
        dc = self.distill_config
        extra: Dict[str, float] = {}

        # Sample from dual buffer
        if self.replay_buffer._has_symbolic:
            obs, actions, rewards, next_obs, dones, sym_obs, sym_next_obs = (
                self.replay_buffer.sample_torch_dual(cfg.batch_size, self.device)
            )
        else:
            obs, actions, rewards, next_obs, dones = self.replay_buffer.sample_torch(
                cfg.batch_size, self.device
            )
            sym_obs = sym_next_obs = None

        if self.dqn_config.noisy:
            self.q_network.reset_noise()
            self.target_network.reset_noise()

        # --- Compute TD loss ---
        if self.mode == "progressive_withdrawal":
            weight = self._get_withdrawal_weight()
            q_values = self.q_network(obs, sym_obs, symbolic_weight=weight)
            current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                next_q_values = self.q_network(next_obs, sym_next_obs, symbolic_weight=weight)
                next_actions = next_q_values.argmax(dim=1, keepdim=True)
                target_next_q = self.target_network(next_obs, sym_next_obs, symbolic_weight=weight)
                next_q = target_next_q.gather(1, next_actions).squeeze(1)
                target_q = rewards + cfg.gamma * next_q * (1 - dones)
        else:
            q_values = self.q_network(obs)
            current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                if cfg.double_dqn:
                    next_q_online = self.q_network(next_obs)
                    next_actions = next_q_online.argmax(dim=1, keepdim=True)
                    target_next_q = self.target_network(next_obs)
                    next_q = target_next_q.gather(1, next_actions).squeeze(1)
                else:
                    target_next_q = self.target_network(next_obs)
                    next_q = target_next_q.max(dim=1)[0]
                target_q = rewards + cfg.gamma * next_q * (1 - dones)

        td_error = torch.abs(current_q - target_q).detach()
        td_loss = F.mse_loss(current_q, target_q)

        # --- Mode-specific additional loss ---
        mode_loss = torch.tensor(0.0, device=self.device)

        if (
            self.mode == "distill_q_values"
            and self.teacher_network is not None
            and sym_obs is not None
        ):
            tau = dc.temperature
            with torch.no_grad():
                teacher_q = self.teacher_network(sym_obs)
                teacher_probs = F.softmax(teacher_q / tau, dim=1)
            student_log_probs = F.log_softmax(q_values / tau, dim=1)
            kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (tau**2)
            mode_loss = dc.distill_weight * kl_loss
            extra["distill_loss"] = kl_loss.item()

        elif (
            self.mode == "auxiliary_prediction"
            and self.aux_head is not None
            and sym_obs is not None
        ):
            # Get CNN features (call encoder directly)
            features = self.q_network.encoder(obs)
            predicted_symbolic = self.aux_head(features)
            aux_loss = F.mse_loss(predicted_symbolic, sym_obs)
            mode_loss = dc.aux_weight * aux_loss
            extra["aux_loss"] = aux_loss.item()

        total_loss = td_loss + mode_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        if self.aux_head is not None:
            torch.nn.utils.clip_grad_norm_(self.aux_head.parameters(), 10.0)
        self.optimizer.step()

        return total_loss.item(), td_error.mean().item(), extra

    def _update_target_network(self) -> None:
        """Update target network."""
        if self.dqn_config.tau >= 1.0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        else:
            for tp, p in zip(self.target_network.parameters(), self.q_network.parameters()):
                tp.data.copy_(self.dqn_config.tau * p.data + (1 - self.dqn_config.tau) * tp.data)

    def save(self, path: str) -> None:
        """Save agent state."""
        state = {
            "dqn_config": self.dqn_config,
            "distill_config": self.distill_config,
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "total_steps": self.total_steps,
            "training_steps": self.training_steps,
        }
        if self.aux_head is not None:
            state["aux_head"] = self.aux_head.state_dict()
        torch.save(state, path)

    def load(self, path: str) -> None:
        """Load agent state."""
        state = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(state["q_network"])
        self.target_network.load_state_dict(state["target_network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.epsilon = state["epsilon"]
        self.total_steps = state["total_steps"]
        self.training_steps = state["training_steps"]
        if self.aux_head is not None and "aux_head" in state:
            self.aux_head.load_state_dict(state["aux_head"])

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "training_steps": self.training_steps,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
            "mode": self.mode,
        }

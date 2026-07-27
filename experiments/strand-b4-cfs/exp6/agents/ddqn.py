"""Double DQN agent with epsilon-greedy exploration and Huber loss."""

from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .networks.cnn_encoder import CNNEncoder
from .networks.q_network import DuelingQNetwork
from .replay import ReplayBuffer, Transition


def build_q_network(
    num_actions: int,
    input_shape=(63, 63, 3),
    feature_dim: int = 512,
    use_kernel_mask: bool = False,
    use_cbs: bool = False,
) -> DuelingQNetwork:
    encoder = CNNEncoder(
        input_channels=input_shape[2],
        input_height=input_shape[0],
        input_width=input_shape[1],
        feature_dim=feature_dim,
        use_kernel_mask=use_kernel_mask,
        use_cbs=use_cbs,
    )
    return DuelingQNetwork(encoder=encoder, num_actions=num_actions)


class DDQNAgent:
    def __init__(
        self,
        num_actions: int,
        device: torch.device,
        gamma: float = 0.99,
        lr: float = 5.0e-4,
        batch_size: int = 32,
        target_update_freq: int = 1000,
        gradient_clip: float = 10.0,
        replay_capacity: int = 50000,
        obs_shape=(63, 63, 3),
        use_kernel_mask: bool = False,
        use_cbs: bool = False,
    ):
        self.num_actions = num_actions
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.gradient_clip = gradient_clip

        self.online = build_q_network(
            num_actions,
            obs_shape,
            use_kernel_mask=use_kernel_mask,
            use_cbs=use_cbs,
        ).to(device)
        self.target = copy.deepcopy(self.online).to(device)
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.replay = ReplayBuffer(replay_capacity, obs_shape)
        self._updates = 0

    def act(self, obs: np.ndarray, epsilon: float) -> int:
        if np.random.random() < epsilon:
            return int(np.random.randint(self.num_actions))
        with torch.no_grad():
            x = torch.from_numpy(obs).unsqueeze(0).to(self.device)
            q = self.online(x)
            return int(torch.argmax(q, dim=1).item())

    def observe(self, t: Transition) -> None:
        self.replay.push(t)

    def update(self) -> Dict[str, float]:
        if len(self.replay) < self.batch_size:
            return {"loss": 0.0}

        batch = self.replay.sample(self.batch_size, self.device)
        with torch.no_grad():
            # Double DQN: online chooses, target evaluates.
            next_actions = self.online(batch["next_obs"]).argmax(dim=1, keepdim=True)
            next_q = self.target(batch["next_obs"]).gather(1, next_actions).squeeze(1)
            target = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * next_q

        q = self.online(batch["obs"]).gather(1, batch["actions"].unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.gradient_clip)
        self.optimizer.step()

        self._updates += 1
        if self._updates % self.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())
            for p in self.target.parameters():
                p.requires_grad_(False)

        return {"loss": float(loss.item())}

    def set_rf_progress(self, p: float, schedule) -> None:
        self.online.set_rf_progress(p, schedule)
        self.target.set_rf_progress(p, schedule)

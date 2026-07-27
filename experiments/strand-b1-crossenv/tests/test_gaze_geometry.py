"""Gaze-head geometry tests for the Crafter 8x8 (64-tile) grid."""

from __future__ import annotations

import math

import numpy as np

from exp3.agents.dqn_agent import DQNAgent, DQNConfig


def _make_agent(gaze_policy="learned"):
    cfg = DQNConfig(
        input_channels=3,
        input_height=64,
        input_width=64,
        num_actions=17,
        gaze_num_tiles=64,
        gaze_policy=gaze_policy,
        gaze_fixed_tile_idx=36,
        learning_starts=0,
        batch_size=8,
        buffer_size=1000,
        device="cpu",
    )
    return DQNAgent(cfg)


def _obs():
    return np.random.rand(64, 64, 3).astype(np.float32)


def test_gaze_head_is_64_way():
    agent = _make_agent()
    # The learned gaze head outputs 64-way logits.
    import torch

    with torch.no_grad():
        obs_t = torch.FloatTensor(_obs()).unsqueeze(0)
        _, gaze_logits = agent.q_network(obs_t, return_gaze=True)
    assert gaze_logits.shape[-1] == 64


def test_select_action_returns_gaze_in_range():
    agent = _make_agent()
    for _ in range(20):
        action, gaze_idx = agent.select_action(_obs())
        assert 0 <= action < 17
        assert 0 <= gaze_idx < 64


def test_fixed_center_returns_true_centre_tile():
    agent = _make_agent(gaze_policy="fixed_center")
    _, gaze_idx = agent.select_action(_obs())
    assert gaze_idx == 36  # (r=4, c=4) on the 8x8 grid; 32 was the left edge (audit F3)


def test_reinforce_update_non_nan_with_64way_gaze():
    agent = _make_agent()
    # Fill the buffer with transitions carrying valid 64-way gaze indices.
    rng = np.random.default_rng(0)
    for _ in range(64):
        o, no = _obs(), _obs()
        gaze_idx = int(rng.integers(0, 64))
        agent.store_transition(o, int(rng.integers(0, 17)), 0.1, no, False, gaze_idx=gaze_idx)

    metrics = None
    for _ in range(5):
        m = agent.train_step()
        if m is not None:
            metrics = m
    assert metrics is not None, "train_step never fired"
    assert math.isfinite(metrics["loss"]), f"loss not finite: {metrics['loss']}"
    assert math.isfinite(metrics["gaze_loss"]), f"gaze_loss not finite: {metrics['gaze_loss']}"
    assert math.isfinite(metrics["gaze_entropy"]), "gaze_entropy not finite"

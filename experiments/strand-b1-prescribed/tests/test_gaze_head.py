"""Tests for the gaze head on DuelingQNetwork."""

import torch

from exp3.agents.networks.q_network import DuelingQNetwork, create_q_network


def _make_net(gaze_num_tiles: int = 81) -> DuelingQNetwork:
    return create_q_network(
        input_channels=3,
        input_height=63,
        input_width=63,
        num_actions=17,
        encoder_feature_dim=512,
        hidden_dims=[256, 128],
        dueling=True,
        noisy=False,
        gaze_num_tiles=gaze_num_tiles,
        gaze_head_hidden=256,
    )


def test_forward_q_only_returns_q_values():
    net = _make_net()
    x = torch.randn(4, 3, 63, 63)
    q = net(x)
    assert q.shape == (4, 17)


def test_forward_with_gaze_returns_tuple():
    net = _make_net()
    x = torch.randn(4, 3, 63, 63)
    q, gaze = net(x, return_gaze=True)
    assert q.shape == (4, 17)
    assert gaze.shape == (4, 81)


def test_gradients_flow_through_both_heads():
    net = _make_net()
    x = torch.randn(2, 3, 63, 63, requires_grad=False)
    q, gaze = net(x, return_gaze=True)

    # Use asymmetric weights per action so that both streams receive
    # non-zero gradients:
    #   - summing Q uniformly cancels the advantage stream (A - A.mean()) → 0
    #   - symmetric weights summing to 0 cancel the value stream (a [B,1] scalar)
    #   - asymmetric weights exercise both.
    action_weights = torch.arange(1, q.shape[1] + 1, dtype=torch.float32)
    loss = (q * action_weights).sum() + gaze.sum()
    loss.backward()

    # Encoder + both heads should have gradients.
    encoder_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in net.encoder.parameters()
    )
    value_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in net.value_stream.parameters()
    )
    adv_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in net.advantage_stream.parameters()
    )
    gaze_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in net.gaze_head.parameters()
    )
    assert encoder_has_grad
    assert value_has_grad
    assert adv_has_grad
    assert gaze_has_grad


def test_no_gaze_head_when_num_tiles_zero():
    net = _make_net(gaze_num_tiles=0)
    assert net.gaze_head is None
    x = torch.randn(2, 3, 63, 63)
    q, gaze = net(x, return_gaze=True)
    assert q.shape == (2, 17)
    assert gaze.shape == (2, 0)  # empty


def test_param_count_scales_with_gaze_head():
    net_no_gaze = _make_net(gaze_num_tiles=0)
    net_with_gaze = _make_net(gaze_num_tiles=81)
    n1 = sum(p.numel() for p in net_no_gaze.parameters())
    n2 = sum(p.numel() for p in net_with_gaze.parameters())
    # Gaze head: 512*256 + 256 + 256*81 + 81 = 152,401 params
    expected_extra = 512 * 256 + 256 + 256 * 81 + 81
    assert n2 - n1 == expected_extra

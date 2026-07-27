"""Tests for LearnedAttentionWrapper and differentiable apply_mask_torch."""

import numpy as np
import torch

from exp4.sensory import (
    NATIVE_SIZE,
    NUM_TILES,
    apply_mask_torch,
    onehot_mask,
    uniform_mask,
)


def test_wrapper_observation_is_passthrough(attention_dummy, sample_obs):
    """Wrapper does NOT apply blur; blur is applied inside the agent."""
    attention_dummy.set_mask(uniform_mask())
    out = attention_dummy.observation(sample_obs.copy())
    np.testing.assert_array_equal(out, sample_obs)


def test_wrapper_set_mask_stores_state(attention_dummy, sample_obs):
    m = onehot_mask(40)
    attention_dummy.set_mask(m)
    np.testing.assert_array_equal(attention_dummy.get_mask(), m)
    attention_dummy.set_mask(None)
    assert attention_dummy.get_mask() is None


def test_wrapper_blur_np_nontrivial(attention_dummy, sample_obs):
    """The numpy blur utility produces different output for different masks."""
    attention_dummy.set_mask(uniform_mask())
    unif_out = attention_dummy.blur_np(sample_obs.copy())
    attention_dummy.set_mask(onehot_mask(40))
    onehot_out = attention_dummy.blur_np(sample_obs.copy())
    assert not np.allclose(unif_out, onehot_out)


def test_apply_mask_torch_shape():
    obs = torch.rand(2, 3, NATIVE_SIZE, NATIVE_SIZE)
    mask = torch.softmax(torch.randn(2, NUM_TILES), dim=1)
    out = apply_mask_torch(obs, mask, sigma_max=4.0, pyramid_levels=5)
    assert out.shape == obs.shape


def test_apply_mask_torch_onehot_sharpens_one_tile():
    """A one-hot mask on tile 40 should leave tile 40 closest to the raw obs."""
    torch.manual_seed(0)
    obs = torch.rand(1, 3, NATIVE_SIZE, NATIVE_SIZE)
    m = torch.zeros(1, NUM_TILES)
    m[0, 40] = 1.0
    out = apply_mask_torch(obs, m, sigma_max=4.0, pyramid_levels=5)

    # Center tile pixels (tile 40 -> rows/cols 28..35).
    center = (slice(None), slice(None), slice(28, 35), slice(28, 35))
    corner = (slice(None), slice(None), slice(0, 7), slice(0, 7))
    diff_center = (out[center] - obs[center]).abs().mean().item()
    diff_corner = (out[corner] - obs[corner]).abs().mean().item()
    # Center should be much closer to raw than corner.
    assert diff_center < diff_corner
    assert diff_center < 1e-4  # effectively identity at the attended tile


def test_apply_mask_torch_uniform_yields_max_blur():
    """Uniform mask (1/81 per tile) should yield ~max blur everywhere (sanity floor)."""
    obs = torch.rand(1, 3, NATIVE_SIZE, NATIVE_SIZE)
    m = torch.full((1, NUM_TILES), 1.0 / NUM_TILES)
    out_unif = apply_mask_torch(obs, m, sigma_max=4.0, pyramid_levels=5)

    # Compare to manually applying the max-blur pyramid level.

    from exp4.sensory.attention_wrapper import _get_pyramid

    pyr = _get_pyramid(4.0, 5, torch.device("cpu"), torch.float32)
    max_blur = pyr.blur(obs, 4)  # level L-1
    # Uniform mask -> each tile has scaled ~0.012, level ~= (1-0.012)*4 ≈ 3.95.
    # Output should be close to level 3.95 which is ~max_blur.
    diff_from_obs = (out_unif - obs).abs().mean().item()
    diff_from_max = (out_unif - max_blur).abs().mean().item()
    # Much closer to max-blur than to raw.
    assert diff_from_max < diff_from_obs


def test_apply_mask_torch_gradient_flows_to_mask():
    """TD-style scalar loss on output should have non-zero gradient wrt mask."""
    obs = torch.rand(2, 3, NATIVE_SIZE, NATIVE_SIZE)
    logits = torch.randn(2, NUM_TILES, requires_grad=True)
    mask = torch.softmax(logits, dim=1)
    out = apply_mask_torch(obs, mask, sigma_max=4.0, pyramid_levels=5)
    # Arbitrary scalar loss.
    loss = out.mean() + (out**2).mean()
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0, "mask received no gradient"


def test_apply_mask_torch_gradient_flows_to_obs():
    obs = torch.rand(1, 3, NATIVE_SIZE, NATIVE_SIZE, requires_grad=True)
    mask = torch.softmax(torch.randn(1, NUM_TILES), dim=1)
    out = apply_mask_torch(obs, mask, sigma_max=4.0, pyramid_levels=5)
    out.sum().backward()
    assert obs.grad is not None
    assert torch.isfinite(obs.grad).all()


def test_mask_entropy_gradient_sign():
    """Adding +beta*H to the loss pushes the mask toward peakedness under gradient descent.

    At slightly non-uniform logits, the gradient wrt the largest logit should be negative
    so gradient descent (logit -= lr*grad) increases it further, accentuating the peak.
    """
    beta = 1.0
    logits = torch.zeros(1, NUM_TILES, requires_grad=True)
    with torch.no_grad():
        logits[0, 0] += 1e-2  # tiny perturbation to break uniform symmetry
    mask = torch.softmax(logits, dim=1)
    ent = -(mask * torch.log(mask.clamp_min(1e-12))).sum(dim=1).mean()
    loss = beta * ent  # minimize entropy -> peakedness
    loss.backward()
    # For the largest logit, gradient should be negative so descent grows it.
    assert (
        logits.grad[0, 0].item() < 0
    ), f"entropy penalty should push largest logit up, got grad={logits.grad[0, 0].item()}"
    # For a non-largest logit, gradient should be positive (logit gets smaller).
    assert (
        logits.grad[0, 1].item() > 0
    ), f"entropy penalty should push non-largest logit down, got grad={logits.grad[0, 1].item()}"

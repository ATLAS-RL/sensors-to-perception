import torch

from exp6.agents.networks.cnn_encoder import CNNEncoder, _build_kernel_mask


def test_kernel_mask_shape():
    m = _build_kernel_mask(8, 1.5)
    assert m.shape == (1, 1, 8, 8)
    assert m.dtype == torch.float32


def test_kernel_mask_radius_monotone():
    small = _build_kernel_mask(8, 1.5).sum().item()
    medium = _build_kernel_mask(8, 2.5).sum().item()
    large = _build_kernel_mask(8, 4.0).sum().item()
    assert small < medium < large


def test_kernel_mask_centre_included_at_small_radius():
    m = _build_kernel_mask(8, 1.5)[0, 0]
    # The four cells closest to the centre (3, 3), (3, 4), (4, 3), (4, 4) should be active.
    assert m[3, 3] >= 0.5
    assert m[4, 4] >= 0.5
    # A far corner should be zero or near zero.
    assert m[0, 0] < 0.01
    assert m[7, 7] < 0.01


def test_kernel_mask_full_at_large_radius():
    m = _build_kernel_mask(8, 10.0)[0, 0]
    assert torch.all(m >= 0.99)


def test_encoder_forward_shape_with_and_without_mask():
    enc = CNNEncoder(
        input_channels=3,
        input_height=63,
        input_width=63,
        feature_dim=256,
        use_kernel_mask=True,
    )
    x = torch.rand(2, 63, 63, 3)
    enc.set_kernel_mask_radius(1.5)
    feat_small = enc(x)
    enc.set_kernel_mask_radius(4.0)
    feat_large = enc(x)
    assert feat_small.shape == (2, 256)
    assert feat_large.shape == (2, 256)
    # Different masks should yield different features.
    assert not torch.allclose(feat_small, feat_large)


def test_encoder_identity_mode_unaffected_by_radius_calls():
    enc = CNNEncoder(
        input_channels=3,
        input_height=63,
        input_width=63,
        feature_dim=256,
        use_kernel_mask=False,
    )
    x = torch.rand(2, 63, 63, 3)
    enc.set_kernel_mask_radius(1.5)  # should be a no-op
    feat_a = enc(x)
    enc.set_kernel_mask_radius(4.0)  # should be a no-op
    feat_b = enc(x)
    assert torch.allclose(feat_a, feat_b)


def test_cbs_smoothing_reduces_feature_variance():
    enc = CNNEncoder(
        input_channels=3,
        input_height=63,
        input_width=63,
        feature_dim=256,
        use_cbs=True,
    )
    x = torch.rand(4, 63, 63, 3)
    enc.set_cbs_sigma(0.0)
    feat_no_smooth = enc(x)
    enc.set_cbs_sigma(2.0)
    feat_smooth = enc(x)
    # Heavy smoothing should shrink the spread of features.
    assert feat_smooth.std().item() < feat_no_smooth.std().item()

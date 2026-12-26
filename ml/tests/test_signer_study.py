"""Check the optional pooled representation without real recordings."""

import torch

from ml.model import BiGRU, pooled_features
from ml.signer_study import activity


def test_arm_order_independent_but_responsive_to_motion() -> None:
    x = torch.randn(2, 32, 149)
    swapped = x.clone()
    for start, width in [(0, 64), (137, 3), (143, 3)]:
        swapped[..., start : start + width] = x[..., start + width : start + 2 * width]
        swapped[..., start + width : start + 2 * width] = x[..., start : start + width]
    features = pooled_features(x)
    assert features.shape == (2, 32, BiGRU(20, pooled=True).gru.input_size)
    assert torch.equal(features, pooled_features(swapped))
    swapped[:, 4, 1] += 1
    assert not torch.equal(features, pooled_features(swapped))
    assert torch.equal(features.flip(1), pooled_features(x.flip(1)))


def test_activity_uses_y_coordinates_and_flags_separately() -> None:
    x = torch.zeros(1, 32, 149)
    x[:, :8, 63] = 1
    x[:, :, 127] = 1
    x[:, :16, 144] = -1
    x[:, :, 147] = 1
    assert activity(x) == dict(left=0.25, right=1, raised_left=0.5, raised_right=0)

"""Unit checks for the causal anchored displacement pose readout."""
import pytest
import torch
from torch import nn

from semg_fm.pose_transfer.model import PoseDecoder


@pytest.mark.parametrize("steps", [1, 3, 14])
def test_anchored_delta_matches_transport_from_available_anchors(steps):
    torch.manual_seed(28)
    head = PoseDecoder(6, 3, 8, "parameter_dtype", pose_readout="anchored_delta")
    z = torch.randn(2, steps, 6)
    nn.init.normal_(head.delta.weight)
    nn.init.normal_(head.delta.bias)
    with torch.no_grad():
        hidden, _ = head.gru(z)
        angles, displacements = head.angle(hidden), head.delta(hidden)
        predictions, valid = head(z, steps * 4, 4)
    expected = []
    for t in range(steps):
        estimates = [angles[:, j] + displacements[:, j+1:t+1].sum(1)
                     for j in range(max(0, t-7), t+1)]
        expected.append(torch.stack(estimates).mean(0))
    expected = torch.stack(expected, dim=1)
    torch.testing.assert_close(predictions[:, 3::4], expected)
    assert valid.tolist() == ([False] * 3 + [True] * (steps * 4 - 3))
    torch.testing.assert_close(predictions[:, valid], expected.repeat_interleave(4, 1)[:, :valid.sum()])


def test_anchored_delta_gradient_capacity_and_prefix_causality():
    torch.manual_seed(12)
    direct = PoseDecoder(6, 3, 8)
    shared_rng_state = torch.get_rng_state()
    torch.manual_seed(12)
    head = PoseDecoder(6, 3, 8, pose_readout="anchored_delta")
    torch.testing.assert_close(torch.get_rng_state(), shared_rng_state)
    assert set(direct.state_dict()) == {"angle.bias", "angle.weight",
                                       "gru.weight_ih_l0", "gru.weight_hh_l0",
                                       "gru.bias_ih_l0", "gru.bias_hh_l0"}
    for key, tensor in direct.state_dict().items():
        torch.testing.assert_close(head.state_dict()[key], tensor, atol=0, rtol=0)
    assert sum(p.numel() for p in head.parameters()) - sum(p.numel() for p in direct.parameters()) == 27
    assert head.delta.weight.count_nonzero().item() == head.delta.bias.count_nonzero().item() == 0
    z = torch.randn(2, 15, 6, requires_grad=True)
    y, valid = head(z, 60, 4)
    modified = z.detach().clone()
    modified[:, 5:] += 10
    other, _ = head(modified, 60, 4)
    torch.testing.assert_close(y[:, :23], other[:, :23])
    y[:, valid].square().mean().backward()
    for p in (head.angle.weight, head.delta.weight, head.gru.weight_ih_l0, z):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_explicit_direct_can_load_legacy_decoder():
    torch.manual_seed(12)
    legacy = PoseDecoder(6, 3, 8)
    explicit = PoseDecoder(6, 3, 8, pose_readout="direct")
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    z = torch.randn(2, 5, 6)
    torch.testing.assert_close(explicit(z, 20, 4)[0], legacy(z, 20, 4)[0], rtol=0, atol=0)
    with pytest.raises(ValueError, match="pose_readout"):
        PoseDecoder(6, 3, 8, pose_readout="unknown")


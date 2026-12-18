"""Spatial and temporal ablations on 16 electrodes and 20 ms patches."""
import pytest
import torch

from semg_fm.pose_transfer.spacetime import CausalMultiScale, RingAttention


@pytest.mark.parametrize("width,heads", [(1, 1), (2, 2), (3, 1), (6, 2), (16, 4)])
def test_ring_equivariance_with_learned_asymmetric_offsets(width, heads):
    ring = RingAttention(width)
    x = torch.randn(2, 3, 16, width)
    assert ring.relative_bias.shape == (heads, 16)
    with torch.no_grad():
        ring.relative_bias.normal_()
        y = ring(x)
        assert y.shape == x.shape
        assert not torch.allclose(y, x)
        torch.testing.assert_close(ring(x.roll(7, 2)), y.roll(7, 2))
        torch.testing.assert_close(ring(x[:, 1:2]), y[:, 1:2])


def test_ring_impulse_wraps_and_can_distinguish_clockwise_from_counterclockwise():
    # With a single head the output norm follows the attention weight at
    # every zero-valued query, regardless of the learned value projection.
    ring = RingAttention(3)
    x = torch.zeros(1, 1, 16, 3)
    x[0, 0, 0, 0] = 1
    with torch.no_grad():
        response = ring(x)[0, 0].norm(dim=-1)
        torch.testing.assert_close(response[15], response[1])
        assert response[1] > response[8] > 0
        ring.relative_bias[:, 1] += 5  # key 0 lies one step ahead of query 15.
        response = ring(x)[0, 0].norm(dim=-1)
        assert response[15] > response[1]


@pytest.mark.parametrize("branch,width", enumerate((3, 10, 25)))
def test_each_temporal_scale_reads_exactly_its_contiguous_causal_window(branch, width):
    temporal = CausalMultiScale(8)
    with torch.no_grad():
        temporal.gate.weight.zero_()
        temporal.gate.bias.fill_(-1000)
        temporal.gate.bias[branch] = 0
    x = torch.randn(1, 40, 8, requires_grad=True)
    grad, = torch.autograd.grad(temporal(x)[0, 30].sum(), x)
    assert grad[0].ne(0).any(-1).nonzero().flatten().tolist() == list(range(31 - width, 31))


def test_temporal_prefix_matches_one_token_and_short_windows():
    temporal = CausalMultiScale(16)
    x = torch.randn(2, 34, 16)
    y = temporal(x)
    assert y.shape == x.shape
    for n in (1, 7, 24):
        torch.testing.assert_close(temporal(x[:, :n]), y[:, :n])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 required"))])
def test_spacetime_autocast_backward_reaches_all_parameters(device):
    ring = RingAttention(16).to(device)
    temporal = CausalMultiScale(16).to(device)
    x = torch.randn(2, 32, 16, 16, device=device, requires_grad=True)
    with torch.autocast(device, dtype=torch.bfloat16):
        y = temporal(ring(x).mean(2))
        loss = y.float().square().mean()
    loss.backward()
    for tensor in (x, *ring.parameters(), *temporal.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0
    assert all(part.abs().sum() > 0 for part in ring.qkv.weight.grad.chunk(3))


def test_spacetime_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="channel_dim"):
        RingAttention(0)
    with pytest.raises(ValueError, match="d_model"):
        CausalMultiScale(False)
    with pytest.raises(ValueError, match="16"):
        RingAttention(4)(torch.zeros(1, 5, 15, 4))
    with pytest.raises(ValueError, match="d_model"):
        CausalMultiScale(4)(torch.zeros(1, 5, 2))

"""Multi-horizon EMG prediction uses visible history and clean future targets."""
import pytest
import torch

from semg_fm.pose_transfer.model import TransferEncoder
from semg_fm.pose_transfer.motion_ssl import MotionForecast, normalize_horizons


@pytest.mark.parametrize("masked", [True, False])
def test_per_window_loss_matches_explicit_anchor_calculation(masked):
    forecast = MotionForecast(4, [1, 5])
    rng = torch.Generator().manual_seed(12)
    z = torch.randn(2, 13, 4, generator=rng, requires_grad=True)
    x = torch.randn(2, 13 * 40, 16, generator=rng, requires_grad=True)
    mask = torch.zeros(2, 13, 16, dtype=torch.bool)
    if masked:
        mask[0, 1, 3:11] = True
        mask[0, 5, :8] = True
        mask[1, 2::3] = True  # Only short-horizon anchors survive.
    actual = forecast(z, x, mask if masked else None, 40)

    with torch.no_grad():
        envelopes = torch.stack([part.square().mean(1).sqrt().log1p()
                                 for part in x.split(40, dim=1)], dim=1)
        expected = torch.zeros(2)
        for window in range(2):
            for h, head in zip((1, 5), forecast.heads):
                errors = []
                for t in range(h - 1, 13 - h):
                    past = slice(t + 1 - h, t + 1)
                    future = slice(t + 1, t + 1 + h)
                    visible = ~mask[window, past].any(0)
                    change = envelopes[window, future].mean(0) - envelopes[window, past].mean(0)
                    diff = (head(z[window, t]) - change).abs()[visible]
                    errors.append(torch.where(diff < 1, .5 * diff.square(), diff - .5))
                errors = torch.cat(errors)
                if errors.numel():
                    expected[window] += errors.mean() / 2
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert x.grad is None  # Clean waveform enters only the detached targets.
    assert z.grad.abs().sum() > 0
    assert all(head.weight.grad.abs().sum() > 0 for head in forecast.heads)


def test_normalized_horizons_accept_hydra_lists_and_reject_ambiguous_configs():
    from omegaconf import OmegaConf

    assert normalize_horizons(OmegaConf.create([5, 1])) == (1, 5)
    assert MotionForecast(8, (5, 1)).horizons == (1, 5)
    for bad in (None, [], 1, "15", {1, 5}, [0], [-1], [True], [1.0], [1, 1]):
        with pytest.raises(ValueError, match="horizons"):
            MotionForecast(8, bad)
    with pytest.raises(ValueError, match="d_model"):
        MotionForecast(0, [1])


def test_rejects_mismatched_patch_clocks_and_masks():
    forecast = MotionForecast(4, [5])
    x = torch.zeros(2, 400, 16)
    z = torch.zeros(2, 10, 4)
    mask = torch.zeros(2, 10, 16, dtype=torch.bool)
    with pytest.raises(ValueError, match="horizon"):
        forecast(z[:, :9], x[:, :360], mask[:, :9], 40)
    for bad_x in (x[:1], x[:, :-1], x[:, :, :8]):
        with pytest.raises(ValueError, match="EMG"):
            forecast(z, bad_x, mask, 40)
    for bad_mask in (mask.float(), mask[:1], mask[:, ::5]):
        with pytest.raises(ValueError, match="mask"):
            forecast(z, x, bad_mask, 40)
    with pytest.raises(ValueError, match="patch_samples"):
        forecast(z, x, mask, 0)
    with pytest.raises(ValueError, match="tokens"):
        forecast(z[..., :3], x, mask, 40)


def test_only_complete_past_is_eligible_even_when_future_is_fully_masked():
    forecast = MotionForecast(1, [5])
    head = forecast.heads[0]
    with torch.no_grad():
        head.weight.fill_(1.)
        head.bias.zero_()
    x = torch.zeros(1, 400, 16)
    x[:, 200:] = 1.
    z = torch.zeros(1, 10, 1, requires_grad=True)
    mask = torch.ones(1, 10, 16, dtype=torch.bool)
    mask[:, :5, 9] = False
    mask[:, 1:5, 12] = False  # Visible now, missing one past token.
    forecast(z, x, mask, 40).sum().backward()
    expected = torch.zeros_like(head.bias)
    expected[9] = -torch.log(torch.tensor(2.))
    torch.testing.assert_close(head.bias.grad, expected)
    expected_z = torch.zeros_like(z)
    expected_z[:, 4] = expected[9]
    torch.testing.assert_close(z.grad, expected_z)


@pytest.mark.parametrize("frontend", ["waveform", "spectral"])
def test_future_perturbation_changes_target_but_not_current_forecast(frontend):
    encoder = TransferEncoder(input_frontend=frontend, channel_dim=4, d_model=16,
                              heads=2, depth=1, dropout=0.).eval()
    forecast = MotionForecast(16, [5])
    # Exactly one anchor at token 4. Future tokens are visible to the encoder.
    x = torch.zeros(1, 400, 16)
    altered = x.clone()
    altered[:, 200:] = 1000.
    mask = torch.zeros(1, 10, 16, dtype=torch.bool)
    mask[:, 1, 0] = True
    predictions = []
    handle = forecast.heads[0].register_forward_hook(
        lambda module, inputs, output: predictions.append(output.detach()))
    with torch.no_grad():
        z = encoder(x, mask)
        changed = encoder(altered, mask)
        before = forecast(z, x, mask, 40)
        after = forecast(changed, altered, mask, 40)
    handle.remove()
    assert not torch.allclose(z[:, 5:], changed[:, 5:])
    torch.testing.assert_close(predictions[0], predictions[1])
    assert after.item() > before.item()


def test_fully_masked_rank_has_finite_zero_gradients_under_autocast():
    forecast = MotionForecast(4, [1, 5])
    z = torch.randn(2, 10, 4, requires_grad=True)
    x = torch.zeros(2, 400, 16)
    mask = torch.ones(2, 10, 16, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = forecast(z, x, mask, 40)
    torch.testing.assert_close(loss, torch.zeros(2))
    loss.sum().backward()
    for tensor in (z, *forecast.parameters()):
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))

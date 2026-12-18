"""Compatibility, causality and trainability of the optional encoder paths."""
from itertools import product

import pytest
import torch

from semg_fm.pose_transfer.model import TransferEncoder


OPTIONS = dict(spectral_fusion=True, ring_attention=True, multiscale=True)


def encoder(**options):
    return TransferEncoder(channel_dim=4, d_model=16, heads=2, depth=1, dropout=0., **options)


@pytest.mark.parametrize("legacy", [{}, {"input_frontend": "spectral"}, {"ring_mixing": True}])
def test_disabled_options_replay_legacy_checkpoint(legacy):
    torch.manual_seed(10)
    original = encoder(**legacy).eval()
    state = original.state_dict()
    prefixes = {"channel_id", "mask_token", "patch", "readout", "temporal", "norm"}
    if legacy.get("ring_mixing"):
        prefixes.add("ring")
    assert {key.split(".")[0] for key in state} == prefixes
    torch.manual_seed(10)
    replay = encoder(**legacy, **dict.fromkeys(OPTIONS, False)).eval()
    torch.testing.assert_close(replay.state_dict(), state, atol=0, rtol=0)
    replay.load_state_dict(state, strict=True)
    x = torch.randn(1, 400, 16)
    torch.testing.assert_close(original(x), replay(x), atol=0, rtol=0)


@pytest.mark.parametrize("switches", list(product([False, True], repeat=3)))
def test_ablation_keeps_shared_weights_and_subsequent_rng(switches):
    torch.manual_seed(13)
    baseline = encoder()
    rng = torch.get_rng_state()
    torch.manual_seed(13)
    model = encoder(**dict(zip(OPTIONS, switches)))
    assert torch.equal(torch.get_rng_state(), rng)
    state = model.state_dict()
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(state[key], value, atol=0, rtol=0)
    torch.manual_seed(13)
    full = encoder(**OPTIONS)
    for name, enabled in zip(OPTIONS, switches):
        branch = getattr(model, name)
        if enabled:
            torch.testing.assert_close(branch.state_dict(), getattr(full, name).state_dict(), atol=0, rtol=0)
        else:
            assert branch is None
    x = torch.randn(1, 200, 16)
    assert model(x).shape == (1, 5, 16)
    if any(switches):
        assert not torch.allclose(model(x), baseline(x))


@torch.no_grad()
def test_spectral_fusion_preserves_waveform_and_adds_gated_spectral_features():
    torch.manual_seed(21)
    raw = encoder().eval()
    torch.manual_seed(21)
    model = encoder(spectral_fusion=True).eval()
    fusion = model.spectral_fusion
    assert fusion.frontend.kind == "spectral"
    assert not torch.equal(fusion.projection.weight, model.patch.weight)
    x = torch.randn(2, 400, 16)
    expected = raw(x)
    assert not torch.allclose(model(x), expected)
    fusion.gate.weight.zero_()
    fusion.gate.bias.fill_(-100.)
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    fusion.gate.bias.zero_()
    inputs = []
    hook = model.readout.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    model(x)
    hook.remove()
    waveform = (x.sign() * x.abs().log1p()).unfold(1, 40, 40)
    features = model.patch(waveform) + .5 * fusion.projection(fusion.frontend(x))
    torch.testing.assert_close(inputs[0], (features + model.channel_id).flatten(-2))


@torch.no_grad()
def test_hybrid_hides_raw_samples_from_neighbours_and_later_frames():
    model = encoder(**OPTIONS).eval()
    x = torch.randn(2, 600, 16)
    mask = torch.zeros(2, 15, 16, dtype=torch.bool)
    mask[0, 3:5, [15, 0]] = True
    mask[1, 4:7] = True
    altered = x.masked_fill(mask.repeat_interleave(40, dim=1), 1000.)
    torch.testing.assert_close(model(x, mask), model(altered, mask), rtol=0, atol=0)
    original, changed = model(x), model(altered)
    torch.testing.assert_close(original[:, :3], changed[:, :3], rtol=0, atol=0)
    assert not torch.allclose(original[:, 4:], changed[:, 4:])


def test_hybrid_backpropagates_to_all_branches_under_autocast():
    torch.manual_seed(22)
    model = encoder(**OPTIONS)
    mask = torch.rand(2, 15, 16) < .4
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(torch.randn(2, 600, 16), mask)
        loss = output[..., 0].square().mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for branch in (model.patch, model.spectral_fusion.projection, model.spectral_fusion.gate,
                   model.ring_attention, model.multiscale):
        assert any(param.grad.abs().sum() > 0 for param in branch.parameters())


@pytest.mark.parametrize("name", OPTIONS)
def test_switches_require_booleans(name):
    with pytest.raises(ValueError, match=name):
        encoder(**{name: "false"})


def test_invalid_frontend_clock_and_ring_combinations():
    with pytest.raises(ValueError, match="waveform"):
        encoder(spectral_fusion=True, input_frontend="spectral")
    with pytest.raises(ValueError, match="40"):
        encoder(spectral_fusion=True, patch_samples=20)
    with pytest.raises(ValueError, match="ring_mixing"):
        encoder(ring_attention=True, ring_mixing=True)

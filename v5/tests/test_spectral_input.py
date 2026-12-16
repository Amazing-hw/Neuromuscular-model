"""The frequency path must protect samples, not just hide the projected token."""
import pytest
import torch

from semg_fm.pose_transfer.model import TransferEncoder


def encoder(kind):
    return TransferEncoder(input_frontend=kind, channel_dim=4, d_model=16, heads=2, depth=1, dropout=0.)


@pytest.mark.parametrize("kind,width", [("logspec", 40), ("triband", 16), ("mpf_local", 24),
                                         ("mpf_log", 24), ("spectral", 40)])
def test_interval_has_no_future_and_masked_values_never_reappear(kind, width):
    model = encoder(kind).eval()
    assert model.patch.in_features == width
    x = torch.randn(2, 600, 16)
    mask = torch.zeros(2, 15, 16, dtype=torch.bool)
    mask[:, 3:5, [0, 15]] = True
    corrupted = x.clone()
    corrupted[:, 120:200, [0, 15]] += 1000
    with torch.no_grad():
        baseline = model(x)
        assert baseline.shape == (2, 15, 16)
        assert torch.isfinite(model(torch.zeros_like(x))).all()
        torch.testing.assert_close(model(x, mask), model(corrupted, mask), atol=0, rtol=0)
        torch.testing.assert_close(baseline[:, :3], model(corrupted)[:, :3], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(baseline[:, 4:], model(corrupted)[:, 4:])


@pytest.mark.parametrize("kind", ["spectral", "logspec", "mpf_local", "triband"])
def test_frequency_path_backward_under_autocast(kind):
    model = encoder(kind)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z = model(torch.randn(1, 600, 16))
        loss = z[:, :, 0].square().mean()
    loss.backward()
    assert torch.isfinite(model.patch.weight.grad).all() and model.patch.weight.grad.abs().sum() > 0


def test_primary_pair_has_equal_capacity_and_initialization():
    torch.manual_seed(3)
    raw = encoder("waveform")
    torch.manual_seed(3)
    spectral = encoder("spectral")
    assert raw.state_dict().keys() == spectral.state_dict().keys()
    for name, value in raw.state_dict().items():
        torch.testing.assert_close(value, spectral.state_dict()[name], atol=0, rtol=0)


def test_band_and_wide_power_localization_and_rolling_time_base():
    from semg_fm.pose_transfer.spectral_input import SpectralInput
    t = torch.arange(400) / 2000
    x = torch.sin(2 * torch.pi * t[:, None] * torch.tensor([80., 210., 350., 850.]))
    x = x.repeat(1, 4).unsqueeze(0)
    tri = SpectralInput("triband")(x)
    assert tri.shape == (1, 10, 16, 16)
    assert tri[0, -1, :3, 12:15].argmax(-1).tolist() == [0, 1, 2]
    assert tri[0, -1, 3, 12:15].max() < .001
    torch.testing.assert_close(tri[0, -1, :, -1], x[0, -40:].square().mean(0).sqrt().log1p())
    wide = SpectralInput("logspec")(x)
    assert 33 <= wide[0, -1, 3].argmax().item() <= 34
    # Each segment is left-padded independently, including the very first token.
    torch.testing.assert_close(tri[:, :1], SpectralInput("triband")(x[:, :40]))


def test_invalid_frontend_and_clock():
    with pytest.raises(ValueError, match="frontend"):
        encoder("mel")
    with pytest.raises(ValueError, match="40"):
        TransferEncoder(patch_samples=20, input_frontend="spectral")


def test_explicit_bf16_conversion_keeps_frequency_math_in_fp32():
    model = encoder("spectral").to(torch.bfloat16).eval()
    x = torch.randn(2, 600, 16).to(torch.bfloat16)
    assert model.frontend(x).dtype == torch.float32
    assert torch.isfinite(model(x)).all()


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="CUDA BF16 device required")
def test_cuda_bf16_spectral_pretrain_and_pose():
    from semg_fm.pose_transfer.module import TransferModule
    config = dict(input_frontend="spectral", patch_samples=40, channel_dim=16,
                  d_model=256, heads=8, depth=4)
    ssl = TransferModule(config, mode="ssl", spectral_target="wide100", mask_policy="mixed").cuda()
    pose = TransferModule(config, mode="pose", recurrent_precision="parameter_dtype").cuda()
    pose.encoder.load_state_dict(ssl.encoder.state_dict())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        batch = {"emg": torch.randn(2, 2000, 16, device="cuda"), "weight": torch.ones(2, device="cuda")}
        loss = ssl.training_step(batch, 0)
        prediction, available = pose(torch.randn(2, 10000, 16, device="cuda"))
        loss = loss + prediction[:, available].float().square().mean()
    loss.backward()
    assert torch.isfinite(loss) and int(available.sum()) == 9961
    for model in (ssl, pose):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

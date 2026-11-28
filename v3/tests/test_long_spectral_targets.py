"""Physical target bands, causal support, and subject-weighted selection."""
from types import SimpleNamespace

import pytest
import torch

from semg_fm.pose_transfer import model
from semg_fm.pose_transfer.module import TransferModule


def tiny(spectral_target, mode='ssl', **kwargs):
    config = dict(patch_samples=40, channel_dim=4, d_model=8, heads=2, depth=1, dropout=0.)
    return TransferModule(config, mode=mode, spectral_target=spectral_target, mask_policy='mixed', **kwargs)


def test_physical_frequency_edges_and_wide_control():
    t = torch.arange(200) / 2000
    tones = torch.tensor([100., 150., 300., 450., 500.])
    waves = torch.sin(2 * torch.pi * t[:, None] * tones)
    x = torch.zeros(1, 200, 16)
    x[0, :, :5] = waves
    band = model.long_signal_targets(x, 'band100', 8)
    assert band.shape == (1, 1, 16, 4)
    assert band[0, 0, :4, :3].argmax(-1).tolist() == [0, 1, 2, 2]
    assert band[0, 0, 4, :3].max() < 1e-7
    wide = model.long_signal_targets(x, 'wide100', 8)
    torch.testing.assert_close(wide, model.signal_targets(x, 200, 8))
    torch.testing.assert_close(wide[..., -1], band[..., -1])


@pytest.mark.parametrize('kind', ['wide100', 'band100'])
def test_whole_target_support_hidden_and_tail_excluded(kind):
    m = tiny(kind, forecast_weight=.25)
    m.log = lambda *args, **kwargs: None
    captured = {}
    def capture_inputs(module, args):
        captured['input'], captured['mask'] = args
    def capture_readout(module, args):
        captured['readout'] = args[0]
    m.encoder.register_forward_pre_hook(capture_inputs)
    m.reconstruction.register_forward_pre_hook(capture_readout)
    torch.manual_seed(17)
    x = torch.randn(2, 2080, 16)
    loss = m.training_step({'emg': x, 'weight': torch.ones(2)}, 0)
    loss.backward()
    assert loss.isfinite() and m.forecast.weight.grad.abs().sum() > 0
    assert captured['input'].shape[1] == 2000
    assert captured['readout'].shape[1] == 10
    mask = captured['mask'].reshape(2, 10, 5, 16)
    assert torch.equal(mask, mask[:, :, :1].expand_as(mask))
    assert not mask[:, 0].any() and mask.float().mean() == .5
    masked_samples = captured['mask'].repeat_interleave(40, 1)
    ref = m.encoder(x[:, :2000], captured['mask'])[:, 4::5]
    changed = m.encoder(x[:, :2000] + masked_samples * 100, captured['mask'])[:, 4::5]
    torch.testing.assert_close(ref, captured['readout'])
    torch.testing.assert_close(changed, ref)


def test_new_target_requires_standard_patch_and_enough_groups():
    with pytest.raises(ValueError, match='40'):
        TransferModule(dict(patch_samples=20), mode='ssl', spectral_target='band100')
    with pytest.raises(ValueError, match='three|3'):
        tiny('band100').training_step({'emg': torch.zeros(1, 560, 16)}, 0)


def test_layout_checks_forecast_after_tail_cut_and_preserves_legacy_patch_size():
    assert model.spectral_target_layout('patch', 16, 320) == (20, 1)
    assert model.spectral_target_layout('band100', 40, 719) == (3, 5)
    with pytest.raises(ValueError, match='forecast'):
        model.spectral_target_layout('wide100', 40, 719, forecast_horizon=8)


def test_full_pass_padding_cannot_change_band_loss_or_gradient():
    m = tiny('band100', forecast_weight=.25, run_contract={'ssl_sampling': 'full_pass'})
    m.epoch_real_windows = torch.tensor(0)
    m.log = lambda *args, **kwargs: None
    x = torch.randn(2, 1000, 16)
    batch = {'emg': x, 'weight': torch.tensor([1., 0.])}
    torch.manual_seed(123)
    initial_loss = m.training_step(batch, 0)
    initial_grad, = torch.autograd.grad(initial_loss, m.reconstruction.weight)
    x[1] += 5000
    torch.manual_seed(123)
    changed_loss = m.training_step(batch, 0)
    changed_grad, = torch.autograd.grad(changed_loss, m.reconstruction.weight)
    torch.testing.assert_close(changed_loss, initial_loss)
    torch.testing.assert_close(changed_grad, initial_grad)
    assert int(m.epoch_real_windows) == 2


@pytest.mark.parametrize('sampling', ['full_pass', 'fixed_steps'])
@pytest.mark.parametrize('bins', [5, 8])
def test_band100_matches_wide100_rms_and_total_spectral_loss_weights(sampling, bins):
    # A fixed head over a zero signal gives a known RMS loss and spectral loss.
    model = tiny('band100', spectral_bins=bins, run_contract={'ssl_sampling': sampling})
    model.log = lambda *args, **kwargs: None
    model.epoch_real_windows = torch.tensor(0)
    with torch.no_grad():
        model.reconstruction.weight.zero_()
        model.reconstruction.bias.view(16, 4).copy_(torch.tensor([1., 1., 1., 2.]))
    batch = {'emg': torch.zeros(2, 1000, 16), 'weight': torch.tensor([1., 0.])}
    batch['emg'][1] = 25  # excluded duplicate in the distributed tail
    loss = model.training_step(batch, 0)
    assert float(loss.detach()) == pytest.approx((.5 * bins + 1.5) / (bins + 1))
    (gradient,) = torch.autograd.grad(loss, model.reconstruction.bias)
    assert float(gradient.view(16, 4)[:, -1].sum()) == pytest.approx(1 / (bins + 1))


@pytest.mark.parametrize('split_across_ranks', [False, True])
def test_validation_subject_macro_groups_valid_elements_before_averaging(split_across_ranks, monkeypatch):
    from semg_fm.pose_transfer import module

    m = tiny('patch', mode='pose')
    m.trainer = SimpleNamespace(world_size=2 if split_across_ranks else 1, sanity_checking=False)
    seen = {}
    m.log = lambda k, v, **kwargs: seen.update({k: v})
    m.forward = lambda x: (torch.zeros(x.shape[0], 1, 20), torch.ones(1, dtype=torch.bool))
    m.on_validation_epoch_start()
    # User a has two valid rows, b has one; the duplicate distributed tail is zero weight.
    errs = torch.deg2rad(torch.tensor([2., 4., 9., 100.]))
    batch = dict(emg=torch.empty(4, 40, 16), target=errs[:, None, None].expand(-1, 1, 20),
                 weight=torch.tensor([1., 1., 1., 0.]), target_mask=torch.ones(4, 1, dtype=torch.bool),
                 metadata=[dict(subject_id=s, side='left') for s in ('a', 'a', 'b', 'b')])
    m.validation_step(batch, 0)
    if split_across_ranks:
        # The second rank contains user a again and a previously unseen user c.
        def angular_stats(angle):
            rad = torch.deg2rad(torch.tensor(angle, dtype=torch.float64))
            return torch.stack((20 * rad, 20 * rad.square(), rad.new_tensor(20)))
        remote = {'subject_id:a': angular_stats(9.), 'subject_id:c': angular_stats(6.)}
        total = sum(remote.values())
        monkeypatch.setattr(module, 'distributed', lambda: True)
        monkeypatch.setattr(module.dist, 'get_world_size', lambda: 2)
        monkeypatch.setattr(module.dist, 'all_reduce', lambda x: (x if x.ndim == 1 else x[0]).add_(total))
        monkeypatch.setattr(module.dist, 'all_gather_object', lambda out, obj: out.__setitem__(slice(None), [obj, remote]))
    m.on_validation_epoch_end()
    assert seen['val/mae_deg'] == pytest.approx(6. if split_across_ranks else 5.)
    assert seen['val/subject_macro_mae_deg'] == pytest.approx(20/3 if split_across_ranks else 6.)

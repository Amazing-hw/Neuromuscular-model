"""Sample-rate angle MAE and patch-end displacement MAE share the same IK mask."""
import pytest
import torch

from semg_fm.pose_transfer import module
from semg_fm.pose_transfer.protocol import angular_sums


def _model(**kwargs):
    config = dict(patch_samples=40, channel_dim=4, d_model=8, depth=1, heads=2, dropout=0)
    model = module.TransferModule(config, mode='pose', hidden_dim=6, output_dim=2, **kwargs)
    model.log = lambda *args, **kwargs: None
    return model


def _step(model, prediction, target, valid, weights):
    available = torch.arange(target.size(1)) >= 39
    model.forward = lambda x: (prediction, available)
    return model.training_step(dict(emg=prediction, target=target,
                                    target_mask=valid, weight=weights), 0)


def test_default_keeps_original_angle_loss_and_gradients():
    model = _model()
    assert model.hparams.pose_loss == dict(delta_weight=0., delta_horizons=[1, 5])
    pred = torch.randn(2, 240, 2, requires_grad=True)
    target = torch.randn_like(pred)
    valid = torch.ones(2, 240, dtype=torch.bool)
    loss = _step(model, pred, target, valid, torch.ones(2))
    valid[:, :39] = False
    sums = angular_sums(pred, target, valid)
    expected = sums[:, 0].sum() / sums[:, 2].sum()
    torch.testing.assert_close(loss, expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(loss, pred), torch.autograd.grad(expected, pred),
                               atol=0, rtol=0)


@pytest.mark.parametrize('cfg', [
    [], {'other': 1}, {'delta_weight': True}, {'delta_weight': -1}, {'delta_weight': float('nan')},
    {'delta_weight': float('inf')}, {'delta_horizons': []}, {'delta_horizons': [1, 1]},
    {'delta_horizons': [True]}, {'delta_horizons': [0]}, {'delta_horizons': [1.5]},
])
def test_pose_loss_rejects_invalid_settings(cfg):
    with pytest.raises(ValueError, match='pose_loss'):
        _model(pose_loss=cfg)


def test_absolute_uses_every_available_sample_but_displacements_use_50hz_endpoints():
    model = _model(pose_loss=dict(delta_weight=.25))
    target = torch.randn(2, 240, 2, dtype=torch.float64)
    target[:, :39] = torch.nan
    target[1] = torch.nan  # DDP padding
    error = torch.full_like(target, 2.)
    error[:, 39::40] = torch.arange(6)[:, None]
    pred = (target + error).requires_grad_()
    valid = torch.ones(2, 240, dtype=torch.bool)
    loss = _step(model, pred, target, valid, torch.tensor([1., 0.]))
    # 201 available samples, 6 patch ends. The two lag MAEs get equal weight.
    assert loss.item() == pytest.approx((195 * 2 + 15) / 201 + .25 * (1 + 5) / 2)
    loss.backward()
    assert pred.grad.isfinite().all() and pred.grad[0, 39:].abs().sum() > 0
    assert not pred.grad[1].any() and not pred.grad[0, :39].any()


def test_local_delta_sums_reject_gaps_and_invalid_endpoints_without_crossing_windows():
    from semg_fm.pose_transfer.pose_loss import pose_delta_sums

    valid = torch.ones(2, 32, dtype=torch.bool)
    valid[0, [8, 19]] = False  # One interior sample and one patch end
    target = torch.zeros(2, 32, 2)
    target[~valid] = torch.nan
    pred = torch.zeros_like(target)
    pred[0, 3::4] = torch.arange(8)[:, None]
    pred[1] = 123.  # A constant angle offset has zero displacement error
    stats = pose_delta_sums(pred.requires_grad_(), target, valid, 4, [1, 2, 5])
    # First sequence has 4, 1, 0 unbroken pairs. Second has 7, 6, 3.
    expected = torch.tensor([[8, 22], [4, 14], [0, 6]], dtype=torch.float64)
    torch.testing.assert_close(stats, expected)
    stats[:, 0].sum().backward()
    assert pred.grad.isfinite().all() and not pred.grad[~valid].any()
    assert pred.grad[0].abs().sum() > 0 and not pred.grad[1].any()


def test_no_valid_elements_or_pairs_keeps_autograd_connected():
    model = _model(pose_loss=dict(delta_weight=1.))
    pred = torch.randn(2, 80, 2, requires_grad=True)
    loss = _step(model, pred, torch.full_like(pred, torch.nan), torch.zeros(2, 80, dtype=torch.bool),
                 torch.ones(2))
    loss.backward()
    assert loss.item() == 0 and not pred.grad.any()


def test_ddp_gradient_average_equals_single_batch_with_unequal_valid_counts(monkeypatch):
    model = _model(pose_loss=dict(delta_weight=.5, delta_horizons=[1, 3]))
    pred = torch.randn(2, 240, 2, requires_grad=True)
    target = torch.randn_like(pred)
    valid = torch.ones(2, 240, dtype=torch.bool)
    valid[1, 120:] = False
    reference = _step(model, pred, target, valid, torch.ones(2))
    # Remote rank's angle, 1-step, 3-step counts, in joint elements.
    remote = iter(([81 * 2, 2 * 2, 0], [201 * 2, 5 * 2, 3 * 2]))
    monkeypatch.setattr(module, 'distributed', lambda: True)
    monkeypatch.setattr(module.dist, 'get_world_size', lambda: 2)
    monkeypatch.setattr(module.dist, 'all_reduce', lambda x: x.add_(x.new_tensor(next(remote))))
    ranks = [_step(model, pred[i:i+1], target[i:i+1], valid[i:i+1], torch.ones(1)) for i in range(2)]
    averaged = torch.stack(ranks).mean()
    torch.testing.assert_close(averaged, reference)
    torch.testing.assert_close(torch.autograd.grad(averaged, pred), torch.autograd.grad(reference, pred))

"""Supervised encoder tuning and held-out pose diagnostics."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from semg_fm.pose_transfer import module


def _model(**kwargs):
    cfg = dict(patch_samples=40, channel_dim=4, d_model=8, depth=1, heads=2, dropout=.5)
    return module.TransferModule(cfg, output_dim=2, hidden_dim=6, learning_rate=.01,
                                 max_steps=8, warmup_steps=2, **kwargs)


@pytest.mark.parametrize('scale', [True, '0.3', -.1, 1.1, float('nan'), float('inf')])
def test_invalid_scale(scale):
    with pytest.raises(ValueError, match='encoder_lr_scale'):
        _model(encoder_lr_scale=scale)


@pytest.mark.parametrize('mode, settings', [('pose', {}), ('pose', {'encoder_lr_scale': 1.}),
                                            ('ssl', {'encoder_lr_scale': 0.}),
                                            ('ssl', {'encoder_lr_scale': .1})])
def test_old_optimizer_state_still_loads(mode, settings):
    model = _model(mode=mode, **settings)
    assert model.hparams.encoder_lr_scale == settings.get('encoder_lr_scale', 1.)
    assert model.encoder.training and model.encoder.patch.weight.requires_grad
    params = [p for p in model.parameters() if p.requires_grad]
    legacy = torch.optim.AdamW(params, lr=.01)
    sum(p.sum() for p in params).backward()
    legacy.step()
    optimizer = model.configure_optimizers()['optimizer']
    assert len(optimizer.param_groups) == 1 and optimizer.param_groups[0]['params'] == params
    optimizer.load_state_dict(legacy.state_dict())
    for param in params:
        torch.testing.assert_close(optimizer.state[param]['exp_avg'], legacy.state[param]['exp_avg'])


def test_encoder_scale_tracks_warmup_and_cosine_without_mask_token():
    model = _model(encoder_lr_scale=.25)
    options = model.configure_optimizers()
    optimizer = options['optimizer']
    scheduler = options['lr_scheduler']['scheduler']
    encoder, decoder = optimizer.param_groups
    assert encoder['params'] == [p for p in model.encoder.parameters() if p.requires_grad]
    assert decoder['params'] == list(model.decoder.parameters())
    assert not model.encoder.mask_token.requires_grad
    for step in range(9):
        lr = .01 * ((step + 1)/2 if step < 2 else .5 * (1 + math.cos(math.pi * (step - 2)/6)))
        assert decoder['lr'] == pytest.approx(lr)
        assert encoder['lr'] == pytest.approx(.25 * lr)
        optimizer.step()
        scheduler.step()


def test_frozen_encoder_stays_deterministic_during_decoder_training():
    model = _model(encoder_lr_scale=0)
    assert not model.encoder.training
    model.eval().train()
    assert model.training and model.decoder.training and not model.encoder.training
    assert all(not p.requires_grad for p in model.encoder.parameters())
    groups = model.configure_optimizers()['optimizer'].param_groups
    assert len(groups) == 1 and groups[0]['params'] == list(model.decoder.parameters())
    x = torch.randn(2, 200, 16)
    pred = model(x)[0]
    torch.testing.assert_close(pred, model(x)[0])
    pred.sum().backward()
    assert all(p.grad is not None for p in model.decoder.parameters())
    assert all(p.grad is None for p in model.encoder.parameters())


def _validation(model, batch, directory):
    model.trainer = SimpleNamespace(is_global_zero=True, global_step=12, current_epoch=1,
                                    sanity_checking=False)
    logs = {}
    model.log = lambda k, v, **kw: logs.update({k: v})
    model.forward = lambda x: (x, torch.arange(x.shape[1]) >= 39)
    model.on_validation_epoch_start()
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()
    rows = (directory / 'validation_curve.jsonl').read_text(encoding='utf8').splitlines()
    return json.loads(rows[-1]), logs


def _batch():
    # Errors in radians. Users a, b have 3, 1 frames in the same group.
    valid = torch.zeros(6, 1040, dtype=torch.bool)
    valid[0, [0, 999, 1000]] = True  # sample 0 unavailable
    valid[1:4, 40] = True
    valid[5] = True  # sampler padding
    y = torch.zeros(6, 1040, 2)
    y[~valid] = torch.nan
    pred = torch.zeros_like(y, dtype=torch.bfloat16)
    pred[0, 999] = torch.tensor([1., -3.])
    pred[0, 1000] = torch.tensor([3., -1.])
    pred[1:4] = torch.tensor([4., 9., 5.])[:, None, None]
    pred[5] = 100
    return dict(emg=pred, weight=torch.tensor([1., 1., 1., 1., 1., 0.]), target=y, target_mask=valid,
                metadata=[dict(subject_id=s, generalization=g, side='left', stage='test')
                          for s, g in zip('aabcde', ['user'] * 3 + ['stage', 'other', 'other'])])


def test_validation_curve_and_test_report_keep_masked_errors_and_subject_weighting(tmp_path):
    model = _model(run_dir=str(tmp_path))
    batch = _batch()
    original = batch['emg'].clone()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        row, logs = _validation(model, batch, tmp_path)
    assert row['global_step'] == 12 and row['epoch'] == 1
    assert row['valid_angle_count'] == 10
    assert row['mae_deg'] == pytest.approx(math.degrees(22/5))
    assert set(row['by_generalization']) == {'user', 'stage'}
    user = row['by_generalization']['user']
    assert user['valid_angle_count'] == 8
    assert user['mae_deg'] == pytest.approx(math.degrees(17/4))
    assert user['subject_macro_mae_deg'] == pytest.approx(math.degrees((8/3 + 9)/2))
    assert logs['val/generalization/user/mae_deg'] == user['mae_deg']
    assert logs['val/generalization/user/subject_macro_mae_deg'] == user['subject_macro_mae_deg']
    diag = row['diagnostics']
    assert diag['window_joint_abs_bias_deg'] == pytest.approx(math.degrees((2 + 4 + 9 + 5)/4))
    assert diag['debiased_mae_deg'] == pytest.approx(math.degrees(2/5))
    assert diag['early_mae_deg'] == pytest.approx(math.degrees(20/4))
    assert diag['late_mae_deg'] == pytest.approx(math.degrees(2))
    assert diag['counts']['window_joint_abs_bias_deg'] == 8
    assert diag['counts']['late_mae_deg'] == 2
    assert diag['static_mae_deg'] is None and diag['fast_mae_deg'] is None

    model.trainer.datamodule = SimpleNamespace(summary={}, config={'eval_window_ms': 520})
    model.trainer.limit_test_batches = 1.
    model.evaluated_step = model.completed_fit_steps = 12
    model.evaluated_sha256 = 'a' * 64
    model.checkpoint_selection = 'final_step'
    model.evaluation_precision = '32-true'
    model.on_test_epoch_start()
    model.test_step(batch, 0)
    model.on_test_epoch_end()
    test = json.loads((tmp_path / 'evaluation.json').read_text(encoding='utf8'))
    for key in ('by_generalization', 'diagnostics', 'mae_deg', 'subject_macro_mae_deg'):
        assert test[key] == row[key]
    assert test['groups']['generalization:user']['mae_deg'] == user['mae_deg']
    assert test['groups']['generalization_subject:user:a']['valid_angle_count'] == 6
    torch.testing.assert_close(original, batch['emg'])


@pytest.mark.parametrize('patch', [20, 40, 100])
def test_speed_uses_elapsed_seconds_patch_ends_and_unbroken_labels(patch):
    from semg_fm.pose_transfer.diagnostics import pose_diagnostic_sums, diagnostic_metrics

    y = torch.zeros(1, 6 * patch, 2)
    dt = patch/2000
    # Absolute mean joint speeds 4, 20, 60, 80, 0 deg/s. The 80 deg/s interval has a gap.
    y[0, patch-1::patch, 0] = torch.deg2rad(torch.tensor([0., 4., 24., 84., 164., 164.])) * 2 * dt
    pred = y.clone()
    pred[0, patch-1::patch] += torch.tensor([6., 2., 7., 4., 8., 1.])[:, None]
    valid = torch.ones(1, 6 * patch, dtype=torch.bool)
    valid[0, 4 * patch + 2] = False
    y[~valid] = torch.nan
    stats = pose_diagnostic_sums(pred.requires_grad_(), y, valid, patch)
    assert stats.isfinite().all() and not stats.requires_grad
    result = diagnostic_metrics(stats, patch)
    assert result['counts']['static_mae_deg'] == 4
    assert result['static_mae_deg'] == pytest.approx(math.degrees(1.5))
    assert result['counts']['fast_mae_deg'] == 2
    assert result['fast_mae_deg'] == pytest.approx(math.degrees(4.))
    assert result['late_mae_deg'] is None


def test_sanity_checks_and_other_ranks_never_append_validation_rows(tmp_path):
    model = _model(run_dir=str(tmp_path))
    batch = _batch()
    row, _ = _validation(model, batch, tmp_path)
    for sanity, primary, step in ((True, True, 12), (False, False, 13), (False, True, 14)):
        model.trainer.sanity_checking = sanity
        model.trainer.is_global_zero = primary
        model.trainer.global_step = step
        model.on_validation_epoch_start()
        model.validation_step(batch, 0)
        model.on_validation_epoch_end()
    rows = (tmp_path / 'validation_curve.jsonl').read_text(encoding='utf8').splitlines()
    assert [json.loads(r) for r in rows] == [row, dict(row, global_step=14)]


def test_remote_subjects_and_unequal_counts_merge_before_means(tmp_path, monkeypatch):
    batch = _batch()
    reference, _ = _validation(_model(run_dir=str(tmp_path)), batch, tmp_path)
    local = _model(run_dir=str(tmp_path))
    remote = _model(run_dir=str(tmp_path))
    remote.forward = lambda x: (x, torch.arange(x.shape[1]) >= 39)
    remote.on_validation_epoch_start()
    remote.validation_step({k: v[1:] for k, v in batch.items()}, 0)
    monkeypatch.setattr(module, 'distributed', lambda: True)
    monkeypatch.setattr(module.dist, 'get_world_size', lambda: 2)
    monkeypatch.setattr(module.dist, 'all_gather_object',
                        lambda out, obj: out.__setitem__(slice(None), [obj, remote.groups]))
    totals = [remote.metric_sums, remote.diagnostic_sums, remote.validation_sides]
    monkeypatch.setattr(module.dist, 'all_reduce',
                        lambda x: x.add_(next(t for t in totals if t.shape == x.shape)))
    result, _ = _validation(local, {k: v[:1] for k, v in batch.items()}, tmp_path)
    assert result == reference

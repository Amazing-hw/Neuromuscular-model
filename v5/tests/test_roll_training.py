"""Confirm rotation is applied exactly once, before both auxiliary targets."""
from unittest.mock import patch

import pytest
import torch

from semg_fm.pose_transfer import module


def build(mode, probability):
    m = module.TransferModule(
        dict(input_frontend='spectral', d_model=16, depth=1, heads=2, channel_dim=4,
             patch_samples=40, dropout=0.), mode=mode, hidden_dim=8,
        spectral_target='wide100', mask_policy='mixed', motion_weight=.25,
        pose_loss={'delta_weight': .5}, run_contract={'seed': 42}, roll_probability=probability)
    m.log = lambda *a, **kw: None
    return m


@pytest.mark.parametrize('mode', ['ssl', 'pose'])
def test_equivalent_to_rolling_only_the_input_before_feature_extraction(mode):
    torch.manual_seed(430)
    enabled, disabled = build(mode, 1.), build(mode, 0.)
    disabled.load_state_dict(enabled.state_dict())
    batch = dict(emg=torch.randn(3, 1000, 16), weight=torch.tensor([1., 1., 0.]),
                 target=torch.randn(3, 1000, 20), target_mask=torch.ones(3, 1000, dtype=torch.bool))
    original = {k: v.clone() for k, v in batch.items()}
    from semg_fm.pose_transfer.rotation import roll_windows
    shifted = roll_windows(batch['emg'], 1., seed=42, epoch=0, rank=0, batch_idx=7, mode=mode)
    assert not torch.equal(shifted, batch['emg'])
    # The rotation stream must not change which mask or dropout is sampled.
    torch.manual_seed(76)
    actual = enabled.training_step(batch, 7)
    actual.backward()
    torch.manual_seed(76)
    expected = disabled.training_step(dict(original, emg=shifted), 7)
    expected.backward()
    torch.testing.assert_close(actual, expected)
    for (name, left), (other, right) in zip(enabled.named_parameters(), disabled.named_parameters()):
        assert name == other
        if left.requires_grad:
            assert left.grad is not None and right.grad is not None
            torch.testing.assert_close(left.grad, right.grad)
    for k in batch:
        torch.testing.assert_close(original[k], batch[k])


def test_no_roll_in_prediction_validation_or_test():
    model = build('pose', 1.).eval()
    x = torch.randn(1, 600, 16)
    batch = dict(emg=x, target=torch.randn(1, 600, 20), weight=torch.ones(1),
                 target_mask=torch.ones(1, 600, dtype=torch.bool),
                 metadata=[dict(side='left', subject_id='s', generalization='user', stage='demo')])
    observed = []
    model.encoder.register_forward_pre_hook(lambda m, args: observed.append(args[0].clone()))
    with patch.object(module, 'roll_windows', side_effect=AssertionError('unexpected roll')), torch.no_grad():
        model(x)
        model.on_validation_epoch_start()
        model.validation_step(batch, 0)
        model.on_test_epoch_start()
        model.test_step(batch, 0)
    assert len(observed) == 3
    for signal in observed:
        torch.testing.assert_close(signal, x)

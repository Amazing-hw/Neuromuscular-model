"""Check the actual v5 model dimensions on CPU and, when available, CUDA BF16."""
import pytest
import torch

from semg_fm.pose_transfer.module import TransferModule


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason='CUDA BF16 device required'))])
def test_v5_mixed_precision_with_padding(device):
    cfg = dict(input_frontend='spectral', d_model=256, depth=4, heads=8, patch_samples=40,
               channel_dim=16, ring_mixing=False, dropout=.1)
    torch.manual_seed(49)
    for mode in ('ssl', 'pose'):
        model = TransferModule(cfg, mode=mode, mask_policy='mixed', spectral_target='wide100',
                               roll_probability=.5,
                               motion_weight=.25, motion_horizons=[1, 5], recurrent_precision='parameter_dtype',
                               pose_loss={'delta_weight': .5, 'delta_horizons': [1, 5]},
                               run_contract={'ssl_sampling': 'full_pass'}).to(device)
        terms = {}
        model.log = lambda key, value, **kw: terms.update({key: value.detach()})
        model.epoch_real_windows = torch.zeros((), device=device, dtype=torch.long)
        samples = 2000 if mode == 'ssl' else 10000
        batch = dict(emg=torch.randn(2, samples, 16, device=device), weight=torch.tensor([1., 0.], device=device))
        if mode == 'pose':
            assert not hasattr(model, 'motion')
            model.encoder.load_state_dict(weights)
            batch.update(target=torch.randn(2, samples, 20, device=device),
                         target_mask=torch.ones(2, samples, device=device, dtype=torch.bool))
            batch['target_mask'][:, 300] = False
            batch['target'][:, 300] = torch.nan
        else:
            weights = model.encoder.state_dict()
        with torch.autocast(device, dtype=torch.bfloat16):
            loss = model.training_step(batch, 0)
        loss.backward()
        assert torch.isfinite(loss) and all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)
        if mode == 'ssl':
            expected = terms['train/reconstruction_loss'] + .25 * terms['train/motion_loss']
        else:
            expected = terms['train/angle_loss'] + .5 * terms['train/delta_loss']
        torch.testing.assert_close(loss.detach(), expected)

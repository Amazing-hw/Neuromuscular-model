"""Check the actual v5 model dimensions on CPU and, when available, CUDA BF16."""
from types import SimpleNamespace

import pytest
import torch

from semg_fm.pose_transfer.data import TransferDataModule
from semg_fm.pose_transfer.module import TransferModule


@pytest.mark.parametrize('world,workers,method', [(2, 1, 'spawn'), (2, 0, None), (1, 1, None)])
def test_distributed_loader_start_method(world, workers, method):
    dm = TransferDataModule(dict(batch_size=2, num_workers=workers, ssl_sampling='full_pass'),
                            'pretrain', 'all', seed=0)
    dm.trainer = SimpleNamespace(global_rank=0, world_size=world, current_epoch=0)
    dm.datasets = {name: range(8) for name in ('train', 'val', 'test')}
    for split in dm.datasets:
        loader = dm._loader(split)
        context = loader.multiprocessing_context
        assert (context.get_start_method() if context else None) == method
        assert loader.persistent_workers == bool(workers)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason='CUDA BF16 device required'))])
@pytest.mark.parametrize('hybrid', [False, True], ids=['spectral', 'all'])
def test_v5_mixed_precision_with_padding(device, hybrid):
    cfg = dict(input_frontend='waveform' if hybrid else 'spectral', d_model=256,
               depth=4, heads=8, patch_samples=40, channel_dim=16, ring_mixing=False, dropout=.1)
    if hybrid:
        cfg.update(spectral_fusion=True, ring_attention=True, multiscale=True)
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

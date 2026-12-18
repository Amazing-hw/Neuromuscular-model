"""Compare v5 CPU/Gloo DDP with a single merged batch. No optimizer or real data."""
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import distributed as dist, multiprocessing as mp, nn
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semg_fm.pose_transfer import module


WORLD = 2
MODES = ('pose', 'ssl')
CASES = ('padded_rank', 'uneven_masks')


class LossStep(nn.Module):
    """Expose training_step as the forward hook used by PyTorch DDP."""

    def __init__(self, mode, rank=None, hybrid=False):
        super().__init__()
        torch.manual_seed(813)
        config = dict(patch_samples=40, channel_dim=4, d_model=16, depth=1, heads=2, dropout=0.)
        if hybrid:
            config.update(spectral_fusion=True, ring_attention=True, multiscale=True)
        if mode == 'pose':
            options = dict(pose_loss={'delta_weight': .5, 'delta_horizons': [1, 5]})
        else:
            options = dict(spectral_target='wide100', mask_policy='mixed',
                           motion_weight=.25, motion_horizons=[1, 5],
                           run_contract={'ssl_sampling': 'full_pass'})
        self.model = module.TransferModule(config, mode=mode, hidden_dim=12,
                                           roll_probability=.5 if rank is not None else 0., **options)
        if rank is not None:
            # The small DDP harness runs without Lightning's Trainer.
            self.model.trainer = SimpleNamespace(current_epoch=0, global_rank=rank)
        self.model.log = self.capture_loss
        self.components = {}

    def capture_loss(self, key, value, **kwargs):
        if key.endswith('_loss'):
            self.components[key] = value.detach()

    def forward(self, batch, mask):
        self.components.clear()
        self.model.epoch_real_windows = torch.zeros((), dtype=torch.int64)
        # A precomputed mixed mask makes each example identical in both layouts.
        with patch.object(module, 'make_mask', return_value=mask):
            return self.model.training_step(batch, 0)


def inputs(mode, case, rank):
    rng = torch.Generator().manual_seed(257)
    selection = slice(None) if rank is None else slice(2 * rank, 2 * rank + 2)
    weights = [1., 1., 0., 0.] if case == 'padded_rank' else [1., 1., 1., 0.]
    x = torch.randn(4, 1200, 16, generator=rng)
    if rank is None:
        # Match the independently generated rank-local shifts in the merged reference.
        x = torch.cat([module.roll_windows(shard, .5, seed=0, epoch=0, rank=r, batch_idx=0, mode=mode)
                       for r, shard in enumerate(x.chunk(WORLD))])
    batch = dict(emg=x, weight=torch.tensor(weights))
    mask = None
    if mode == 'pose':
        y = torch.randn(4, 1200, 20, generator=rng)
        valid = torch.ones(4, 1200, dtype=torch.bool)
        valid[0, 331] = False
        valid[1, :154] = False
        valid[2, 160:] = False  # Rank 1 has no 5-step pairs
        y[~valid] = torch.nan
        batch.update(target=y, target_mask=valid)
    else:
        mask = torch.cat([module.make_mask(2, 6, 'cpu', ratio, generator=rng, policy='mixed')
                          for ratio in (.5, .67)])[selection]
    return {k: v[selection] for k, v in batch.items()}, mask


def measure(model, mode, case, rank=None):
    model.zero_grad(set_to_none=True)
    loss = model(*inputs(mode, case, rank))
    loss.backward()
    step = model if rank is None else model.module
    if rank == 1 and case == 'padded_rank':
        assert loss.item() == 0., 'padding must contribute zero local loss'
    assert len(step.components) == 2
    metrics = torch.stack([loss.detach(), *step.components.values()]).double()
    if rank is not None:
        dist.all_reduce(metrics)
        metrics /= WORLD
    gradients = {}
    for name, param in step.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and param.grad.isfinite().all(), name
            gradients[name] = param.grad.detach().clone()
    if mode == 'ssl':
        for head in step.model.motion.heads:
            assert head.weight.grad.abs().sum() > 0
    else:
        assert step.model.decoder.angle.weight.grad.abs().sum() > 0
    return metrics, gradients


def worker(rank, path):
    torch.set_num_threads(1)
    assert not dist.is_initialized()
    trials = [(mode, hybrid) for hybrid in (False, True) for mode in MODES]
    reference = {(mode, hybrid, case): measure(LossStep(mode, hybrid=hybrid), mode, case)
                 for mode, hybrid in trials for case in CASES}
    store = dist.FileStore(path, WORLD)
    dist.init_process_group('gloo', store=store, rank=rank, world_size=WORLD, timeout=timedelta(seconds=45))
    try:
        for mode, hybrid in trials:
            ddp = DistributedDataParallel(LossStep(mode, rank, hybrid), device_ids=None)
            for case in CASES:
                metrics, grads = measure(ddp, mode, case, rank)
                expected, expected_grads = reference[mode, hybrid, case]
                torch.testing.assert_close(metrics, expected, rtol=1e-5, atol=1e-6)
                assert grads.keys() == expected_grads.keys()
                for name, grad in grads.items():
                    torch.testing.assert_close(grad, expected_grads[name], rtol=1e-5, atol=1e-6,
                                               msg=lambda detail: f'{mode}/{case}/{name}: {detail}')
                if rank == 0:
                    diff = max((grad - expected_grads[k]).abs().max().item() for k, grad in grads.items())
                    print(f'{mode} {case} hybrid={hybrid} loss={metrics[0].item():.9g} '
                          f'max_loss_diff={(metrics - expected).abs().max().item():.3g} '
                          f'grad_tensors={len(grads)} max_grad_diff={diff:.3g}', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with TemporaryDirectory(prefix='v5-gloo-') as folder:
        mp.spawn(worker, args=(str(Path(folder) / 'store'),), nprocs=WORLD, join=True)
    print('PASS: two CPU/Gloo ranks agree with all eight base/hybrid merged-batch references.')

"""Read a frozen dataset through the same windowing code as the training worker."""
from omegaconf import OmegaConf
import torch

from pose_transfer import _full_pass_budget, _training_geometry, _window_index_digest
from .data import TransferDataModule
from .model import long_signal_targets, patches, spectral_target_layout
from .spectral_input import SpectralInput
from .protocol import source_key


def check_data(runner):
    """Inspect coverage and read training samples on CPU without creating a run."""
    study = runner.study
    base = OmegaConf.merge(runner.base['D'], {'data': {
        'root': str(runner.root), 'manifest': str(runner.manifest), 'prepared': str(runner.prepared),
        'gni_clock': runner.cfg['data']['gni_clock'],
        'ssl_sampling': 'full_pass', 'subset_seed': study['subset_seed']}})
    data = OmegaConf.to_container(base.data, resolve=True)
    seed = min(study['seeds'])
    motion = study.get('motion_study', 'none') != 'none'
    if motion:
        from .motion_ssl import MotionForecast
        from .pose_loss import pose_delta_sums
        from .model import make_mask
        horizons = sorted(study['horizons'])
    report = {'manifest': str(runner.manifest), 'prepared': str(runner.prepared), 'ssl': {}, 'pose': {}}
    report['global_batch'] = runner.global_batch
    report['pose_schedules'] = runner.schedules
    report['train_roll_probability'] = {'ssl': runner.ssl_roll, 'pose': runner.pose_roll}
    pools = [('D', 'all', 1.), ('B', 'pose', 1.)]
    pools.extend((f'C/{f:g}', 'external', f) for f in sorted(study['external_fractions']))
    for name, sources, fraction in pools:
        dm = TransferDataModule(dict(data, external_fraction=fraction), 'pretrain', sources, seed, 1.)
        dm.setup()
        ds = dm.datasets['train']
        sampled = set()
        spectral_examples = {}
        input_examples = {}
        if name == 'D':
            report.update(split_policy=dm.artifact.get('split_policy'), development=dm.artifact.get('development'),
                          index_version=dm.artifact['version'], records=len(dm.artifact['records']),
                          prepared_sha256=dm.artifact_hash, manifest_sha256=dm.artifact['manifest_sha256'])
            # Sample every source deterministically without enumerating millions of windows.
            for i, (row, _, _) in enumerate(ds.entries):
                key = source_key(ds.records[row])
                if key in sampled:
                    continue
                sample = ds[int(ds.offsets[i])]['emg']
                if sample.shape != (ds.window, 16) or sample.dtype != torch.float32 or not torch.isfinite(sample).all():
                    raise ValueError(f'invalid normalized SSL sample for {key}')
                if 'architectures' in study and 'architectures' not in report:
                    from .architectures import describe, validate_grid
                    report['architectures'] = {name: describe(base, name, sample)
                                               for name in validate_grid(runner.cfg)}
                shapes = {}
                for kind in runner.input_names:
                    x = sample.unsqueeze(0)
                    if kind == 'waveform':
                        cells = patches(x, base.model.patch_samples)
                        features = torch.sign(cells) * cells.abs().log1p()
                    else:
                        features = SpectralInput(kind)(x)
                    if not torch.isfinite(features).all():
                        raise ValueError(f'nonfinite {kind} input for {key}')
                    shapes[kind] = list(features.shape[1:])
                input_examples[key] = shapes
                target = study.get('input_target', 'patch')
                if study['optimize'] or target != 'patch':
                    # Use exactly the complete 100 ms support used in SSL.
                    groups, _ = spectral_target_layout('band100', base.model.patch_samples, ds.window)
                    signal = sample[:groups * 200].unsqueeze(0)
                    shapes = {}
                    for kind in (('wide100', 'band100') if study['optimize'] else [target]):
                        targets = long_signal_targets(signal, kind, base.objective.spectral_bins)
                        if not torch.isfinite(targets).all():
                            raise ValueError(f'nonfinite {kind} targets for {key}')
                        shapes[kind] = list(targets.shape[1:])
                    spectral_examples[key] = shapes
                    if motion:
                        # Zero features exercise the exact auxiliary targets and mask
                        # geometry without loading a model or reading held-out labels.
                        with torch.no_grad(), torch.random.fork_rng(devices=[]):
                            torch.random.default_generator.manual_seed(seed)
                            head = MotionForecast(1, horizons)
                            mask = make_mask(1, groups, signal.device, base.objective.mask_ratio,
                                             base.objective.block_tokens, policy=base.objective.mask_policy)
                            z = signal.new_zeros((1, groups * 5, 1))
                            loss = head(z, signal, mask.repeat_interleave(5, 1), 40)
                        if not torch.isfinite(loss).all():
                            raise ValueError(f'nonfinite envelope target loss for {key}')
                        report.setdefault('motion_target_checks', {})[key] = 'finite'
                sampled.add(key)
                if len(sampled) == len(dm.summary['source_window_counts']):
                    break
        budget = _full_pass_budget(data, base.trainer, len(ds), study['ssl_epochs'])
        updates = study['ssl_epochs'] * budget['updates_per_epoch']
        if (updates <= base.optimizer.warmup_steps and not runner.reuse_root
                and study.get('motion_study') != 'supervised'):
            raise ValueError(f'{name}: {updates} SSL updates must exceed '
                             f'training.optimizer.warmup_steps={base.optimizer.warmup_steps}. '
                             'Check the training pool and batch size. For a tiny smoke test only, '
                             'use warmup_steps: 0 in a separate configuration.')
        report['ssl'][name] = dict(windows=len(ds), source_windows=dm.summary['source_window_counts'],
                                   full_pass_updates=updates)
        if name == 'D':
            report['ssl'][name]['sampled_sources'] = sorted(sampled)
            report['ssl'][name]['input_examples'] = input_examples
            if spectral_examples:
                report['ssl'][name]['spectral_target_examples'] = spectral_examples
    doses = [report['ssl'][f'C/{f:g}']['windows'] for f in sorted(study['external_fractions'])]
    if any(a >= b for a, b in zip(doses, doses[1:])):
        raise ValueError('external_fractions select identical eligible pools; choose distinct doses for this corpus')
    if report['ssl']['C/1']['windows'] + report['ssl']['B']['windows'] != report['ssl']['D']['windows']:
        raise ValueError('B and C do not partition the D training windows')

    pose_data = _training_geometry(data, 'finetune')
    report['label_budgets'] = {}
    for fraction in study['label_fractions']:
        for label_seed in (study['seeds'] if data.get('label_seed') is None and fraction < 1 else [seed]):
            dm = TransferDataModule(pose_data, 'finetune', 'pose', label_seed, fraction)
            dm.setup()
            budget = dm.summary['label_budget']
            key = f"{fraction:g}/seed-{budget['label_seed']}"
            report['label_budgets'][key] = budget
            if report.get('development'):
                def eligible_subjects(ds):
                    return {ds.records[i]['subject_id'] for i, _, _ in ds.entries}
                trained = eligible_subjects(dm.datasets['train'])
                val = eligible_subjects(dm.datasets['val'])
                budget['validation_users_without_labels'] = len(val-trained)
    actions = ('finetune',) if runner.cfg.get('dev_index') else ('finetune', 'evaluate')
    for action in actions:
        dm = TransferDataModule(pose_data, action, 'pose', seed, 1.)
        dm.setup()
        for split, ds in dm.datasets.items():
            if {r['output_dim'] for r in ds.records} != {20}:
                raise ValueError(f'{split}: emg2pose requires 20 sample-aligned joint angles')
            report['pose'][split] = ds.coverage()
            if split == 'test':
                # The test index can be compared to the old study before training.
                # No test predictions, target values or error metrics are produced.
                report['pose'][split]['window_index_sha256'] = _window_index_digest(ds)
            else:
                batch = ds[0]
                if batch['target'].shape != (ds.window, 20) or not torch.isfinite(batch['emg']).all():
                    raise ValueError(f'{split}: invalid supervised sample')
                report['pose'][split]['sample_label_valid_frames'] = int(batch['target_mask'].sum())
                if motion:
                    y = batch['target'].unsqueeze(0)
                    valid = batch['target_mask'].unsqueeze(0).clone()
                    valid[:, :39] = False
                    totals = pose_delta_sums(torch.zeros_like(y), y, valid, 40, horizons)
                    if not torch.isfinite(totals).all():
                        raise ValueError(f'nonfinite angle increment in {split} sample')
                    report['pose'][split]['sample_delta_angle_count'] = {
                        str(h): int(count) for h, count in zip(horizons, totals[:, 1])}
    return report

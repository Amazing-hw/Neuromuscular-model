"""Build or execute the paired A/B/D study. With no --stage, only print the plan."""
import argparse
import hashlib
import math
import tempfile
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


from semg_fm.pose_transfer.validation_selection import _pose_suffix, _rank_candidates, _validation_fit


def _candidate(value):
    try:
        steps, rate = value.split(':')
        steps, rate = int(steps), float(rate)
        if steps < 1 or not 0 < rate < math.inf:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError('candidate must be positive STEPS:LR') from None
    return steps, rate


def _selection_files(study, args):
    records = {}
    for arm in args.arms:
        path = study / arm / f'selection-{args.label_fraction:g}.json'
        existing = json.loads(path.read_text(encoding='utf8')) if path.exists() else None
        candidates = args.candidates
        if args.use_selection:
            if not existing:
                raise ValueError(f'missing frozen validation selection: {path}')
            candidates = [(c['steps'], c['learning_rate']) for c in existing['candidates']]
        if not candidates or len(candidates) != len(set(candidates)):
            raise ValueError('provide distinct validation candidates')
        record = _rank_candidates(study, arm, args.label_fraction, args.seeds, candidates)
        if existing is not None and existing != record:
            raise ValueError(f'frozen validation selection or fit has changed: {path}')
        records[arm] = (path, record)
    grids = {tuple((c['steps'], c['learning_rate']) for c in r['candidates']) for _, r in records.values()}
    if len(grids) != 1:
        raise ValueError('all selected arms must use the same validation candidate grid')
    selected = {}
    for arm, (path, record) in records.items():
        if args.stage == 'select':
            # Publish the complete immutable document after all arms pass.
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                out.write((json.dumps(record, indent=2, sort_keys=True) + '\n').encode())
            try:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    if json.loads(path.read_text(encoding='utf8')) != record:
                        raise ValueError(f'concurrent frozen selection differs: {path}') from None
            finally:
                tmp.unlink()
            print(f'{arm}: {record["selected"]}, validation selection {path}')
        selected[arm] = (record, hashlib.sha256(path.read_bytes()).hexdigest())
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=['full-pass', 'fixed-steps'], default='fixed-steps',
                        help='full-pass visits every eligible SSL window each epoch; fixed-steps reproduces the legacy sampler')
    parser.add_argument('--ssl-epochs', type=int, help='complete passes over each arm, default 3 for full-pass')
    parser.add_argument('--external-fraction', type=float, default=1., help='fraction of eligible sessions per external source in C/D SSL')
    parser.add_argument('--subset-seed', type=int, default=0, help='session ranking seed shared by all model seeds')
    parser.add_argument('--ssl-steps', type=int, help='fixed-step SSL budget (default 40000)')
    parser.add_argument('--source-alpha', type=float, help='fixed-step source exponent; 0 keeps sources equally probable')
    parser.add_argument('--ssl-objective', choices=['reconstruction', 'forecast', 'wide100', 'band100'], default='reconstruction')
    parser.add_argument('--validation-monitor', choices=['val/mae_deg', 'val/subject_macro_mae_deg'],
                        default='val/mae_deg')
    parser.add_argument('--pose-readout', choices=['direct', 'anchored-delta'], default='direct')
    parser.add_argument('--geometry', choices=['none', 'local', 'distant'], default='none')
    parser.add_argument('--pose-steps', type=int, help='supervised update ceiling for the requested arms')
    parser.add_argument('--pose-lr', type=float, help='supervised AdamW learning rate')
    parser.add_argument('--stage', choices=['plan', 'pretrain', 'finetune', 'select', 'evaluate'], default='plan')
    parser.add_argument('--candidates', type=_candidate, nargs='+', metavar='STEPS:LR',
                        help='supervised candidates to rank on complete paired validation fits')
    parser.add_argument('--use-selection', action='store_true', help='evaluate the frozen validation selection')
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--prepared', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--devices', required=True, type=int, choices=range(1, 9))
    parser.add_argument('--batch-per-gpu', type=int, default=16)
    parser.add_argument('--accumulate', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--arms', choices=list('ABCDE'), nargs='+', default=list('ABD'))
    parser.add_argument('--label-fraction', type=float, default=1.)
    parser.add_argument('--export-predictions', action='store_true', help='export test trajectories for landmark evaluation')
    args = parser.parse_args(argv)
    if min(args.batch_per_gpu, args.accumulate) < 1 or not 0 < args.label_fraction <= 1 or min(args.seeds) < 0:
        parser.error('Invalid batch, accumulation, fraction or seed')
    if args.ssl_epochs is not None and (args.protocol != 'full-pass' or args.ssl_epochs < 1):
        parser.error('--ssl-epochs requires --protocol full-pass and a positive integer')
    if args.pose_steps is not None and args.pose_steps <= 1000:
        parser.error('--pose-steps must exceed the configured 1000-step warmup')
    if args.pose_lr is not None and not 0 < args.pose_lr < float('inf'):
        parser.error('--pose-lr must be positive and finite')
    if not 0 < args.external_fraction <= 1 or args.subset_seed < 0:
        parser.error('external fraction must be in (0, 1] and subset seed nonnegative')
    if (args.external_fraction != 1 or args.subset_seed != 0) and set(args.arms) - {'C', 'D'}:
        parser.error('select --arms C and/or D when changing the external session pool')
    if args.source_alpha is not None and (args.protocol != 'fixed-steps' or not 0 <= args.source_alpha <= 1):
        parser.error('--source-alpha requires fixed-steps and an exponent in [0, 1]')
    if args.ssl_steps is not None and (args.protocol != 'fixed-steps' or args.ssl_steps <= 1000):
        parser.error('--ssl-steps requires fixed-steps and more than 1000 warmup updates')
    epochs = args.ssl_epochs or 3
    study = args.output
    if args.protocol == 'full-pass':
        study = study / f'full-pass-{epochs}ep'
    if args.ssl_steps is not None and args.ssl_steps != 40000:
        study = study / f'fixed-steps-{args.ssl_steps}'
    if args.source_alpha is not None and args.source_alpha != 0.5:
        study = study / f'alpha-{args.source_alpha:g}'
    if args.geometry != 'none':
        study = study / f'geometry-{args.geometry}'
    if args.ssl_objective != 'reconstruction':
        study = study / f'ssl-{args.ssl_objective}'
    if args.external_fraction != 1 or args.subset_seed != 0:
        study = study / f'external-{args.external_fraction:g}-seed-{args.subset_seed}'
    pose_study = study if args.pose_readout == 'direct' else study / 'pose-anchored-delta'
    if args.validation_monitor != 'val/mae_deg':
        pose_study /= 'validation-subject-macro'
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error('Duplicate seed or experiment arm')
    if bool(args.candidates) != (args.stage == 'select'):
        parser.error('--stage select requires --candidates STEPS:LR ...')
    if args.use_selection and args.stage != 'evaluate':
        parser.error('--use-selection requires --stage evaluate')
    if (args.use_selection or args.candidates) and (args.pose_steps is not None or args.pose_lr is not None):
        parser.error('selection reads the grid or frozen configuration; omit --pose-steps and --pose-lr')
    selections = _selection_files(pose_study, args) if args.use_selection or args.candidates else {}
    if args.stage == 'select':
        return
    repo = Path(__file__).resolve().parent
    def path_arg(key, value):
        # Hydra needs inner quoting, especially for epoch=...-step=... filenames.
        return f'{key}={json.dumps(value.resolve().as_posix(), ensure_ascii=False)}'
    common = [path_arg('data.root', args.data_root), path_arg('data.manifest', args.manifest),
              path_arg('data.prepared', args.prepared), f'trainer.devices={args.devices}',
              f'data.batch_size={args.batch_per_gpu}', f'trainer.accumulate_grad_batches={args.accumulate}']
    if args.protocol == 'full-pass':
        common += ['data.ssl_sampling=full_pass', f'ssl_epochs={epochs}']
    else:
        common.append('+study_check_fixed_budget=true')
    if args.ssl_steps is not None:
        common.append(f'pretrain_steps={args.ssl_steps}')
    if args.source_alpha is not None:
        common.append(f'data.source_alpha={args.source_alpha}')
    if args.external_fraction != 1 or args.subset_seed != 0:
        common += [f'data.external_fraction={args.external_fraction}', f'data.subset_seed={args.subset_seed}']
    if args.geometry != 'none':
        common.append('model.ring_mixing=true')
    if args.geometry == 'distant':
        common.append('+model.ring_stride=7')
    if args.stage != 'plan':
        with args.prepared.open(encoding='utf8') as f:
            artifact = json.load(f)
        if artifact.get('split_policy') != 'official_release':
            parser.error('Prepare the release-aligned manifest first. See POSE_TRANSFER.md.')
        if type(artifact.get('version')) is not int or artifact['version'] < 3:
            parser.error('Repeat prepare with the current code to verify H5 source identity (artifact v3 required).')
        if artifact.get('exclude_train_counterparts') is not True:
            parser.error('The paired study requires excluding train counterparts of held-out pose recordings.')
        del artifact
    env = dict(os.environ)
    env.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    for stage in ('pretrain', 'finetune', 'evaluate'):
        if args.stage not in ('plan', stage):
            continue
        for seed in args.seeds:
            for arm in args.arms:
                run = pose_study / arm / f'seed-{seed}'
                ssl = study / arm / f'seed-{seed}' / 'ssl'
                steps, rate = args.pose_steps, args.pose_lr
                if args.use_selection:
                    record, selection_sha = selections[arm]
                    steps, rate = record['selected']['steps'], record['selected']['learning_rate']
                suffix = _pose_suffix(args.label_fraction, steps, rate)
                pose = run / f'pose-{suffix}'
                command = [sys.executable, str(repo / 'pose_transfer.py'), f'action={stage}',
                           f'transfer_experiment@experiment={arm}', f'seed={seed}', *common]
                if args.ssl_objective == 'forecast' and arm in 'BCD':
                    command += ['+objective.forecast_weight=0.25', '+objective.forecast_horizon=5']
                if args.ssl_objective in ('wide100', 'band100') and arm in 'BCD':
                    command.append(f'objective.spectral_target={args.ssl_objective}')
                if stage != 'pretrain':
                    command.append(f'validation_monitor={args.validation_monitor}')
                    if args.pose_readout != 'direct':
                        command.append('pose_readout=anchored_delta')
                    if steps is not None:
                        command.append(f'experiment.finetune_steps={steps}')
                    if rate is not None:
                        command.append(f'optimizer.learning_rate={rate}')
                if stage == 'pretrain':
                    if arm in 'AE':
                        continue
                    out = ssl
                elif stage == 'finetune':
                    out = pose
                    command.append(f'label_fraction={args.label_fraction}')
                    if arm in 'BCD':
                        command.append(path_arg('init_encoder', ssl / 'checkpoints' / 'last.ckpt'))
                else:
                    evaluation_suffix = f'{suffix}-selected' if args.use_selection else suffix
                    out = run / f'test-{evaluation_suffix}'
                    command.append(f'label_fraction={args.label_fraction}')
                    name = '<best-val-checkpoint>'
                    digest = '<best-val-sha256>'
                    if args.stage != 'plan':
                        summary = json.loads((pose / 'fit_summary.json').read_text(encoding='utf8'))
                        if summary['global_step'] != summary['planned_steps'] or not summary['best_val_checkpoint']:
                            parser.error(f'Incomplete fit or missing validation checkpoint: {pose}')
                        name = summary['best_val_checkpoint']
                        if Path(name).name != name or not summary.get('best_val_checkpoint_sha256'):
                            parser.error(f'Invalid validation checkpoint name or missing SHA256: {pose}')
                        digest = summary['best_val_checkpoint_sha256']
                    if args.use_selection:
                        candidate = next(c for c in record['candidates'] if (c['steps'], c['learning_rate']) == (steps, rate))
                        selected_fit = next(f for f in candidate['fits'] if f['seed'] == seed)
                        if (name, digest) != (selected_fit['checkpoint'], selected_fit['checkpoint_sha256']):
                            raise ValueError(f'frozen checkpoint changed: {pose}')
                        command.append('+study_selection_sha256=' + json.dumps(selection_sha))
                    command.append('+study_best_sha256=' + json.dumps(digest))
                    command.extend([path_arg('checkpoint', pose / 'checkpoints' / name),
                                    f'export_predictions={str(args.export_predictions).lower()}'])
                command.append(path_arg('output_dir', out))
                print(shlex.join(command), flush=True)
                if args.stage != 'plan':
                    subprocess.run(command, cwd=repo, env=env, check=True)


if __name__ == '__main__':
    main()

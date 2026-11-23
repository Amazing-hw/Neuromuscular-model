"""Build or execute the paired A/B/D study. With no --stage, only print the plan."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['plan', 'pretrain', 'finetune', 'evaluate'], default='plan')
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
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error('Duplicate seed or experiment arm')
    repo = Path(__file__).resolve().parent
    def path_arg(key, value):
        # Hydra needs inner quoting, especially for epoch=...-step=... filenames.
        return f'{key}={json.dumps(value.resolve().as_posix(), ensure_ascii=False)}'
    common = [path_arg('data.root', args.data_root), path_arg('data.manifest', args.manifest),
              path_arg('data.prepared', args.prepared), f'trainer.devices={args.devices}',
              f'data.batch_size={args.batch_per_gpu}', f'trainer.accumulate_grad_batches={args.accumulate}']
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
                run = args.output / arm / f'seed-{seed}'
                ssl = run / 'ssl'
                pose = run / f'pose-{args.label_fraction:g}'
                command = [sys.executable, str(repo / 'pose_transfer.py'), f'action={stage}',
                           f'transfer_experiment@experiment={arm}', f'seed={seed}', *common]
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
                    out = run / f'test-{args.label_fraction:g}'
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
                    command.append('+study_best_sha256=' + json.dumps(digest))
                    command.extend([path_arg('checkpoint', pose / 'checkpoints' / name),
                                    f'export_predictions={str(args.export_predictions).lower()}'])
                command.append(path_arg('output_dir', out))
                print(shlex.join(command), flush=True)
                if args.stage != 'plan':
                    subprocess.run(command, cwd=repo, env=env, check=True)


if __name__ == '__main__':
    main()

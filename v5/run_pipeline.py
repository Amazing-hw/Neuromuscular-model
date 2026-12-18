"""Run the complete five-source emg2pose study from one configuration file."""
import argparse
from copy import deepcopy
import json
import math
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def _merge(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def load_config(path):
    path = Path(path).resolve()
    defaults = yaml.safe_load((ROOT / 'configs/pipeline.yaml').read_text(encoding='utf8'))
    supplied = yaml.safe_load(path.read_text(encoding='utf8'))
    if not isinstance(supplied, dict) or set(supplied) - set(defaults):
        raise ValueError('configuration must contain only output, data, study, training')
    if not isinstance(supplied.get('data'), dict) or not supplied.get('output') or not supplied['data'].get('root'):
        raise ValueError('set output and data.root in the pipeline YAML')
    for section in ('data', 'study'):
        unknown = set(supplied.get(section, {})) - set(defaults[section])
        if section == 'study':
            unknown.discard('architectures')
        if unknown:
            raise ValueError(f'unknown {section} settings: {sorted(unknown)}')
    # The example names frozen inputs. Other YAML files may instead provide raw roots.
    for key in ('manifest', 'prepared', 'raw', 'references'):
        defaults['data'][key] = None
    cfg = _merge(defaults, supplied)

    def absolute(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'invalid path: {value!r}')
        for match in re.finditer(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}', value):
            if not os.environ.get(match.group(1)):
                raise ValueError(f'export {match.group(1)} before using path {value!r}')
        return str((path.parent / Path(os.path.expandvars(value)).expanduser()).resolve())

    cfg['output'] = absolute(cfg['output'])
    data = cfg['data']
    for key in ('root', 'manifest', 'prepared'):
        if data[key] is not None:
            data[key] = absolute(data[key])
    for key in ('raw', 'references'):
        if data[key] is not None:
            if not isinstance(data[key], dict):
                raise ValueError(f'data.{key} must be a mapping of paths')
            data[key] = {k: absolute(v) for k, v in data[key].items()}
    if type(data['allow_subset']) is not bool or data['gni_clock'] not in ('auto', 'raw', 'derive_nominal'):
        raise ValueError('invalid allow_subset or gni_clock')
    study = cfg['study']
    seeds = study['seeds']
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('study.seeds must be distinct nonnegative integers')
    for name in ('label_fractions', 'external_fractions'):
        levels = study[name]
        if (not isinstance(levels, list) or any(type(f) not in (int, float) or not 0 < f <= 1 for f in levels)
                or not levels or (1 not in levels and
                (name == 'external_fractions' or study.get('motion_study', 'none') == 'none'))
                or len(set(levels)) != len(levels)):
            raise ValueError(f'{name} must have distinct values in (0,1], including 1')
    for name in ('pose_steps', 'ssl_epochs', 'fixed_ssl_steps', 'subset_seed'):
        if type(study[name]) is not int or study[name] < (0 if name == 'subset_seed' else 1):
            raise ValueError(f'invalid study.{name}')
    if any(type(study[name]) is not bool for name in ('optimize', 'fixed_compute')):
        raise ValueError('optimize and fixed_compute must be booleans')
    grid = study['tune_steps_lrs']
    if not isinstance(grid, list) or any(not isinstance(item, list) or len(item) != 2
            or type(item[0]) is not int or type(item[1]) not in (float, int)
            or item[0] <= 0 or not 0 < item[1] < math.inf for item in grid):
        raise ValueError('tune_steps_lrs must be a list of [positive steps, positive learning rate] pairs')
    if len(set(map(tuple, grid))) != len(grid):
        raise ValueError('duplicate tuning candidates')
    return cfg


def configure_devices(cfg, devices):
    """Prefer a 256-window global batch, with <=16 windows/GPU and no overshoot."""
    if not 1 <= devices <= 8:
        raise ValueError('--devices must be in [1, 8] for the single-node server preset')
    training = cfg['training']
    # Keep optimizer update boundaries fixed even when the GPU count changes.
    # A non-divisor of 256 cannot give exactly the requested global batch.
    local, accumulation = max(
        ((b, 256 // (devices * b)) for b in range(8, 17)),
        key=lambda p: (p[0] * p[1], p[0]))
    training['trainer'].update(devices=devices, accumulate_grad_batches=accumulation)
    training['data']['batch_size'] = local
    schedule = cfg['study']['pose_steps']
    interval = math.gcd(schedule, 250)
    training['data']['batches_per_epoch'] = accumulation * interval


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='path to your pipeline YAML')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='show jobs without reading data, training or writing output')
    mode.add_argument('--check-data', action='store_true', help='check existing official split, frozen index and windows on CPU without training')
    parser.add_argument('--validation-only', action='store_true', help='stop after validation, never launch test jobs')
    parser.add_argument('--devices', type=int, help='1-8 visible GPUs, tune effective batch towards 256')
    parser.add_argument('--reuse-ssl', type=Path, help='read matching completed SSL jobs from an earlier output root')
    parser.add_argument('--dev-index', type=Path, help='train-only holdout built by make_dev_split.py')
    parser.add_argument('--output', type=Path, help='separate output root for an ablation or development run')
    parser.add_argument('--preset', choices=['baseline', 'baseline-long', 'v4-delta', 'scale'],
                        help='v5 server shortcuts, each with a separate output directory')
    parser.add_argument('--architectures', nargs='+', metavar='NAME',
                        help='paired encoders including base, e.g. base fusion ring multi all')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.architectures:
        if 'architectures' not in cfg['study']:
            cfg['output'] += '-architectures'
            cfg['study']['spectral_control'] = False
        cfg['study']['architectures'] = args.architectures
    matrix = 'architectures' in cfg['study']
    if matrix and args.preset in ('v4-delta', 'scale'):
        raise ValueError('v4-delta and scale use the original v5 study outside the architecture matrix')
    if args.preset:
        study = cfg['study']
        if study['motion_study'] == 'none':
            raise ValueError('--preset requires a v5 configuration')
        cfg['output'] += '-' + args.preset
        if args.preset == 'scale':
            study.update(motion_study='none', external_fractions=[.1, .3, 1.], label_fractions=[1.],
                         low_label_schedule={}, spectral_control=False, fixed_compute=False)
        elif args.preset == 'v4-delta':
            if not args.reuse_ssl:
                raise ValueError('v4-delta requires --reuse-ssl pointing to the v4 output root')
            study.update(motion_study='delta', ssl_roll_probability=0., pose_roll_probability=.5)
        else:
            if args.reuse_ssl:
                raise ValueError('a scratch baseline does not use --reuse-ssl')
            long = args.preset == 'baseline-long'
            study.update(motion_study='supervised', ssl_roll_probability=0., pose_roll_probability=0.,
                         label_fractions=[1.], pose_steps=40000 if long else 20000, save_element_best=True)
            cfg['training']['optimizer'].update(learning_rate=.0001 if long else .0003, encoder_lr_scale=1.)
    if args.devices is not None:
        configure_devices(cfg, args.devices)
    if args.output:
        cfg['output'] = str(args.output.resolve())
    if args.reuse_ssl:
        if cfg['study']['motion_study'] in ('none', 'supervised'):
            raise ValueError('--reuse-ssl requires a delta, joint or factorial study')
        cfg['reuse_ssl'] = str(args.reuse_ssl.resolve())
        if cfg['reuse_ssl'] == cfg['output']:
            raise ValueError('use a different output root when importing SSL jobs')
    if args.dev_index:
        if not (args.validation_only or args.check_data):
            raise ValueError('--dev-index requires --validation-only or --check-data')
        if not cfg['data']['prepared'] or not cfg['data']['manifest']:
            raise ValueError('--dev-index requires the original manifest and official prepared index')
        if not args.output:
            cfg['output'] = str(Path(cfg['output']) / 'development' / args.dev_index.stem)
        cfg['dev_index'] = str(args.dev_index.resolve())
    if matrix:
        from semg_fm.pose_transfer.architectures import validate_grid
        validate_grid(cfg)
    from semg_fm.pose_transfer.pipeline_runner import StudyRunner
    from semg_fm.pose_transfer.pipeline_inputs import prepare_inputs
    from semg_fm.pose_transfer.study_workflow import run_study

    def resolve_inputs(*, plan=False):
        root, manifest, prepared = prepare_inputs(cfg, plan=True)
        if not args.dev_index:
            return prepare_inputs(cfg, plan=plan)
        dev = args.dev_index.resolve()
        if not plan:
            from semg_fm.pose_transfer.dev_split import check_dev_index
            check_dev_index(root, manifest, dev, cfg['data']['gni_clock'],
                            official_prepared=prepared, training_data=cfg['training']['data'])
        return root, manifest, dev

    if args.check_data:
        from semg_fm.pose_transfer.pipeline_check import check_data
        root, manifest, prepared = prepare_inputs(cfg, plan=True)
        if not manifest.is_file() or not prepared.is_file():
            raise FileNotFoundError(f'--check-data needs an existing official manifest and prepared index: {manifest}, {prepared}')
        frozen = dict(cfg, data={'root': root, 'manifest': manifest, 'prepared': prepared,
                                  'gni_clock': cfg['data']['gni_clock']})
        inputs = resolve_inputs() if args.dev_index else prepare_inputs(frozen)
        check_runner = StudyRunner(cfg, inputs, plan=not args.reuse_ssl)
        report = check_data(check_runner)
        if args.reuse_ssl:
            # Keep stdout as a single JSON document for the server preflight.
            import contextlib
            import sys
            with contextlib.redirect_stdout(sys.stderr):
                if matrix:
                    from semg_fm.pose_transfer.architectures import _variant_config
                    report['verified_imports'] = {}
                    for name in validate_grid(cfg):
                        job = StudyRunner(_variant_config(cfg, name), inputs)
                        report['verified_imports'][name] = [str(p) for p in job.verify_imports()]
                else:
                    report['verified_imports'] = [str(p) for p in check_runner.verify_imports()]
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report

    def run():
        inputs = resolve_inputs(plan=args.plan)
        if matrix:
            from semg_fm.pose_transfer.architectures import run_grid
            return run_grid(cfg, inputs, plan=args.plan, validation_only=args.validation_only)
        runner = StudyRunner(cfg, inputs, plan=args.plan)
        return run_study(cfg, runner, validation_only=args.validation_only)

    if args.plan:
        return run()
    # An sbatch allocation can reserve several GPUs/tasks for a single Python
    # process. Only reject launchers that actually started multiple copies.
    distributed_launch = ('RANK' in os.environ or 'LOCAL_RANK' in os.environ) and int(os.environ.get('WORLD_SIZE', 1)) > 1
    step = os.environ.get('SLURM_STEP_ID', os.environ.get('SLURM_STEPID', ''))
    step_tasks = os.environ.get('SLURM_STEP_NUM_TASKS') or os.environ.get('SLURM_NTASKS', '1')
    if distributed_launch or (step.isdecimal() and int(step_tasks) > 1) or int(os.environ.get('SLURM_PROCID', 0)) > 0:
        raise ValueError('run_pipeline.py needs one coordinator per study; launch Python once and set training.trainer.devices')
    from filelock import FileLock, Timeout
    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    try:
        with FileLock(str(out / '.pipeline.lock'), timeout=0):
            return run()
    except Timeout as exc:
        raise RuntimeError(f'Another process holds a pipeline lock: {exc}') from exc


if __name__ == '__main__':
    main()
